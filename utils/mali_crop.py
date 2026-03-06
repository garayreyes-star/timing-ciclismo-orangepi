"""
mali_crop.py — Worker GPU Mali-G610 para recorte y guardado de capturas.

Cuando ocurre un cruce de línea, el pipeline envía un CropJob a esta clase.
El worker corre en su propio hilo daemon y procesa los crops en la GPU Mali
vía OpenCL (cv2.UMat), sin saturar la CPU del pipeline de inferencia.

Pipeline GPU por CropJob:
  np.ndarray (CPU RAM)
    → cv2.UMat(frame)          upload a VRAM Mali
    → umat[y1:y2, x1:x2]      recorte en GPU
    → cv2.resize(umat, ...)    redimensionar en GPU (bilinear, OpenCL)
    → cv2.imencode('.jpg', …)  comprimir JPEG (OpenCL path si disponible)
    → bytes                    descarga mínima a CPU RAM
    → Path.write_bytes         escritura a disco (IO)
    → DBRecord en db_q         notifica al escritor SQLite asíncrono
"""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ─── Mensajes inter-hilo ──────────────────────────────────────────────────────

@dataclass
class CropJob:
    """Solicitud de recorte que el detector de cruce envía al worker GPU."""
    frame:     np.ndarray                    # frame BGR completo (referencia)
    track_id:  int
    bbox_xyxy: tuple[int, int, int, int]     # coordenadas del ciclista
    ts_ns:     int                           # time.time_ns() del cruce
    con_casco: bool
    dorsal:    str = "N/A"


@dataclass
class DBRecord:
    """Registro listo para ser persistido en SQLite por el AsyncDBWriter."""
    track_id:       int
    ts_ns:          int
    con_casco:      bool
    dorsal:         str
    foto_meta_path: Optional[str]            # None si el crop falló


# ─── Worker ───────────────────────────────────────────────────────────────────

class MaliCropWorker(threading.Thread):
    """
    Hilo daemon que consume CropJob de crop_q, recorta en GPU Mali-G610
    y pone DBRecord en db_q para escritura asíncrona en SQLite.

    La separación en hilo propio evita que la latencia del JPEG encode /
    escritura a disco bloquee el loop de inferencia NPU.
    """

    _SENTINEL    = object()         # señal de parada
    MAX_SIDE     = 1280             # máximo lado del crop (preserva aspecto)
    JPEG_QUALITY = 97               # calidad alta para leer dorsal

    def __init__(
        self,
        crop_q:   queue.Queue,
        db_q:     queue.Queue,
        save_dir: str | Path = "data/captures",
    ) -> None:
        super().__init__(name="MaliCropWorker", daemon=True)
        self._crop_q   = crop_q
        self._db_q     = db_q
        self._save_dir = Path(save_dir)
        self._ocl_ok   = False

    # ──────────────────────────────────────────────────────────────────────────

    def run(self) -> None:
        # Activar OpenCL para este hilo (Mali-G610 vía ICD)
        if cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(True)
            dev = cv2.ocl.Device.getDefault()
            self._ocl_ok = True
            logger.info(
                "MaliCropWorker OpenCL: %s  driver=%s",
                dev.name() if dev else "?",
                dev.driverVersion() if dev else "?",
            )
        else:
            logger.warning("MaliCropWorker: OpenCL no disponible, crop en CPU")

        while True:
            try:
                job = self._crop_q.get(timeout=1.0)
            except queue.Empty:
                continue

            if job is self._SENTINEL:
                logger.info("MaliCropWorker: parada recibida")
                break

            foto_path: Optional[str] = None
            dorsal = job.dorsal
            try:
                foto_path = self._crop_and_save(job)
                logger.debug("Captura: track=%d → %s", job.track_id, foto_path)
            except Exception:
                logger.exception("Error en crop para track=%d", job.track_id)

            self._db_q.put(DBRecord(
                track_id       = job.track_id,
                ts_ns          = job.ts_ns,
                con_casco      = job.con_casco,
                dorsal         = dorsal,
                foto_meta_path = foto_path,
            ))

    # ──────────────────────────────────────────────────────────────────────────
    #  Recorte GPU
    # ──────────────────────────────────────────────────────────────────────────

    def _crop_and_save(self, job: CropJob) -> str:
        x1, y1, x2, y2 = job.bbox_xyxy
        h, w = job.frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"BBox inválida: ({x1},{y1},{x2},{y2})")

        # ── Recorte en CPU (numpy view, sin copia) → upload solo el crop ────
        cpu_crop  = job.frame[y1:y2, x1:x2]
        umat_crop = cv2.UMat(cpu_crop)

        # ── Redimensionar preservando aspecto si supera MAX_SIDE ──────────────
        ch, cw = cpu_crop.shape[:2]
        if max(ch, cw) > self.MAX_SIDE:
            scale  = self.MAX_SIDE / max(ch, cw)
            target = (int(cw * scale), int(ch * scale))
            umat_out = cv2.resize(umat_crop, target, interpolation=cv2.INTER_LANCZOS4)
        else:
            umat_out = umat_crop   # resolución original si ya es pequeño

        # ── Comprimir a JPEG alta calidad ─────────────────────────────────────
        ok, buf = cv2.imencode(
            ".jpg", umat_out, [cv2.IMWRITE_JPEG_QUALITY, self.JPEG_QUALITY]
        )
        if not ok:
            raise RuntimeError("cv2.imencode falló")

        # buf es UMat o ndarray según el build de OpenCV
        raw: bytes = (
            buf.get().tobytes() if isinstance(buf, cv2.UMat) else buf.tobytes()
        )

        # ── Escribir a disco ──────────────────────────────────────────────────
        ts_ms     = job.ts_ns // 1_000_000
        date_str  = datetime.now().strftime("%Y%m%d")
        out_path  = self._save_dir / date_str / f"t{job.track_id:04d}_{ts_ms}.jpg"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw)
        return str(out_path)

    def stop(self) -> None:
        """Envía señal de parada al worker (no bloquea)."""
        self._crop_q.put(self._SENTINEL)
