"""
main.py — Pipeline de cronometraje de ciclistas en tiempo real.

Arquitectura de 4 hilos + hilo principal:

  ┌─[main]──────────────────────────────────────────────────────────────────┐
  │  VideoCapture → _frame_deque  (60 FPS, rate-limiter ns)                 │
  └──────────────────────────────┬──────────────────────────────────────────┘
                                 │ RawFrame (deque maxlen=1, sin lag)
  ┌─[Thread-1: NPU]──────────────▼──────────────────────────────────────────┐
  │  NPUEngine.run()  →  ZhouyiExecutionProvider  →  SimpleTracker          │
  │  Objetivo: ≤16.6 ms/frame para mantener 60 FPS                          │
  └──────────────────────────────┬──────────────────────────────────────────┘
                                 │ DetectionFrame (Queue maxsize=2)
  ┌─[Thread-2: CPU crossing]─────▼──────────────────────────────────────────┐
  │  DetectorCruce.detectar_cruce()  →  histéresis N/B/S  →  cooldown ns    │
  │  Solo en cruce: emite CropJob                                            │
  └──────────────┬───────────────────────────────────────────────────────────┘
                 │ CropJob (Queue maxsize=16)
  ┌─[Thread-3: GPU Mali]──────────────────────────────────────────────────── ┐
  │  MaliCropWorker: cv2.UMat upload → recorte GPU → resize GPU → JPEG GPU  │
  │  Escritura a disco (IO) → emite DBRecord                                 │
  └──────────────┬────────────────────────────────────────────────────────── ┘
                 │ DBRecord (Queue maxsize=64)
  ┌─[Thread-4: CPU DB]────────────────────────────────────────────────────── ┐
  │  DBManager.registrar_cruce()  —  SQLite WAL, asíncrono                   │
  └──────────────────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import logging
import queue
import signal
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2

from utils.crossing   import DetectorCruce
from utils.db_manager import DBManager
from utils.mali_crop  import CropJob, DBRecord, MaliCropWorker
from utils.npu_engine import NPUEngine, Track

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s [%(threadName)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Configuración ────────────────────────────────────────────────────────────

TARGET_FPS      = 60
FRAME_BUDGET_NS = 1_000_000_000 // TARGET_FPS   # 16_666_666 ns

MODEL_PATH      = "models/yolo26.onnx"           # modelo YOLO26 para Zhouyi
CAMERA_SRC      = 0                              # índice V4L2 o rtsp://...
DB_PATH         = "data/carreras.db"
CAPTURES_DIR    = "data/captures"


# ─── Mensajes inter-hilo ──────────────────────────────────────────────────────

@dataclass
class RawFrame:
    frame:    object    # np.ndarray BGR
    ts_ns:    int       # time.time_ns() en el momento de cap.read()


@dataclass
class DetectionFrame:
    frame:    object          # np.ndarray BGR (para el crop posterior)
    tracks:   list[Track]
    ts_ns:    int


# ─── Pipeline ─────────────────────────────────────────────────────────────────

class Pipeline:

    def __init__(
        self,
        model_path:   str  = MODEL_PATH,
        camera_src:         int | str = CAMERA_SRC,
        db_path:      str  = DB_PATH,
        captures_dir: str  = CAPTURES_DIR,
    ) -> None:
        # Colas inter-hilo
        self._frame_deque: deque[RawFrame] = deque(maxlen=1)   # siempre el frame más fresco
        self._detect_q: queue.Queue[DetectionFrame] = queue.Queue(maxsize=2)
        self._crop_q:   queue.Queue                = queue.Queue(maxsize=16)
        self._db_q:     queue.Queue[DBRecord]      = queue.Queue(maxsize=64)

        # Componentes
        self._npu      = NPUEngine(model_path)
        self._db       = DBManager(db_path)
        self._detector = DetectorCruce(db=None)   # pipeline maneja el DB write
        self._mali     = MaliCropWorker(self._crop_q, self._db_q, captures_dir)

        self._camera_src = camera_src
        self._stop       = threading.Event()

        # Estadísticas de rendimiento
        self._frames_capturados = 0
        self._frames_inferidos  = 0
        self._cruces_detectados = 0

    # ──────────────────────────────────────────────────────────────────────────
    #  Punto de entrada
    # ──────────────────────────────────────────────────────────────────────────

    def run(self) -> None:
        cap = cv2.VideoCapture(self._camera_src)
        if not cap.isOpened():
            raise RuntimeError(f"No se pudo abrir la cámara: {self._camera_src}")

        # Pedir 60 FPS a V4L2/GStreamer (la cámara puede no cumplirlo)
        cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # minimizar buffer interno

        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        logger.info("Cámara abierta — FPS solicitados: %d, reportados: %.1f",
                    TARGET_FPS, actual_fps)

        workers = [
            threading.Thread(target=self._inference_loop, name="NPU-Zhouyi",  daemon=True),
            threading.Thread(target=self._crossing_loop,  name="CrossingDet", daemon=True),
            self._mali,
            threading.Thread(target=self._db_loop,        name="AsyncDB",     daemon=True),
        ]
        for w in workers:
            w.start()
        logger.info("Pipeline iniciado — %d workers activos", len(workers))

        try:
            self._capture_loop(cap)
        finally:
            self._stop.set()
            self._mali.stop()
            cap.release()
            self._db.close()
            logger.info(
                "Pipeline detenido — capturados=%d inferidos=%d cruces=%d",
                self._frames_capturados, self._frames_inferidos, self._cruces_detectados,
            )

    # ──────────────────────────────────────────────────────────────────────────
    #  Hilo principal — captura a 60 FPS con rate-limiter de nanosegundos
    # ──────────────────────────────────────────────────────────────────────────

    def _capture_loop(self, cap: cv2.VideoCapture) -> None:
        """
        Rate-limiter con perf_counter_ns para precisión sub-milisegundo.

        Estrategia "deadline acumulativo": el deadline avanza exactamente
        FRAME_BUDGET_NS cada ciclo.  Si la cámara o el sistema se retrasan
        >1 frame, se resetea el deadline para evitar el efecto "burst catch-up".
        """
        deadline_ns = time.perf_counter_ns()

        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                logger.warning("cap.read() falló — reintentando...")
                time.sleep(0.01)
                continue

            ts_ns = time.time_ns()                         # timestamp real del frame
            self._frame_deque.append(RawFrame(frame, ts_ns))
            self._frames_capturados += 1

            # Rate-limiter: dormir el slack restante del presupuesto del frame
            deadline_ns += FRAME_BUDGET_NS
            slack_ns = deadline_ns - time.perf_counter_ns()

            if slack_ns > 500_000:                         # > 0.5 ms: vale la pena dormir
                time.sleep(slack_ns * 1e-9)
            elif slack_ns < -FRAME_BUDGET_NS:              # >1 frame de retraso: reset
                deadline_ns = time.perf_counter_ns()
                logger.debug("Rate-limiter: deadline reseteado (retraso excesivo)")

    # ──────────────────────────────────────────────────────────────────────────
    #  Thread-1 — Inferencia NPU (Zhouyi)
    # ──────────────────────────────────────────────────────────────────────────

    def _inference_loop(self) -> None:
        """
        Consume el frame más reciente del deque y ejecuta NPUEngine.run().
        Si el detect_q está lleno (crossing detector muy lento), descarta la
        DetectionFrame más antigua para mantener latencia baja.
        """
        while not self._stop.is_set():
            if not self._frame_deque:
                time.sleep(0.001)
                continue

            raw = self._frame_deque[0]
            tracks = self._npu.run(raw.frame)
            df     = DetectionFrame(frame=raw.frame, tracks=tracks, ts_ns=raw.ts_ns)

            try:
                self._detect_q.put_nowait(df)
            except queue.Full:
                try:
                    self._detect_q.get_nowait()    # descartar frame más antiguo
                except queue.Empty:
                    pass
                self._detect_q.put_nowait(df)

            self._frames_inferidos += 1

            # Limpiar tracks extintos del detector de cruce
            active = self._npu.active_track_ids()
            for tid in list(self._detector._tracks):
                if tid not in active:
                    self._detector.limpiar_track(tid)

    # ──────────────────────────────────────────────────────────────────────────
    #  Thread-2 — Detección de cruce (CPU, liviano)
    # ──────────────────────────────────────────────────────────────────────────

    def _crossing_loop(self) -> None:
        """
        Por cada track activo llama a DetectorCruce.detectar_cruce().
        En caso de cruce, recupera el ts_ns del estado interno y emite CropJob.
        """
        while not self._stop.is_set():
            try:
                df: DetectionFrame = self._detect_q.get(timeout=0.1)
            except queue.Empty:
                continue

            for track in df.tracks:
                cruzó = self._detector.detectar_cruce(
                    track_id  = track.track_id,
                    y_centro  = track.y_centro,
                    con_casco = track.con_casco,
                )
                if cruzó:
                    # Recuperar el ts_ns exacto del cruce desde el estado interno
                    ts_ns = self._detector._tracks[track.track_id].ultimo_cruce_ns
                    self._cruces_detectados += 1
                    self._crop_q.put(CropJob(
                        frame     = df.frame,
                        track_id  = track.track_id,
                        bbox_xyxy = track.bbox_xyxy,
                        ts_ns     = ts_ns,
                        con_casco = track.con_casco,
                    ))

    # ──────────────────────────────────────────────────────────────────────────
    #  Thread-4 — Escritura SQLite asíncrona (CPU)
    # ──────────────────────────────────────────────────────────────────────────

    def _db_loop(self) -> None:
        """
        Consume DBRecord producidos por MaliCropWorker (Thread-3) y los
        persiste en SQLite.  Corre en hilo separado para que la latencia
        de WAL commit no bloquee ni la inferencia ni el crop GPU.
        """
        while not self._stop.is_set():
            try:
                record: DBRecord = self._db_q.get(timeout=0.5)
            except queue.Empty:
                continue

            tiempo_cruce = datetime.fromtimestamp(
                record.ts_ns / 1e9, tz=timezone.utc
            )
            self._db.registrar_cruce(
                track_id       = record.track_id,
                con_casco      = record.con_casco,
                dorsal         = record.dorsal,
                foto_meta_path = record.foto_meta_path,
                tiempo_cruce   = tiempo_cruce,
            )


# ─── Entrada ──────────────────────────────────────────────────────────────────

def main() -> None:
    pipeline = Pipeline()

    # Ctrl+C limpio
    def _sigint(sig, frame):
        logger.info("SIGINT recibido — deteniendo pipeline...")
        pipeline._stop.set()

    signal.signal(signal.SIGINT, _sigint)

    try:
        pipeline.run()
    except RuntimeError as e:
        logger.error("Error al iniciar el pipeline: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
