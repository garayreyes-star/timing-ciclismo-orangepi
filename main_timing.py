"""
main_timing.py — Sistema de cronometraje de ciclistas en tiempo real.

Integración completa en un único punto de entrada:

  Captura OpenCL (Mali-G610)
      └─► Overlay GPU (UMat): línea de meta + bboxes + timer
  NPU Zhouyi
      └─► YOLO26 → SimpleTracker → DetectorCruce
  Al cruzar la línea:
      ├─► Terminal: ¡Ciclista [ID] cruzó la meta!  Tiempo: [HH:MM:SS.ms]
      ├─► GPU Mali: recorte JPEG del ciclista (MaliCropWorker)
      └─► CPU async: registro en SQLite (DBManager)

Uso:
    python3 main_timing.py
    python3 main_timing.py --camera 1 --model models/yolo26.onnx --display
    python3 main_timing.py --camera rtsp://192.168.1.10/stream --no-display
"""

from __future__ import annotations

# Silenciar warnings de Qt (fonts) antes de importar cv2
import os
os.environ.setdefault("QT_LOGGING_RULES",  "qt.qpa.fonts*=false;qt.qpa.gl*=false")
os.environ.setdefault("QT_QPA_PLATFORM",   "xcb")   # evitar aviso Wayland/Gnome

import argparse
import logging
import queue
import signal
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import cv2
import numpy as np

from utils.crossing    import DetectorCruce, LINEA_META_Y, TOLERANCIA
from utils.db_manager  import DBManager
from utils.judge_server import JudgeServer
from utils.mali_crop   import CropJob, DBRecord, MaliCropWorker
from utils.npu_engine  import NPUEngine, Track
from utils.popup_cruce import PopupCruce

# ─── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s [%(threadName)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── ANSI — colores de terminal ───────────────────────────────────────────────

_AMARILLO = "\033[1;33m"
_CIAN     = "\033[1;36m"
_VERDE    = "\033[1;32m"
_ROJO     = "\033[1;31m"
_RESET    = "\033[0m"
_BOLD     = "\033[1m"

# ─── Configuración por defecto ────────────────────────────────────────────────

CAMERA_SRC   = 3              # USB2.0 camera → /dev/video3 (índice para CAP_V4L2)
MODEL_PATH   = "models/yolov8n.cix"
DB_PATH      = "data/carreras.db"
CAPTURES_DIR = "data/captures"
TARGET_FPS   = 30             # USB2.0 camera: máx 30 FPS @ 1080p MJPEG
SHOW_DISPLAY = True           # cv2.imshow con overlay GPU

FRAME_BUDGET_NS = 1_000_000_000 // TARGET_FPS   # 33_333_333 ns

# ─── Paleta de colores OpenCV para el overlay ─────────────────────────────────
# BGR — se usan en operaciones cv2 sobre UMat (GPU Mali)
_CL_META    = (0,   0,   255)   # rojo  — línea de meta
_CL_BANDA   = (0, 165,   255)   # naranja — banda de tolerancia
_CL_BBOX    = (0, 220,    80)   # verde  — bounding box ciclista
_CL_CRUZADO = (255, 180,    0)  # cian   — ciclista que cruzó (3 s)
_CL_TEXTO   = (255, 255,  255)  # blanco — etiquetas de texto


# ─── Mensajes inter-hilo ──────────────────────────────────────────────────────

@dataclass
class _RawFrame:
    frame: np.ndarray
    ts_ns: int


@dataclass
class _DetFrame:
    frame:  np.ndarray
    tracks: list[Track]
    ts_ns:  int


# ─── Log de cruce ─────────────────────────────────────────────────────────────

def _log_cruce(track_id: int, ts_ns: int, dorsal: str = "N/A") -> None:
    """
    Emite el mensaje de cruce con formato destacado en terminal.

    Salida en log estándar:
        10:23:45 INFO  ¡Ciclista 7 cruzó la meta!  Tiempo: 10:23:45.123

    Salida en stdout (banner ANSI):
        ╔══════════════════════════════════════════════╗
        ║  ¡Ciclista   7 cruzó la meta!               ║
        ║  Tiempo: 10:23:45.123   Dorsal: 42           ║
        ╚══════════════════════════════════════════════╝
    """
    dt         = datetime.fromtimestamp(ts_ns / 1e9, tz=timezone.utc).astimezone()
    tiempo_str = dt.strftime("%H:%M:%S.") + f"{dt.microsecond // 1000:03d}"

    msg_id     = f"¡Ciclista {track_id:>4} cruzó la meta!"
    msg_tiempo = f"Tiempo: {tiempo_str}"
    msg_dorsal = f"Dorsal: {dorsal}" if dorsal != "N/A" else ""
    sep        = "═" * 48

    # Banner en stdout
    print(
        f"\n  ╔{sep}╗\n"
        f"  ║  {_AMARILLO}{msg_id:<46}{_RESET}║\n"
        f"  ║  {_CIAN}{msg_tiempo:<24}{_RESET}"
        f"{_VERDE}{msg_dorsal:<22}{_RESET}║\n"
        f"  ╚{sep}╝\n",
        flush=True,
    )

    # Log estándar (capturado por ficheros de log / systemd)
    logger.info("%s  %s  %s", msg_id, msg_tiempo, msg_dorsal)


# ─── OpenCL ───────────────────────────────────────────────────────────────────

def _init_opencl() -> bool:
    """
    Activa el runtime OpenCL de Mali-G610 para el hilo actual.
    Debe llamarse en cada hilo que use cv2.UMat (OpenCL es per-thread).

    Returns:
        True si Mali GPU está disponible, False si se usará CPU.
    """
    if not cv2.ocl.haveOpenCL():
        logger.warning("OpenCL no disponible — procesamiento de imagen en CPU")
        return False

    cv2.ocl.setUseOpenCL(True)
    dev = cv2.ocl.Device.getDefault()
    logger.info(
        "OpenCL activo — dispositivo: %s  OpenCL: %s  Unidades: %d",
        dev.name()          if dev else "?",
        dev.version()       if dev else "?",
        dev.maxComputeUnits() if dev else 0,
    )
    return True


# ─── Overlay GPU ──────────────────────────────────────────────────────────────

def _draw_overlay(
    frame:          np.ndarray,
    tracks:         list[Track],
    cruzados_ids:   set[int],
    fps_real:       float,
    npu_ms:         float,
    ocl_ok:         bool,
) -> np.ndarray:
    """
    Dibuja la línea de meta, bboxes y HUD sobre el frame usando UMat (GPU Mali).

    Todas las operaciones cv2 sobre UMat se ejecutan en OpenCL kernels de
    la GPU Mali-G610, descargando el rendering de la CPU del pipeline.

    Returns:
        Frame con overlay listo para cv2.imshow (ndarray BGR).
    """
    # ── Upload a VRAM Mali ────────────────────────────────────────────────────
    umat = cv2.UMat(frame)

    h, w = frame.shape[:2]

    # ── Línea de meta (roja) + banda de tolerancia (naranja) ─────────────────
    cv2.line(umat, (0, LINEA_META_Y - TOLERANCIA), (w, LINEA_META_Y - TOLERANCIA),
             _CL_BANDA, 1)
    cv2.line(umat, (0, LINEA_META_Y + TOLERANCIA), (w, LINEA_META_Y + TOLERANCIA),
             _CL_BANDA, 1)
    cv2.line(umat, (0, LINEA_META_Y), (w, LINEA_META_Y), _CL_META, 2)
    cv2.putText(umat, "META", (8, LINEA_META_Y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, _CL_META, 2, cv2.LINE_AA)

    # ── Bounding boxes de ciclistas ───────────────────────────────────────────
    for track in tracks:
        x1, y1, x2, y2 = track.bbox_xyxy
        color  = _CL_CRUZADO if track.track_id in cruzados_ids else _CL_BBOX
        casco  = "✓" if track.con_casco else "✗"
        label  = f"#{track.track_id}  casco:{casco}"

        cv2.rectangle(umat, (x1, y1), (x2, y2), color, 2)
        # Fondo semitransparente simulado con rectángulo sólido pequeño
        cv2.rectangle(umat, (x1, y1 - 20), (x1 + len(label) * 9, y1), color, -1)
        cv2.putText(umat, label, (x1 + 2, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    # ── HUD: FPS, NPU, OpenCL ─────────────────────────────────────────────────
    ocl_txt = "OpenCL: Mali" if ocl_ok else "OpenCL: OFF"
    hud = [
        f"FPS: {fps_real:5.1f} / {TARGET_FPS}",
        f"NPU: {npu_ms:.1f} ms",
        ocl_txt,
        f"Tracks: {len(tracks)}",
    ]
    for i, line in enumerate(hud):
        cv2.putText(umat, line, (w - 200, 22 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, _CL_TEXTO, 1, cv2.LINE_AA)

    # ── Download desde VRAM → CPU RAM (solo para imshow) ─────────────────────
    return umat.get()


# ─── Ventana emergente de cruce ───────────────────────────────────────────────

_WIN_CRUCE = "📷  CRUCE — Alta Resolución"
_ultimo_foto_mostrada: str = ""   # evitar recargar si no cambió

def _show_crossing_window(cruce: dict) -> None:
    """
    Abre/actualiza una ventana separada con la foto del último cruce
    en alta resolución. Se llama desde el hilo principal en cada frame.
    """
    global _ultimo_foto_mostrada

    if not cruce or not cruce.get("foto_path"):
        return

    foto_path = cruce["foto_path"]
    if foto_path == _ultimo_foto_mostrada:
        return   # ya está mostrada, no recargar

    foto = cv2.imread(foto_path)
    if foto is None:
        return

    _ultimo_foto_mostrada = foto_path

    h, w = foto.shape[:2]

    # Escalar para que entre en pantalla manteniendo aspecto (máx 900px de alto)
    max_h = 900
    if h > max_h:
        scale = max_h / h
        foto  = cv2.resize(foto, (int(w * scale), max_h), interpolation=cv2.INTER_LANCZOS4)
        h, w  = foto.shape[:2]

    # Barra de información arriba
    barra = np.zeros((70, w, 3), dtype=np.uint8)
    barra[:] = (20, 20, 20)
    cv2.putText(barra, f"CRUCE  Track #{cruce['track_id']}",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 0), 2, cv2.LINE_AA)
    cv2.putText(barra, f"Tiempo: {cruce['tiempo_str']}",
                (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 200), 2, cv2.LINE_AA)
    casco_txt = "Con casco" if cruce.get("con_casco") else "Sin casco"
    casco_col = (0, 200, 0) if cruce.get("con_casco") else (0, 0, 220)
    cv2.putText(barra, casco_txt,
                (w - 180, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, casco_col, 2, cv2.LINE_AA)

    panel = np.vstack([barra, foto])

    cv2.namedWindow(_WIN_CRUCE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(_WIN_CRUCE, w, h + 70)
    cv2.imshow(_WIN_CRUCE, panel)


# ─── Panel de cruce ───────────────────────────────────────────────────────────

def _draw_crossing_panel(frame: np.ndarray, cruce: dict) -> np.ndarray:
    """
    Superpone en la esquina inferior derecha la foto del último ciclista
    que cruzó, junto con su tiempo. Solo muestra si hay foto disponible.
    """
    if not cruce or not cruce.get("foto_path"):
        return frame

    foto_path = cruce["foto_path"]
    try:
        foto = cv2.imread(foto_path)
        if foto is None:
            return frame
    except Exception:
        return frame

    h, w = frame.shape[:2]
    panel_h, panel_w = 200, 200
    foto = cv2.resize(foto, (panel_w, panel_h))

    margin = 12
    x1 = w - panel_w - margin
    y1 = h - panel_h - margin - 50   # espacio para texto debajo
    x2, y2 = x1 + panel_w, y1 + panel_h

    # Borde verde llamativo
    cv2.rectangle(frame, (x1-3, y1-3), (x2+3, y2+50+3), (0, 255, 0), 3)
    # Fondo negro para el panel
    cv2.rectangle(frame, (x1, y1), (x2, y2+50), (0, 0, 0), -1)
    # Foto del ciclista
    frame[y1:y2, x1:x2] = foto

    # Etiqueta "CRUCE"
    cv2.rectangle(frame, (x1, y1-26), (x2, y1), (0, 200, 0), -1)
    cv2.putText(frame, f"  CRUCE  #{cruce['track_id']}", (x1+4, y1-7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

    # Tiempo de cruce
    cv2.putText(frame, cruce["tiempo_str"], (x1+8, y2+22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)

    # Casco
    casco_txt = "Con casco" if cruce.get("con_casco") else "Sin casco"
    casco_col = (0, 200, 0) if cruce.get("con_casco") else (0, 0, 220)
    cv2.putText(frame, casco_txt, (x1+8, y2+44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, casco_col, 1, cv2.LINE_AA)

    return frame


# ─── Pipeline ─────────────────────────────────────────────────────────────────

class TimingPipeline:
    """
    Orquesta los 4 hilos del sistema de cronometraje.

    Hilo principal  → Captura 60 FPS (VideoCapture + OpenCL overlay)
    Thread NPU      → Inferencia YOLO26 en Zhouyi
    Thread Crossing → DetectorCruce → _log_cruce → CropJob
    Thread Mali     → MaliCropWorker (crop GPU)
    Thread DB       → DBManager SQLite async
    """

    def __init__(
        self,
        camera_src:   int | str = CAMERA_SRC,
        model_path:   str       = MODEL_PATH,
        db_path:      str       = DB_PATH,
        captures_dir: str       = CAPTURES_DIR,
        show_display: bool      = SHOW_DISPLAY,
    ) -> None:
        self._camera_src   = camera_src
        self._show_display = show_display

        # Colas inter-hilo
        self._frame_deque: deque[_RawFrame]   = deque(maxlen=1)
        self._detect_q:    queue.Queue        = queue.Queue(maxsize=2)
        self._crop_q:      queue.Queue        = queue.Queue(maxsize=16)
        self._db_q:        queue.Queue        = queue.Queue(maxsize=64)

        # Componentes
        self._npu      = NPUEngine(model_path)
        self._db       = DBManager(db_path)
        self._detector = DetectorCruce(db=None)   # el DB write lo gestiona _db_loop
        self._mali     = MaliCropWorker(self._crop_q, self._db_q, captures_dir)
        self._popup    = PopupCruce(self._db)

        self._stop = threading.Event()

        # Estado para el overlay
        self._current_tracks: list[Track] = []
        self._cruzados_ids:   set[int]    = set()   # IDs que cruzaron (para colorear)
        self._tracks_lock     = threading.Lock()

        # Último cruce — para mostrar foto en pantalla
        self._last_cruce: dict = {}    # {track_id, ts_ns, foto_path, tiempo_str}
        self._last_cruce_lock = threading.Lock()

        # Métricas de rendimiento
        self._fps_real   = 0.0
        self._npu_ms     = 0.0
        self._n_frames   = 0
        self._n_cruces   = 0

    # ──────────────────────────────────────────────────────────────────────────
    #  run()
    # ──────────────────────────────────────────────────────────────────────────

    def run(self) -> None:
        cap = self._open_camera()
        ocl_ok = _init_opencl()   # OpenCL para el hilo de captura/display

        workers = [
            threading.Thread(
                target=self._inference_loop, name="NPU-Zhouyi",  daemon=True),
            threading.Thread(
                target=self._crossing_loop,  name="CrossingDet", daemon=True),
            self._mali,
            threading.Thread(
                target=self._db_loop,        name="AsyncDB",     daemon=True),
        ]
        for w in workers:
            w.start()

        # Servidor web para el juez
        judge = JudgeServer(self._db)
        judge.start()

        # Mostrar IP para que el juez pueda conectarse
        import socket
        try:
            ip = socket.gethostbyname(socket.gethostname())
        except Exception:
            ip = "localhost"
        logger.info("%s[JUEZ]%s  Panel en http://%s:8080  (o http://localhost:8080)",
                    _BOLD, _RESET, ip)

        logger.info(
            "%s[INICIO]%s  Cámara=%s  Modelo=%s  OpenCL=%s",
            _BOLD, _RESET, self._camera_src, MODEL_PATH,
            "Mali-G610" if ocl_ok else "desactivado",
        )

        try:
            self._capture_loop(cap, ocl_ok)
        finally:
            self._stop.set()
            self._mali.stop()
            cap.release()
            cv2.destroyAllWindows()
            self._db.close()
            logger.info(
                "%s[FIN]%s  frames=%d  cruces=%d",
                _BOLD, _RESET, self._n_frames, self._n_cruces,
            )

    # ──────────────────────────────────────────────────────────────────────────
    #  Hilo principal — captura a 60 FPS + overlay GPU
    # ──────────────────────────────────────────────────────────────────────────

    def _capture_loop(self, cap: cv2.VideoCapture, ocl_ok: bool) -> None:
        """
        Rate-limiter con deadline acumulativo (perf_counter_ns).
        Mide FPS real cada 30 frames para el HUD.
        Si --display está activo, renderiza el overlay en GPU Mali.
        """
        deadline_ns  = time.perf_counter_ns()
        fps_ts_start = time.perf_counter()
        fps_count    = 0

        if self._show_display:
            cv2.namedWindow("Cronometraje — YOLO26 + NPU Zhouyi + Mali OpenCL",
                            cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Cronometraje — YOLO26 + NPU Zhouyi + Mali OpenCL",
                             960, 540)

        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                logger.warning("cap.read() falló — reintentando...")
                time.sleep(0.01)
                continue

            ts_ns = time.time_ns()
            self._frame_deque.append(_RawFrame(frame, ts_ns))
            self._n_frames += 1
            fps_count      += 1

            # FPS real cada 30 frames
            if fps_count == 30:
                elapsed = time.perf_counter() - fps_ts_start
                self._fps_real  = 30 / elapsed if elapsed > 0 else 0
                fps_ts_start    = time.perf_counter()
                fps_count       = 0

            # Overlay en GPU y visualización
            if self._show_display:
                with self._tracks_lock:
                    tracks_snap   = list(self._current_tracks)
                    cruzados_snap = set(self._cruzados_ids)
                with self._last_cruce_lock:
                    last_snap = dict(self._last_cruce)

                rendered = _draw_overlay(
                    frame, tracks_snap, cruzados_snap,
                    self._fps_real, self._npu_ms, ocl_ok,
                )
                cv2.imshow("Cronometraje — YOLO26 + NPU Zhouyi + Mali OpenCL", rendered)

                # Ventana emergente con foto en alta calidad
                _show_crossing_window(last_snap)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            # Rate-limiter de nanosegundos
            deadline_ns += FRAME_BUDGET_NS
            slack_ns     = deadline_ns - time.perf_counter_ns()
            if slack_ns > 500_000:
                time.sleep(slack_ns * 1e-9)
            elif slack_ns < -FRAME_BUDGET_NS:
                deadline_ns = time.perf_counter_ns()

    # ──────────────────────────────────────────────────────────────────────────
    #  Thread-1 — Inferencia NPU Zhouyi
    # ──────────────────────────────────────────────────────────────────────────

    def _inference_loop(self) -> None:
        while not self._stop.is_set():
            if not self._frame_deque:
                time.sleep(0.001)
                continue

            raw = self._frame_deque[0]

            t0     = time.perf_counter_ns()
            tracks = self._npu.run(raw.frame)
            self._npu_ms = (time.perf_counter_ns() - t0) / 1e6

            # Compartir tracks con el hilo de overlay
            with self._tracks_lock:
                self._current_tracks = tracks

            df = _DetFrame(frame=raw.frame, tracks=tracks, ts_ns=raw.ts_ns)
            try:
                self._detect_q.put_nowait(df)
            except queue.Full:
                try:
                    self._detect_q.get_nowait()
                except queue.Empty:
                    pass
                self._detect_q.put_nowait(df)

            # Limpiar tracks extintos del detector de cruce
            active = self._npu.active_track_ids()
            for tid in list(self._detector._tracks):
                if tid not in active:
                    self._detector.limpiar_track(tid)

    # ──────────────────────────────────────────────────────────────────────────
    #  Thread-2 — Detección de cruce + log de cronometraje
    # ──────────────────────────────────────────────────────────────────────────

    def _crossing_loop(self) -> None:
        """
        Por cada track evaluado, llama a detectar_cruce().
        Cuando retorna True:
          1. Lee el ts_ns exacto del estado interno del detector.
          2. Llama a _log_cruce() → imprime en terminal el banner de tiempo.
          3. Encola CropJob para el worker GPU.
        """
        while not self._stop.is_set():
            try:
                df: _DetFrame = self._detect_q.get(timeout=0.1)
            except queue.Empty:
                continue

            for track in df.tracks:
                cruzó = self._detector.detectar_cruce(
                    track_id  = track.track_id,
                    y_centro  = track.y_centro,
                    con_casco = track.con_casco,
                )
                if cruzó:
                    # ts_ns exacto capturado por detectar_cruce() con time.time_ns()
                    ts_ns = self._detector._tracks[track.track_id].ultimo_cruce_ns

                    # ── MENSAJE DE CRONOMETRAJE EN TERMINAL ───────────────────
                    _log_cruce(track.track_id, ts_ns)

                    self._n_cruces += 1

                    # Marcar visualmente en el overlay por 3 segundos
                    with self._tracks_lock:
                        self._cruzados_ids.add(track.track_id)

                    # Programar limpieza del color tras cooldown
                    tid_local = track.track_id
                    threading.Timer(
                        3.0,
                        lambda t=tid_local: self._cruzados_ids.discard(t),
                    ).start()

                    # ── Solicitar recorte GPU al MaliCropWorker ───────────────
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
        Consume DBRecord producidos por MaliCropWorker (que incluyen
        foto_meta_path ya disponible) y los persiste en SQLite.
        """
        while not self._stop.is_set():
            try:
                rec: DBRecord = self._db_q.get(timeout=0.5)
            except queue.Empty:
                continue

            tiempo_cruce = datetime.fromtimestamp(
                rec.ts_ns / 1e9, tz=timezone.utc
            )
            id_reg = self._db.registrar_cruce(
                track_id       = rec.track_id,
                con_casco      = rec.con_casco,
                dorsal         = rec.dorsal,
                foto_meta_path = rec.foto_meta_path,
                tiempo_cruce   = tiempo_cruce,
            )

            # Actualizar panel cv2 (esquina inferior derecha)
            dt = tiempo_cruce.astimezone()
            tiempo_str = dt.strftime("%H:%M:%S.") + f"{dt.microsecond//1000:03d}"
            with self._last_cruce_lock:
                self._last_cruce = {
                    "track_id":  rec.track_id,
                    "ts_ns":     rec.ts_ns,
                    "foto_path": rec.foto_meta_path,
                    "tiempo_str": tiempo_str,
                    "con_casco": rec.con_casco,
                }

            # Popup Tkinter con foto en alta resolución + entrada de dorsal
            if id_reg is not None:
                self._popup.nuevo_cruce(
                    id_registro = id_reg,
                    track_id    = rec.track_id,
                    ts_ns       = rec.ts_ns,
                    foto_path   = rec.foto_meta_path,
                    con_casco   = rec.con_casco,
                )

    # ──────────────────────────────────────────────────────────────────────────
    #  Helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _open_camera(self) -> cv2.VideoCapture:
        # V4L2 backend para acceso directo al dispositivo USB
        cap = cv2.VideoCapture(self._camera_src, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"No se pudo abrir la cámara: {self._camera_src!r}")

        # Forzar MJPEG: reduce el ancho de banda USB 2.0 de ~600 MB/s (YUY2)
        # a ~15 MB/s, permitiendo 1080p @ 30 FPS sin saturar el bus
        cap.set(cv2.CAP_PROP_FOURCC,     cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_FPS,          TARGET_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # frame siempre fresco, sin cola interna

        w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cc  = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc_str = "".join(chr((cc >> 8*i) & 0xFF) for i in range(4))
        dev = f"/dev/video{self._camera_src}" if isinstance(self._camera_src, int) \
              else self._camera_src
        logger.info(
            "Cámara USB: %dx%d @ %.0f FPS  codec=%s  (%s)",
            w, h, fps, fourcc_str, dev,
        )
        return cap


# ─── CLI ──────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Cronometraje de ciclistas — YOLO26 + NPU Zhouyi + Mali OpenCL"
    )
    p.add_argument("--camera",  default=CAMERA_SRC,  help="Índice V4L2 o URL RTSP")
    p.add_argument("--model",   default=MODEL_PATH,  help="Ruta al modelo ONNX")
    p.add_argument("--db",      default=DB_PATH,     help="Ruta a la base de datos SQLite")
    p.add_argument("--captures",default=CAPTURES_DIR,help="Directorio para recortes JPEG")
    p.add_argument("--display", action="store_true", default=SHOW_DISPLAY,
                   help="Mostrar ventana de video con overlay")
    p.add_argument("--no-display", dest="display", action="store_false",
                   help="Modo headless (sin ventana de video)")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    # Convertir --camera a int si es numérico
    camera_src: int | str = args.camera
    try:
        camera_src = int(args.camera)
    except (ValueError, TypeError):
        pass   # es una URL, se deja como string

    pipeline = TimingPipeline(
        camera_src   = camera_src,
        model_path   = args.model,
        db_path      = args.db,
        captures_dir = args.captures,
        show_display = args.display,
    )

    # Ctrl+C — parada limpia
    def _sigint(_sig, _frame):
        print(f"\n{_ROJO}  Interrupción recibida — cerrando pipeline...{_RESET}")
        pipeline._stop.set()

    signal.signal(signal.SIGINT, _sigint)

    try:
        pipeline.run()
    except RuntimeError as e:
        logger.error("%s%s%s", _ROJO, e, _RESET)
        sys.exit(1)


if __name__ == "__main__":
    main()
