"""
npu_engine.py — Inferencia YOLO sobre la NPU Zhouyi del CIX P1.

Backends soportados:
  .cix  → NOE_Engine (EngineInfer) nativo — ~22ms/frame en NPU Zhouyi AIPU
  .onnx → onnxruntime CPUExecutionProvider — fallback sin NPU

Flujo por frame:
  BGR frame → letterbox 640×640 → NCHW float32
    → EngineInfer.forward() o session.run()
    → NMS → SimpleTracker (IOU greedy) → list[Track]
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)

# ─── NOE Engine (NPU nativo via libnoe + modelo .cix) ─────────────────────────
try:
    sys.path.insert(0, "/home/orangepi/yolo_npu/ai_model_hub_25_Q3/utils")
    from NOE_Engine import EngineInfer as _EngineInfer
    _NOE_AVAILABLE = True
except Exception as _e:
    _EngineInfer    = None
    _NOE_AVAILABLE  = False
    logger.warning("NOE_Engine no disponible: %s", _e)

# ─── Clases del modelo ────────────────────────────────────────────────────────
PERSON_CLASS = 0   # ciclista / corredor
HELMET_CLASS = 1   # casco de seguridad


# ─── Tipos públicos ───────────────────────────────────────────────────────────

@dataclass
class Detection:
    """Detección raw de un objeto en un único frame."""
    bbox_xyxy:  tuple[int, int, int, int]
    confidence: float
    class_id:   int


@dataclass
class Track:
    """Objeto con identidad persistente asignada por el tracker."""
    track_id:  int
    bbox_xyxy: tuple[int, int, int, int]
    class_id:  int
    con_casco: bool
    y_centro:  float                        # (bbox[1] + bbox[3]) / 2


# ─── SimpleTracker ────────────────────────────────────────────────────────────

@dataclass
class _TrackState:
    track_id:  int
    bbox:      tuple[int, int, int, int]
    class_id:  int
    age:       int = 0
    hits:      int = 1


def _iou(a: tuple, b: tuple) -> float:
    xi1, yi1 = max(a[0], b[0]), max(a[1], b[1])
    xi2, yi2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.0


class SimpleTracker:
    """Tracker greedy por IOU — suficiente para <20 ciclistas a 30 FPS."""

    def __init__(
        self,
        iou_threshold: float = 0.35,
        max_age:       int   = 15,
        min_hits:      int   = 2,
    ) -> None:
        self._iou_thr  = iou_threshold
        self._max_age  = max_age
        self._min_hits = min_hits
        self._tracks:  dict[int, _TrackState] = {}
        self._next_id: int = 1

    def update(self, detections: list[Detection]) -> list[_TrackState]:
        person_dets = [d for d in detections if d.class_id == PERSON_CLASS]

        for t in self._tracks.values():
            t.age += 1

        matched_tids: set[int] = set()
        matched_dids: set[int] = set()

        pairs = sorted(
            ((_iou(t.bbox, d.bbox_xyxy), tid, did)
             for tid, t in self._tracks.items()
             for did, d in enumerate(person_dets)),
            reverse=True,
        )
        for score, tid, did in pairs:
            if score < self._iou_thr:
                break
            if tid in matched_tids or did in matched_dids:
                continue
            self._tracks[tid].bbox  = person_dets[did].bbox_xyxy
            self._tracks[tid].age   = 0
            self._tracks[tid].hits += 1
            matched_tids.add(tid)
            matched_dids.add(did)

        for did, det in enumerate(person_dets):
            if did not in matched_dids:
                self._tracks[self._next_id] = _TrackState(
                    track_id=self._next_id, bbox=det.bbox_xyxy, class_id=det.class_id,
                )
                self._next_id += 1

        self._tracks = {
            tid: t for tid, t in self._tracks.items() if t.age <= self._max_age
        }
        return [t for t in self._tracks.values() if t.hits >= self._min_hits]

    def active_ids(self) -> set[int]:
        return set(self._tracks.keys())


# ─── Motor de inferencia ──────────────────────────────────────────────────────

class NPUEngine:
    """
    Inferencia YOLO en la NPU Zhouyi del CIX P1.

    Prioridad de backends:
      1. .cix  → EngineInfer nativo (libnoe) — ~22ms/frame, sin overhead Python
      2. .onnx → onnxruntime CPU             — fallback, ~130ms/frame
    """

    def __init__(
        self,
        model_path:   str,
        input_wh:     tuple[int, int] = (640, 640),
        conf_thresh:  float           = 0.45,
        iou_thresh:   float           = 0.45,
        person_class: int             = PERSON_CLASS,
        helmet_class: int             = HELMET_CLASS,
    ) -> None:
        self._wh         = input_wh
        self._conf       = conf_thresh
        self._iou        = iou_thresh
        self._person_cls = person_class
        self._helmet_cls = helmet_class
        self._tracker    = SimpleTracker()
        self._engine     = None
        self._session    = None
        self._input_name = None

        if model_path.endswith(".cix"):
            if not _NOE_AVAILABLE:
                raise RuntimeError(
                    "NOE_Engine no disponible — no se puede cargar modelo .cix\n"
                    "Asegurate de que LD_LIBRARY_PATH incluya /usr/share/cix/lib"
                )
            logger.info("Cargando modelo .cix en NPU nativa (EngineInfer): %s", model_path)
            self._engine   = _EngineInfer(model_path)
            self._provider = "NPU-CIX"
            logger.info("Modelo .cix cargado OK")
        else:
            logger.info("Cargando modelo ONNX en CPU: %s", model_path)
            self._session    = ort.InferenceSession(
                model_path, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
            self._provider   = "CPU"
            logger.info("Modelo ONNX cargado OK")

    @property
    def provider(self) -> str:
        return self._provider

    # ──────────────────────────────────────────────────────────────────────────

    def run(self, frame: np.ndarray) -> list[Track]:
        """Preprocesa → infiere → NMS → tracker → Track[]."""
        tensor, scale, (pad_x, pad_y) = self._preprocess(frame)

        t0 = time.perf_counter_ns()
        if self._engine is not None:
            raw_out = self._engine.forward(tensor)[0]
            raw_out = raw_out.reshape(1, 84, 8400)
        else:
            raw_out = self._session.run(None, {self._input_name: tensor})[0]
        logger.debug("Infer %.2f ms", (time.perf_counter_ns() - t0) / 1e6)

        dets   = self._postprocess(raw_out, scale, pad_x, pad_y, frame.shape)
        states = self._tracker.update(dets)
        return self._build_tracks(states, dets)

    def active_track_ids(self) -> set[int]:
        return self._tracker.active_ids()

    # ──────────────────────────────────────────────────────────────────────────

    def _preprocess(self, frame: np.ndarray):
        tw, th  = self._wh
        h0, w0  = frame.shape[:2]
        scale   = min(tw / w0, th / h0)
        nw, nh  = int(w0 * scale), int(h0 * scale)
        pad_x, pad_y = (tw - nw) // 2, (th - nh) // 2

        canvas  = np.full((th, tw, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(
            frame, (nw, nh), interpolation=cv2.INTER_LINEAR
        )
        tensor = (
            cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            .astype(np.float32) / 255.0
        ).transpose(2, 0, 1)[np.newaxis]
        return tensor, scale, (pad_x, pad_y)

    def _postprocess(self, output, scale, pad_x, pad_y, orig_shape) -> list[Detection]:
        out = output.squeeze(0)
        if out.shape[0] < out.shape[1]:
            out = out.T

        coords    = out[:, :4]
        class_sc  = out[:, 4:]
        class_ids = class_sc.argmax(axis=1)
        confs     = class_sc.max(axis=1)

        target = {self._person_cls, self._helmet_cls}
        mask   = (confs >= self._conf) & np.isin(class_ids, list(target))
        coords, confs, class_ids = coords[mask], confs[mask], class_ids[mask]
        if len(coords) == 0:
            return []

        xyxy = self._cxcywh_to_xyxy(coords)
        xywh = [[float(x1), float(y1), float(x2-x1), float(y2-y1)]
                for x1, y1, x2, y2 in xyxy]
        idxs = cv2.dnn.NMSBoxes(xywh, confs.tolist(), self._conf, self._iou)
        if len(idxs) == 0:
            return []

        h0, w0 = orig_shape[:2]
        dets: list[Detection] = []
        for i in idxs.flatten():
            x1 = int(np.clip((xyxy[i, 0] - pad_x) / scale, 0, w0))
            y1 = int(np.clip((xyxy[i, 1] - pad_y) / scale, 0, h0))
            x2 = int(np.clip((xyxy[i, 2] - pad_x) / scale, 0, w0))
            y2 = int(np.clip((xyxy[i, 3] - pad_y) / scale, 0, h0))
            dets.append(Detection(
                bbox_xyxy=(x1, y1, x2, y2),
                confidence=float(confs[i]),
                class_id=int(class_ids[i]),
            ))
        return dets

    def _build_tracks(self, states: list[_TrackState], detections: list[Detection]) -> list[Track]:
        helmets = [d.bbox_xyxy for d in detections if d.class_id == self._helmet_cls]
        tracks  = []
        for s in states:
            con_casco = any(_iou(s.bbox, h) > 0.2 for h in helmets)
            _, y1, _, y2 = s.bbox
            tracks.append(Track(
                track_id  = s.track_id,
                bbox_xyxy = s.bbox,
                class_id  = s.class_id,
                con_casco = con_casco,
                y_centro  = (y1 + y2) / 2.0,
            ))
        return tracks

    @staticmethod
    def _cxcywh_to_xyxy(b: np.ndarray) -> np.ndarray:
        out = np.empty_like(b)
        out[:, 0] = b[:, 0] - b[:, 2] / 2
        out[:, 1] = b[:, 1] - b[:, 3] / 2
        out[:, 2] = b[:, 0] + b[:, 2] / 2
        out[:, 3] = b[:, 1] + b[:, 3] / 2
        return out
