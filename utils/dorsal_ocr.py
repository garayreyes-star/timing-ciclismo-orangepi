"""
dorsal_ocr.py — Lectura de número de dorsal con EasyOCR.

El dorsal va al frente de la bici: recortamos la mitad inferior del
bounding box del ciclista (donde está el manillar/cuadro) y buscamos
solo dígitos en ese recorte.

EasyOCR se inicializa una sola vez (Reader es costoso, ~3 s la primera vez).
Las inferencias posteriores son rápidas (~50–150 ms en CPU ARM).
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Umbral mínimo de confianza para aceptar un resultado OCR
CONF_MIN: float = 0.50

# Proporción del bbox a usar — tomamos la mitad INFERIOR donde va el dorsal
# (en la bici el dorsal está en el cuadro/manillar, no en el casco)
DORSAL_TOP_RATIO: float = 0.40   # empezar desde el 40 % superior del bbox


def _preprocess(roi: np.ndarray) -> np.ndarray:
    """
    Preprocesa el recorte para maximizar la legibilidad del número:
      1. Escala de grises
      2. Upscale x2 (EasyOCR rinde mejor con texto más grande)
      3. CLAHE para mejorar contraste
      4. Umbralización adaptativa inversa (texto oscuro sobre blanco)
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Upscale ×2
    h, w = gray.shape
    gray = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    gray = clahe.apply(gray)

    # Umbral adaptativo (mejor que Otsu para fondos no uniformes)
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 15, 10,
    )
    return binary


class DorsalOCR:
    """
    Lector de dorsales usando EasyOCR.

    Uso::

        ocr = DorsalOCR()          # inicializar una sola vez
        dorsal = ocr.leer(frame, bbox_xyxy)
        # → "42" | "N/A"
    """

    def __init__(self, gpu: bool = False) -> None:
        """
        Args:
            gpu: True activa CUDA/OpenCL si está disponible.
                 En Orange Pi usamos False (CPU ARM es suficiente).
        """
        import easyocr  # importación diferida para no ralentizar el arranque
        logger.info("Inicializando EasyOCR (primera carga ~3 s)…")
        self._reader = easyocr.Reader(
            ["en"],          # solo inglés — suficiente para dígitos
            gpu=gpu,
            verbose=False,
        )
        logger.info("EasyOCR listo")

    # ──────────────────────────────────────────────────────────────────────────

    def leer(
        self,
        frame:     np.ndarray,
        bbox_xyxy: tuple[int, int, int, int],
    ) -> str:
        """
        Recorta la zona del dorsal del frame y devuelve el número leído.

        Args:
            frame:     imagen BGR completa.
            bbox_xyxy: bounding box del ciclista (x1, y1, x2, y2).

        Returns:
            Cadena con el número (ej. "42"), o "N/A" si no se pudo leer.
        """
        roi = self._roi_dorsal(frame, bbox_xyxy)
        if roi is None:
            return "N/A"

        img = _preprocess(roi)

        try:
            results = self._reader.readtext(
                img,
                allowlist="0123456789",   # solo dígitos
                detail=1,
                paragraph=False,
            )
        except Exception:
            logger.exception("EasyOCR error")
            return "N/A"

        return self._mejor_resultado(results)

    # ──────────────────────────────────────────────────────────────────────────
    #  Helpers privados
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _roi_dorsal(
        frame:     np.ndarray,
        bbox_xyxy: tuple[int, int, int, int],
    ) -> Optional[np.ndarray]:
        """
        Recorta la zona inferior del bounding box donde está el dorsal.
        Retorna None si el recorte es demasiado pequeño.
        """
        x1, y1, x2, y2 = bbox_xyxy
        h_total = y2 - y1
        if h_total < 20 or (x2 - x1) < 20:
            return None

        # Dorsal en la parte inferior: desde DORSAL_TOP_RATIO×h hasta el final
        y_start = y1 + int(h_total * DORSAL_TOP_RATIO)
        roi = frame[y_start:y2, x1:x2]

        if roi.size == 0:
            return None
        return roi

    @staticmethod
    def _mejor_resultado(results: list) -> str:
        """
        De todos los textos detectados, devuelve el de mayor confianza
        que contenga solo dígitos y tenga entre 1 y 4 caracteres.
        """
        candidatos = []
        for (_bbox, texto, conf) in results:
            texto_limpio = re.sub(r"\D", "", texto)   # quitar no-dígitos
            if texto_limpio and 1 <= len(texto_limpio) <= 4 and conf >= CONF_MIN:
                candidatos.append((conf, texto_limpio))

        if not candidatos:
            return "N/A"

        # El de mayor confianza
        candidatos.sort(reverse=True)
        return candidatos[0][1]
