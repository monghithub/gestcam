"""Expresión facial con MediaPipe FaceLandmarker: guiños, boca abierta y cejas.

Los «blendshapes» (eyeBlinkLeft…) dan cuánto está cerrado cada ojo, pero su convención de
izquierda/derecha depende de si la imagen está en espejo. Para no depender de ello, el ojo
cerrado se identifica con la geometría de la malla: el que tiene menor apertura (distancia
entre párpados / ancho del ojo) es el guiñado. En la malla canónica de MediaPipe, los
puntos 33/133/159/145 son el ojo derecho de la persona y 362/263/386/374 el izquierdo.
"""

from __future__ import annotations

from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from gestocam.vision.types import Expression

RIGHT_EYE = (33, 133, 159, 145)  # esquinas exterior e interior, párpado superior e inferior
LEFT_EYE = (263, 362, 386, 374)
TEMPLES = (234, 454)


def eye_opening(pts: np.ndarray, eye: tuple[int, int, int, int]) -> float:
    outer, inner, top, bottom = (pts[i] for i in eye)
    width = float(np.linalg.norm(outer - inner))
    return float(np.linalg.norm(top - bottom)) / max(width, 1e-6)


def build_expression(pts: np.ndarray, scores: dict[str, float], aspect: float) -> Expression:
    """pts: (N, 2) normalizados. scores: blendshapes por nombre."""
    metric = pts * np.array([aspect, 1.0], np.float32)
    open_l, open_r = eye_opening(metric, LEFT_EYE), eye_opening(metric, RIGHT_EYE)
    b1, b2 = scores.get("eyeBlinkLeft", 0.0), scores.get("eyeBlinkRight", 0.0)
    hi, lo = max(b1, b2), min(b1, b2)
    blink_left, blink_right = (hi, lo) if open_l < open_r else (lo, hi)
    brow = max(
        scores.get("browInnerUp", 0.0),
        (scores.get("browOuterUpLeft", 0.0) + scores.get("browOuterUpRight", 0.0)) / 2,
    )
    eye_l = pts[[LEFT_EYE[0], LEFT_EYE[1]]].mean(axis=0)
    eye_r = pts[[RIGHT_EYE[0], RIGHT_EYE[1]]].mean(axis=0)
    width = float(abs(pts[TEMPLES[1], 0] - pts[TEMPLES[0], 0]))
    return Expression(
        float(blink_left),
        float(blink_right),
        float(scores.get("jawOpen", 0.0)),
        float(brow),
        (float(eye_l[0]), float(eye_l[1])),
        (float(eye_r[0]), float(eye_r[1])),
        width,
    )


class ExpressionTracker:
    def __init__(self, model: Path) -> None:
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, image: mp.Image, timestamp_ms: int) -> Expression | None:
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.face_landmarks:
            return None
        pts = np.array([(p.x, p.y) for p in result.face_landmarks[0]], dtype=np.float32)
        shapes = result.face_blendshapes[0] if result.face_blendshapes else []
        scores = {c.category_name: float(c.score or 0.0) for c in shapes if c.category_name}
        return build_expression(pts, scores, image.width / image.height)

    def close(self) -> None:
        self._landmarker.close()
