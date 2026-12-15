"""Inferencia sobre una copia reducida del fotograma: manos en cada fotograma y cara cada N."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import mediapipe as mp

from gestocam.config import VisionConfig
from gestocam.frame import Image
from gestocam.vision.face import FaceTracker
from gestocam.vision.hands import HandTracker
from gestocam.vision.models import default_models_dir, model_path
from gestocam.vision.types import Face, Observation


def inference_size(width: int, height: int, target_height: int) -> tuple[int, int]:
    """Tamaño reducido con la misma proporción (nunca se amplía); ancho par."""
    if height <= target_height:
        return width, height
    w = round(width * target_height / height)
    return w - (w % 2), target_height


class VisionInference:
    def __init__(self, cfg: VisionConfig) -> None:
        models: Path = cfg.models_dir or default_models_dir()
        self._cfg = cfg
        self.hands = HandTracker(
            model_path("hand_landmarker", models),
            cfg.num_hands,
            cfg.min_hand_detection,
            cfg.min_hand_presence,
            cfg.min_hand_tracking,
        )
        self.face = FaceTracker(model_path("face_detector", models), cfg.min_face_detection)
        self._count = 0
        self._last_ts = -1
        self._last_face: Face | None = None

    def _timestamp(self, t: float) -> int:
        ts = max(int(t * 1000), self._last_ts + 1)  # MediaPipe exige marcas crecientes
        self._last_ts = ts
        return ts

    def run(self, img: Image, t: float, timings: dict[str, float] | None = None) -> Observation:
        timings = {} if timings is None else timings
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        size = inference_size(w, h, self._cfg.inference_height)
        small = img if size == (w, h) else cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = self._timestamp(t)
        t1 = time.perf_counter()
        hands = self.hands.detect(mp_img, ts)
        t2 = time.perf_counter()
        if self._count % self._cfg.face_every == 0:
            self._last_face = self.face.detect(mp_img, ts)
            timings["face"] = time.perf_counter() - t2
        self._count += 1
        timings["prep"] = t1 - t0
        timings["hands"] = t2 - t1
        return Observation(aspect=w / h, hands=hands, face=self._last_face, t=t)

    def close(self) -> None:
        self.hands.close()
        self.face.close()
