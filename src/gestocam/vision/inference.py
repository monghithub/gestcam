"""Inferencia sobre una copia reducida del fotograma: manos en cada fotograma, cara cada N
y segmentación de persona solo cuando un efecto la necesita.

Si el procesado no cabe en el presupuesto, se baja la resolución de inferencia por
escalones (nunca la de salida) y se recupera cuando sobra margen."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import mediapipe as mp

from gestocam.config import PerformanceConfig, VisionConfig
from gestocam.frame import Image
from gestocam.vision.expression import ExpressionTracker
from gestocam.vision.face import FaceTracker
from gestocam.vision.hands import HandTracker
from gestocam.vision.models import default_models_dir, model_path
from gestocam.vision.segmentation import PersonSegmenter
from gestocam.vision.types import Expression, Face, FloatArray, Hand, Observation

log = logging.getLogger(__name__)


def inference_size(width: int, height: int, target_height: int) -> tuple[int, int]:
    """Tamaño reducido con la misma proporción (nunca se amplía); ancho par."""
    if height <= target_height:
        return width, height
    w = round(width * target_height / height)
    return w - (w % 2), target_height


class AdaptiveResolution:
    """Elige la altura de inferencia según el tiempo de procesado medido."""

    def __init__(self, base_height: int, cfg: PerformanceConfig) -> None:
        steps = sorted(
            {h for h in cfg.inference_heights if h <= base_height} | {base_height}, reverse=True
        )
        self.steps = steps
        self.level = 0
        self._cfg = cfg
        self._ema_ms: float | None = None
        self._since_change = 0.0

    @property
    def height(self) -> int:
        return self.steps[min(self.level, len(self.steps) - 1)]

    @property
    def hands_every(self) -> int:
        """Último recurso, tras la resolución mínima: detectar manos 1 de cada 2 fotogramas."""
        return 2 if self.level >= len(self.steps) else 1

    def report(self, process_ms: float, dt: float) -> None:
        if not self._cfg.adaptive:
            return
        self._ema_ms = process_ms if self._ema_ms is None else 0.9 * self._ema_ms + 0.1 * process_ms
        self._since_change += dt
        budget = self._cfg.budget_ms
        if self._since_change >= 1.0 and self._ema_ms > budget and self.level < len(self.steps):
            self._change(+1)
        elif self._since_change >= 3.0 and self._ema_ms < 0.6 * budget and self.level > 0:
            self._change(-1)

    def _change(self, step: int) -> None:
        self.level += step
        self._since_change = 0.0
        log.info(
            "Resolución de inferencia: %dp, manos cada %d fotograma(s) (procesado medio %.1f ms)",
            self.height,
            self.hands_every,
            self._ema_ms or 0.0,
        )


class VisionInference:
    def __init__(
        self,
        cfg: VisionConfig,
        perf: PerformanceConfig | None = None,
        expressions: bool = False,
    ) -> None:
        """`expressions`: cargar también FaceLandmarker (solo si hay gestos de cara)."""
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
        self.segmenter = PersonSegmenter(model_path("selfie_segmenter", models))
        self.expressions: ExpressionTracker | None = None
        if expressions:
            self.expressions = ExpressionTracker(model_path("face_landmarker", models))
        self._last_expression: Expression | None = None
        self.resolution = AdaptiveResolution(cfg.inference_height, perf or PerformanceConfig())
        self._count = 0
        self._last_ts = -1
        self._last_face: Face | None = None
        self._last_hands: list[Hand] | None = None
        self._last_image: tuple[mp.Image, int] | None = None

    def _timestamp(self, t: float) -> int:
        ts = max(int(t * 1000), self._last_ts + 1)  # MediaPipe exige marcas crecientes
        self._last_ts = ts
        return ts

    def run(
        self,
        img: Image,
        t: float,
        timings: dict[str, float] | None = None,
        want_mask: bool = False,
    ) -> Observation:
        timings = {} if timings is None else timings
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        size = inference_size(w, h, self.resolution.height)
        small = img if size == (w, h) else cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = self._timestamp(t)
        self._last_image = (mp_img, ts)
        t1 = time.perf_counter()
        if self._count % self.resolution.hands_every == 0 or self._last_hands is None:
            self._last_hands = self.hands.detect(mp_img, ts)
        hands = self._last_hands
        t2 = time.perf_counter()
        if self._count % self._cfg.face_every == 0:
            self._last_face = self.face.detect(mp_img, ts)
            if self.expressions is not None:
                self._last_expression = self.expressions.detect(mp_img, ts)
            timings["face"] = time.perf_counter() - t2
        self._count += 1
        timings["prep"] = t1 - t0
        timings["hands"] = t2 - t1
        obs = Observation(
            aspect=w / h,
            hands=hands,
            face=self._last_face,
            t=t,
            expression=self._last_expression,
        )
        if want_mask:
            obs.person_mask = self.segment_last(timings)
        return obs

    def segment_last(self, timings: dict[str, float] | None = None) -> FloatArray | None:
        """Segmenta el último fotograma inferido (para pedir la máscara a posteriori)."""
        if self._last_image is None:
            return None
        t0 = time.perf_counter()
        mp_img, ts = self._last_image
        mask = self.segmenter.segment(mp_img, ts)
        if timings is not None:
            timings["segment"] = time.perf_counter() - t0
        return mask

    def report(self, process_s: float, dt: float) -> None:
        self.resolution.report(process_s * 1000, dt)

    def close(self) -> None:
        self.hands.close()
        self.face.close()
        self.segmenter.close()
        if self.expressions is not None:
            self.expressions.close()
