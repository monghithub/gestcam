"""Procesador principal: inferencia -> gestos -> (efectos, hito d) -> imagen de salida."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Protocol

from gestocam.config import AppConfig, GesturesConfig
from gestocam.frame import Frame, Image
from gestocam.gestures.classifier import Classification, GestureClassifier
from gestocam.gestures.state_machine import GestureEvent, GestureStateMachine
from gestocam.overlay import draw_overlay
from gestocam.pipeline import PassthroughProcessor
from gestocam.vision.types import Observation

log = logging.getLogger(__name__)


class Inference(Protocol):
    def run(self, img: Image, t: float, timings: dict[str, float] | None = None) -> Observation: ...

    def close(self) -> None: ...


class GestureEngine:
    """Clasificador por fotograma + máquina de estados de confirmación."""

    def __init__(self, cfg: GesturesConfig) -> None:
        self.classifier = GestureClassifier(cfg)
        self.state = GestureStateMachine(
            cfg.hold_s,
            cfg.min_frames,
            cfg.grace_frames,
            cfg.cooldown_s,
            max_speed=cfg.max_speed,
        )

    def update(self, obs: Observation) -> tuple[Classification, GestureEvent | None]:
        cls = self.classifier.classify(obs)
        return cls, self.state.update(cls.gesture, obs.t, cls.match)


class VisionProcessor:
    def __init__(
        self,
        cfg: AppConfig,
        inference: Inference,
        overlay: bool = False,
        on_event: Callable[[GestureEvent], None] | None = None,
    ) -> None:
        self._cfg = cfg
        self._inference = inference
        self._base = PassthroughProcessor(cfg.output)
        self.engine = GestureEngine(cfg.gestures)
        self._overlay = overlay
        self._on_event = on_event
        self.events: list[GestureEvent] = []

    def process(self, frame: Frame) -> Image:
        obs = self._inference.run(frame.image, frame.t_capture, frame.timings)
        t0 = time.perf_counter()
        cls, event = self.engine.update(obs)
        frame.timings["gestures"] = time.perf_counter() - t0
        if event is not None:
            log.info("Gesto confirmado: %s", event.gesture)
            self.events.append(event)
            if self._on_event is not None:
                self._on_event(event)
        img = self._base.process(frame)
        if self._overlay:
            img = img.copy()
            draw_overlay(
                img,
                obs,
                cls,
                self.engine.state,
                self._cfg.output.mirror,
                self._cfg.gestures.thresholds.forehead_offset,
            )
        return img

    def close(self) -> None:
        self._inference.close()
