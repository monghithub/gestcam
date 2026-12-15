"""Desaparición básica: fundido de la silueta con el fondo limpio."""

from __future__ import annotations

from gestocam.background import Masks
from gestocam.effects.base import Effect, EffectParams, hide_person, smoothstep
from gestocam.frame import Image
from gestocam.vision.types import Observation


class FadeParams(EffectParams):
    duration_s: float = 0.5


class Fade(Effect):
    name = "fade"
    Params = FadeParams

    def render(
        self, u: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        if masks is None:
            return frame
        return hide_person(frame, masks, smoothstep(0.0, 1.0, u))
