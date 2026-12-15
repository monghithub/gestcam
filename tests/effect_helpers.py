"""Escena sintética para probar efectos: fondo, persona y máscaras conocidas."""

from __future__ import annotations

import numpy as np

from gestocam.background import Masks, mask_bbox
from gestocam.effects.base import Direction, Effect, EffectContext

W, H = 160, 90


def scene() -> tuple[np.ndarray, np.ndarray, Masks]:
    """(fotograma con persona, fondo, máscaras). Fondo gris 60, persona rojo puro."""
    plate = np.full((H, W, 3), 60, dtype=np.uint8)
    frame = plate.copy()
    tight = np.zeros((H, W), dtype=np.float32)
    tight[25:85, 65:95] = 1.0
    frame[tight > 0] = (0, 0, 255)
    person = np.zeros_like(tight)
    person[22:88, 62:98] = 1.0
    return frame, plate, Masks(person, tight, plate, mask_bbox(person, 0.01, pad=2))


def run(
    effect: Effect,
    direction: Direction,
    fps: float = 30.0,
    anchor: tuple[float, float] | None = (80.0, 40.0),
) -> list[np.ndarray]:
    frame, _, masks = scene()
    effect.start(EffectContext(direction, (W, H), np.random.default_rng(0), anchor))
    out = []
    for _ in range(1000):
        out.append(effect.update(1 / fps, frame, masks, None))
        if effect.is_finished():
            break
    return out


def person_visibility(img: np.ndarray) -> float:
    """Cuánto rojo de la persona queda en su zona (1 = toda, 0 = nada)."""
    region = img[30:80, 70:90].astype(np.float32)
    red = (region[:, :, 2] - region[:, :, :2].mean(axis=2)) / 255.0
    return float(np.clip(red, 0, 1).mean())
