"""Estrella de guiño: el destello de cuatro puntas de anime que aparece junto al ojo (o en
el punto del gesto), gira, crece y se apaga, con un par de chispas pequeñas."""

from __future__ import annotations

import cv2
import numpy as np

from gestocam.background import Masks
from gestocam.effects.base import Effect, EffectParams, add_light, bell
from gestocam.frame import Image
from gestocam.vision.types import Observation


def star(size: int, points: int = 4, sharp: float = 0.18) -> np.ndarray:
    """Máscara (size, size) float32 de una estrella de `points` puntas con halo."""
    c = (size - 1) / 2
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) - c
    r = np.hypot(xx, yy) / c
    ang = np.arctan2(yy, xx)
    spike = np.abs(np.cos(ang * points / 2)) ** (1 / max(sharp, 1e-3))
    shape = np.clip(1 - r / np.maximum(spike, 0.08), 0, 1) ** 2
    glow = np.exp(-((r / 0.25) ** 2)) * 0.8
    return (shape + glow).astype(np.float32)


class TwinkleParams(EffectParams):
    duration_s: float = 0.9
    size: float = 0.16  # tamaño de la estrella, en fracción del alto de la imagen
    color: tuple[int, int, int] = (200, 250, 255)  # BGR blanco cálido


class Twinkle(Effect):
    """Estrella de guiño: destello de anime junto al ojo."""

    name = "twinkle"
    kind = "reaction"
    Params = TwinkleParams
    params: TwinkleParams

    def on_start(self) -> None:
        w, h = self.ctx.size
        self._anchor = self.ctx.anchor or (w * 0.6, h * 0.35)
        n = max(16, int(self.params.size * h) | 1)
        self._star = star(n)
        self._small = star(max(9, n // 3 | 1))
        rng = self.ctx.rng
        self._extra = [
            (rng.uniform(-1, 1) * n * 0.8, rng.uniform(-1, 1) * n * 0.8, rng.uniform(0.15, 0.5))
            for _ in range(3)
        ]

    def _stamp(
        self,
        light: np.ndarray,
        mask: np.ndarray,
        cx: float,
        cy: float,
        k: float,
        angle: float,
        color: np.ndarray,
    ) -> None:
        h, w = light.shape[:2]
        n = mask.shape[0]
        m = cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), angle, max(k, 1e-3))
        rot = cv2.warpAffine(mask, m, (n, n))
        x0, y0 = int(cx - n / 2), int(cy - n / 2)
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(w, x0 + n), min(h, y0 + n)
        if dx1 <= dx0 or dy1 <= dy0:
            return
        patch = rot[sy0 : sy0 + dy1 - dy0, sx0 : sx0 + dx1 - dx0]
        light[dy0:dy1, dx0:dx1] += patch[:, :, None] * color

    def render(
        self, u: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        h, w = frame.shape[:2]
        light = np.zeros((h, w, 3), np.float32)
        color = np.asarray(self.params.color, np.float32) * 1.4
        ax, ay = self._anchor
        k = bell(u, 0.0, 0.25, 0.45, 1.0)
        self._stamp(light, self._star, ax, ay, k, 45 * u, color)
        for i, (dx, dy, start) in enumerate(self._extra):
            kk = bell(u, start, start + 0.12, start + 0.2, start + 0.45)
            if kk > 0:
                self._stamp(light, self._small, ax + dx, ay + dy, kk, -30 * u * (i + 1), color)
        return add_light(frame, light)
