"""Fuegos artificiales: cohetes que suben y estallan en palmeras de chispas de colores que
caen y se apagan. Las partículas son analíticas (dependen solo del tiempo)."""

from __future__ import annotations

import cv2
import numpy as np

from gestocam.background import Masks
from gestocam.effects.base import Effect, EffectParams, add_light
from gestocam.effects.particles import splat
from gestocam.frame import Image
from gestocam.vision.types import Observation

COLORS = np.array(
    [
        (80, 80, 255),
        (80, 220, 255),
        (120, 255, 120),
        (255, 180, 80),
        (255, 120, 230),
        (255, 255, 255),
    ],
    np.float32,
)


class FireworksParams(EffectParams):
    duration_s: float = 2.8
    rockets: int = 5
    sparks: int = 160


class Fireworks(Effect):
    """Fuegos artificiales: cohetes que estallan en chispas de colores."""

    name = "fireworks"
    kind = "reaction"
    Params = FireworksParams
    params: FireworksParams

    def on_start(self) -> None:
        w, h = self.ctx.size
        rng, n, k = self.ctx.rng, self.params.rockets, self.params.sparks
        s = h / 720
        self._launch = np.sort(rng.uniform(0, 0.9, n)).astype(np.float32)  # s
        self._rise = rng.uniform(0.45, 0.7, n).astype(np.float32)  # s de subida
        self._x = rng.uniform(0.12, 0.88, n).astype(np.float32) * w
        self._top = rng.uniform(0.12, 0.4, n).astype(np.float32) * h
        self._h = float(h)
        ang = rng.uniform(0, 2 * np.pi, (n, k))
        speed = rng.uniform(0.4, 1.0, (n, k)) ** 0.5 * 260 * s
        self._v = np.stack([np.cos(ang) * speed, np.sin(ang) * speed], axis=2).astype(np.float32)
        self._col = COLORS[rng.integers(0, len(COLORS), n)]
        self._g = 160 * s

    def render(
        self, u: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        h, w = frame.shape[:2]
        t = self.elapsed
        scale = 2
        light = np.zeros((h // scale, w // scale, 3), np.float32)
        for i in range(len(self._launch)):
            tr = t - self._launch[i]
            if tr < 0:
                continue
            if tr < self._rise[i]:  # cohete subiendo con estela
                k = tr / self._rise[i]
                y = self._h + (self._top[i] - self._h) * (1 - (1 - k) ** 2)
                trail = np.linspace(0, 1, 8)
                ys = y + trail * 40
                splat(
                    light,
                    np.full(8, self._x[i] / scale),
                    ys / scale,
                    (np.array([200, 230, 255], np.float32) * (1 - trail[:, None]) * 1.5),
                )
                continue
            te = tr - self._rise[i]
            life = 1.4
            if te > life:
                continue
            drag = (1 - np.exp(-2.2 * te)) / 2.2
            pos = np.stack([self._x[i], self._top[i]])[None, :] + self._v[i] * drag
            pos[:, 1] += 0.5 * self._g * te**2
            bright = (1 - te / life) ** 1.6 * (1.6 if te < 0.08 else 1.0)
            twinkle = 0.6 + 0.4 * self.ctx.rng.random(len(pos))[:, None]
            splat(
                light, pos[:, 0] / scale, pos[:, 1] / scale, self._col[i] * bright * twinkle * 1.6
            )
        light = light + cv2.GaussianBlur(light, (0, 0), 2.5) * 2.0
        light = cv2.resize(light, (w, h), interpolation=cv2.INTER_LINEAR)
        return add_light(frame, light)
