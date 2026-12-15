"""Polvo de estrellas: la silueta se disgrega de arriba abajo en partículas ámbar que
ascienden y se apagan. Al volver, las partículas bajan y recomponen la silueta.

Las partículas son analíticas (su posición depende solo del tiempo), así que el efecto se
puede reproducir hacia atrás sin guardar estado."""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from gestocam.background import Masks
from gestocam.effects.base import ROI, Effect, EffectParams, add_light, blend
from gestocam.effects.particles import splat
from gestocam.frame import Image
from gestocam.vision.types import Observation

F32 = npt.NDArray[np.float32]


class StardustParams(EffectParams):
    duration_s: float = 1.8
    particles: int = 3500
    life_s: float = 1.0
    color: tuple[int, int, int] = (40, 175, 255)  # BGR ámbar


class Stardust(Effect):
    name = "stardust"
    Params = StardustParams
    params: StardustParams

    def on_start(self) -> None:
        self._ready = False

    def _setup(self, frame: Image, masks: Masks) -> bool:
        if self._ready:
            return True
        if masks.bbox is None:
            return False
        rng = self.ctx.rng
        x0, y0, x1, y1 = masks.bbox
        bw, bh = x1 - x0, y1 - y0
        self._box: ROI = masks.bbox
        # Orden de disolución: de arriba abajo, con ruido para un borde irregular.
        noise = cv2.resize(
            rng.random((8, 8)).astype(np.float32), (bw, bh), interpolation=cv2.INTER_CUBIC
        )
        yy = np.linspace(0, 1, bh, dtype=np.float32)[:, None]
        self._order: F32 = np.clip(0.75 * yy + 0.25 * noise, 0, 1)
        ys, xs = np.nonzero(masks.tight[y0:y1, x0:x1] > 0.5)
        n = min(self.params.particles, xs.size)
        idx = rng.choice(xs.size, n, replace=False) if n else np.zeros(0, int)
        px, py = xs[idx], ys[idx]
        self._origin: F32 = np.stack([px + x0, py + y0], axis=1).astype(np.float32)
        self._birth: F32 = self._order[py, px]
        self._color: F32 = frame[py + y0, px + x0].astype(np.float32)
        scale = bh / 400
        self._vel: F32 = (
            np.stack([rng.normal(0, 25, n), -rng.uniform(50, 140, n)], axis=1).astype(np.float32)
            * scale
        )
        self._rise = rng.uniform(40, 120, n).astype(np.float32) * scale
        self._sway = rng.uniform(4, 14, n).astype(np.float32) * scale
        self._freq = rng.uniform(1.5, 4.0, n).astype(np.float32)
        self._phase = rng.uniform(0, 2 * np.pi, n).astype(np.float32)
        self._ready = True
        return True

    def _front(self, u: float) -> float:
        life_u = self.params.life_s / self.params.duration_s
        return u * (1.0 + life_u + 0.02)

    def render(
        self, u: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        if masks is None or not self._setup(frame, masks) or u <= 0:
            return frame
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = self._box
        f = self._front(u)
        amber = np.asarray(self.params.color, np.float32)

        # Silueta: se conserva lo que aún no ha alcanzado el frente de disolución.
        order = self._order
        # Solo se calcula dentro de la caja de la persona (unión con la caja inicial). Fuera
        # de la caja inicial (si la persona se ha movido) se oculta al final del todo.
        roi = (
            self._box
            if masks.bbox is None
            else (
                min(x0, masks.bbox[0]),
                min(y0, masks.bbox[1]),
                max(x1, masks.bbox[2]),
                max(y1, masks.bbox[3]),
            )
        )
        rx0, ry0, rx1, ry1 = roi
        alpha = np.zeros((h, w), np.float32)
        gone = np.full((ry1 - ry0, rx1 - rx0), 1.0 if f > 1.0 else 0.0, np.float32)
        gone[y0 - ry0 : y1 - ry0, x0 - rx0 : x1 - rx0] = 1.0 - np.clip((order - f) / 0.06, 0, 1)
        alpha[ry0:ry1, rx0:rx1] = masks.person[ry0:ry1, rx0:rx1] * gone
        out = blend(frame, masks.plate, alpha, roi)

        mx = (x1 - x0) // 4
        lx0, ly0, lx1 = max(0, x0 - mx), max(0, y0 - (y1 - y0) // 2), min(w, x1 + mx)
        light = np.zeros((y1 - ly0, lx1 - lx0, 3), np.float32)  # solo la región afectada
        # Brasas finas en el frente de disolución.
        ember = np.exp(-(((order - f) / 0.007) ** 2)) * masks.tight[y0:y1, x0:x1]
        light[y0 - ly0 : y1 - ly0, x0 - lx0 : x1 - lx0] += ember[:, :, None] * amber * 0.3

        # Partículas: nacen cuando el frente pasa por su origen.
        age = (f - self._birth) * self.params.duration_s
        alive = (age > 0) & (age < self.params.life_s)
        if alive.any():
            a = age[alive]
            life = a / self.params.life_s
            pos = self._origin[alive] + self._vel[alive] * a[:, None]
            pos[:, 1] -= 0.5 * self._rise[alive] * a**2
            pos[:, 0] += self._sway[alive] * np.sin(
                self._freq[alive] * 2 * np.pi * a + self._phase[alive]
            )
            mix = np.clip(life * 3.5, 0, 1)[:, None]
            col = self._color[alive] * (1 - mix) + amber * mix
            bright = ((1.0 - life) ** 1.5)[:, None] * 1.3
            splat(light, pos[:, 0] - lx0, pos[:, 1] - ly0, col * bright * 1.3)
        lh_, lw_ = light.shape[:2]
        small = cv2.resize(
            light, (max(1, lw_ // 2), max(1, lh_ // 2)), interpolation=cv2.INTER_AREA
        )
        halo = cv2.resize(
            cv2.GaussianBlur(small, (0, 0), 1.5), (lw_, lh_), interpolation=cv2.INTER_LINEAR
        )
        light = light + halo * 1.2  # halo calculado a media resolución
        return add_light(out, light, offset=(lx0, ly0))
