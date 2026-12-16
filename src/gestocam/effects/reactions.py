"""Reacciones que se superponen sin cambiar la presencia: confeti y corazones."""

from __future__ import annotations

import cv2
import numpy as np

from gestocam.background import Masks
from gestocam.effects.base import Effect, EffectParams, smoothstep
from gestocam.effects.particles import ParticleSystem
from gestocam.frame import Image
from gestocam.vision.types import Observation

PALETTE = np.array(
    [(60, 60, 240), (60, 200, 250), (80, 200, 80), (240, 160, 40), (200, 80, 220), (250, 250, 250)],
    np.float32,
)


def _heart_shape(n: int = 40) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    return (np.stack([x, y], axis=1) / 17.0).astype(np.float32)


HEART = _heart_shape()


class ReactionParams(EffectParams):
    duration_s: float = 2.5
    count: int = 160
    opacity: float = 0.9


class _Reaction(Effect):
    kind = "reaction"
    Params = ReactionParams
    params: ReactionParams

    def on_start(self) -> None:
        self.system = ParticleSystem()
        self.spawn()

    def spawn(self) -> None:
        raise NotImplementedError

    def update(
        self, dt: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        self.physics(dt)
        return super().update(dt, frame, masks, landmarks)

    def physics(self, dt: float) -> None:
        raise NotImplementedError

    def _composite(self, frame: Image, overlay: Image, drawn: np.ndarray) -> Image:
        fade = 1.0 - smoothstep(0.8, 1.0, self.progress)
        a = drawn.astype(np.float32) * np.float32(self.params.opacity * fade)
        return cv2.blendLinear(overlay, frame, a, np.float32(1.0) - a)


class Confetti(_Reaction):
    """Confeti: papelitos de colores que caen girando."""

    name = "confetti"

    def spawn(self) -> None:
        w, h = self.ctx.size
        rng, n = self.ctx.rng, self.params.count
        scale = h / 720
        pos = np.stack([rng.uniform(0, w, n), -rng.uniform(0.02, 0.5, n) * h], axis=1)
        vel = np.stack([rng.normal(0, 50, n), rng.uniform(150, 300, n)], axis=1) * scale
        self.system.spawn(
            pos.astype(np.float32),
            vel.astype(np.float32),
            life=np.full(n, 10.0, np.float32),
            size=(rng.uniform(6, 13, n) * scale).astype(np.float32),
            color=PALETTE[rng.integers(0, len(PALETTE), n)],
            delay=rng.uniform(0, 0.5, n).astype(np.float32),
            spin=rng.uniform(-8, 8, n).astype(np.float32),
            rng=rng,
        )

    def physics(self, dt: float) -> None:
        scale = self.ctx.size[1] / 720
        self.system.step(dt, gravity=(0, 120 * scale), drag=0.6, sway=220 * scale, sway_freq=1.2)

    def render(
        self, u: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        ps = self.system
        overlay = frame.copy()
        drawn = np.zeros(frame.shape[:2], np.uint8)
        live = np.nonzero(ps.born)[0]
        if live.size == 0:
            return frame
        c, s = np.cos(ps.angle[live]), np.sin(ps.angle[live])
        hw, hh = ps.size[live], ps.size[live] * 0.45 * np.abs(np.cos(ps.angle[live] * 1.7))
        corners = np.stack(
            [
                np.stack([-hw, -hh], 1),
                np.stack([hw, -hh], 1),
                np.stack([hw, hh], 1),
                np.stack([-hw, hh], 1),
            ],
            axis=1,
        )  # (n, 4, 2)
        rot = np.stack([np.stack([c, -s], 1), np.stack([s, c], 1)], axis=1)  # (n, 2, 2)
        pts = np.einsum("nij,nkj->nki", rot, corners) + ps.pos[live][:, None, :]
        for poly, col in zip(np.rint(pts).astype(np.int32), ps.color[live], strict=True):
            cv2.fillConvexPoly(overlay, poly, col.tolist(), cv2.LINE_AA)
            cv2.fillConvexPoly(drawn, poly, 1, cv2.LINE_AA)
        return self._composite(frame, overlay, drawn)


class HeartsParams(ReactionParams):
    duration_s: float = 2.2
    count: int = 16


class Hearts(_Reaction):
    """Corazones: corazones rojos que suben desde el gesto."""

    name = "hearts"
    Params = HeartsParams

    def spawn(self) -> None:
        w, h = self.ctx.size
        rng, n = self.ctx.rng, self.params.count
        scale = h / 720
        ax, ay = self.ctx.anchor or (w / 2, h * 0.6)
        pos = np.stack(
            [ax + rng.normal(0, 40, n) * scale, ay + rng.normal(0, 20, n) * scale], axis=1
        )
        vel = np.stack([rng.normal(0, 40, n), -rng.uniform(120, 220, n)], axis=1) * scale
        reds = np.array([(70, 40, 235), (140, 90, 255), (110, 60, 220)], np.float32)
        self.system.spawn(
            pos.astype(np.float32),
            vel.astype(np.float32),
            life=rng.uniform(1.2, 1.8, n).astype(np.float32),
            size=(rng.uniform(18, 34, n) * scale).astype(np.float32),
            color=reds[rng.integers(0, len(reds), n)],
            delay=rng.uniform(0, 0.5, n).astype(np.float32),
            rng=rng,
        )

    def physics(self, dt: float) -> None:
        scale = self.ctx.size[1] / 720
        self.system.step(dt, gravity=(0, -30 * scale), drag=0.3, sway=120 * scale, sway_freq=0.8)

    def render(
        self, u: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        ps = self.system
        live = np.nonzero(ps.alive)[0]
        if live.size == 0:
            return frame
        overlay = frame.copy()
        drawn = np.zeros(frame.shape[:2], np.float32)
        life = ps.life_fraction[live]
        for i, lf in zip(live, life, strict=True):
            size = ps.size[i] * (0.6 + 0.6 * smoothstep(0, 0.3, float(lf)))
            poly = np.rint(HEART * size + ps.pos[i]).astype(np.int32)
            cv2.fillPoly(overlay, [poly], ps.color[i].tolist(), cv2.LINE_AA)
            cv2.fillPoly(drawn, [poly], float(1.0 - smoothstep(0.6, 1.0, float(lf))), cv2.LINE_AA)
        return self._composite(frame, overlay, drawn)
