"""Rayo: un destello y varios rayos quebrados que caen desde arriba sobre el punto del gesto
(o el centro), con chispas y parpadeo."""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from gestocam.background import Masks
from gestocam.effects.base import Effect, EffectParams, add_light, smoothstep
from gestocam.frame import Image
from gestocam.vision.types import Observation

F32 = npt.NDArray[np.float32]


def bolt(
    a: tuple[float, float], b: tuple[float, float], rng: np.random.Generator, depth: int = 6
) -> F32:
    """Polilínea quebrada de a a b por desplazamiento del punto medio."""
    pts = np.array([a, b], np.float32)
    spread = float(np.hypot(b[0] - a[0], b[1] - a[1])) * 0.25
    for _ in range(depth):
        mids = (pts[:-1] + pts[1:]) / 2
        d = pts[1:] - pts[:-1]
        normal = np.stack([-d[:, 1], d[:, 0]], axis=1)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
        mids += normal * rng.normal(0, spread, (len(mids), 1)).astype(np.float32)
        out = np.empty((len(pts) + len(mids), 2), np.float32)
        out[0::2], out[1::2] = pts, mids
        pts, spread = out, spread * 0.5
    return pts


class LightningParams(EffectParams):
    duration_s: float = 1.1
    bolts: int = 3
    color: tuple[int, int, int] = (255, 210, 160)  # BGR azul eléctrico
    flash: float = 0.35


class Lightning(Effect):
    """Rayo: rayos quebrados que caen sobre el punto del gesto, con destello."""

    name = "lightning"
    kind = "reaction"
    Params = LightningParams
    params: LightningParams

    def on_start(self) -> None:
        self._seed = int(self.ctx.rng.integers(1 << 30))

    def render(
        self, u: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        w, h = self.ctx.size or (frame.shape[1], frame.shape[0])
        ax, ay = self.ctx.anchor or (w / 2, h * 0.45)
        # Los rayos cambian de forma unas 12 veces por segundo y se apagan al final.
        step = int(self.elapsed * 12)
        rng = np.random.default_rng(self._seed + step)
        fade = 1.0 - smoothstep(0.55, 1.0, u)
        on = rng.random() < 0.85 or u < 0.1
        scale = 2  # se dibuja a media resolución
        light = np.zeros((h // scale, w // scale, 3), np.float32)
        color = np.asarray(self.params.color, np.float32)
        if on and fade > 0:
            for i in range(self.params.bolts):
                top = (ax + rng.normal(0, w * 0.15), -10.0)
                end = (ax + rng.normal(0, w * 0.02) * (i > 0), ay)
                pts = bolt(top, end, rng) / scale
                poly = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(
                    light, [poly], False, (color * 1.2).tolist(), 2 if i == 0 else 1, cv2.LINE_AA
                )
                for j in rng.choice(len(pts), 3):  # ramas
                    p = pts[j] * scale
                    branch = bolt(
                        tuple(p), (p[0] + rng.normal(0, 60), p[1] + rng.uniform(20, 90)), rng, 4
                    )
                    bp = np.rint(branch / scale).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(light, [bp], False, (color * 0.7).tolist(), 1, cv2.LINE_AA)
            light = light + cv2.GaussianBlur(light, (0, 0), 6) * 2.5
            light *= fade
        light = cv2.resize(light, (w, h), interpolation=cv2.INTER_LINEAR)
        flash = self.params.flash * (1 - smoothstep(0.0, 0.18, u)) * 255
        if flash > 1:
            light += np.asarray((flash, flash, flash), np.float32)
        return add_light(frame, light)
