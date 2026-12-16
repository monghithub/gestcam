"""Traslación instantánea: destello, la silueta se comprime en una línea vertical de luz con
líneas de velocidad radiales y desaparece. Al volver, la línea se expande hasta recomponer
la silueta (el mismo recorrido al revés)."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from gestocam.background import Masks
from gestocam.effects.base import (
    Effect,
    EffectParams,
    bell,
    blend,
    hide_person,
    smoothstep,
)
from gestocam.frame import Image
from gestocam.vision.types import Observation

ENERGY = np.array([255, 235, 170], np.float32)  # BGR: blanco azulado


class InstantTransmissionParams(EffectParams):
    duration_s: float = 0.6
    speed_lines: int = 48
    absent_view: Literal["live", "freeze", "plate"] = "freeze"  # moverte sin que se note


class InstantTransmission(Effect):
    name = "instant_transmission"
    Params = InstantTransmissionParams
    params: InstantTransmissionParams

    def on_start(self) -> None:
        rng = self.ctx.rng
        n = self.params.speed_lines
        self._angles = rng.uniform(0, 2 * np.pi, n).astype(np.float32)
        self._offsets = rng.uniform(0, 0.6, n).astype(np.float32)
        self._lengths = rng.uniform(0.15, 0.45, n).astype(np.float32)

    def render(
        self, u: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        if masks is None or masks.bbox is None or u <= 0:
            return frame
        x0, y0, x1, y1 = masks.bbox
        bw, bh = x1 - x0, y1 - y0
        tight = masks.tight[y0:y1, x0:x1]
        ys, xs = np.nonzero(tight > 0.5)
        cx = x0 + (float(xs.mean()) if xs.size else bw / 2)
        cy = y0 + (float(ys.mean()) if ys.size else bh / 2)

        out = hide_person(frame, masks)
        h, w = frame.shape[:2]

        # 1. Silueta energizada que se comprime en horizontal y se estira en vertical.
        squeeze = smoothstep(0.12, 0.55, u)
        sx, sy = 1.0 - 0.97 * squeeze, 1.0 + 0.12 * squeeze
        keep = 1.0 - smoothstep(0.5, 0.62, u)
        if keep > 0:
            energy = 0.75 * smoothstep(0.0, 0.5, u) + 0.25 * bell(u, 0.0, 0.05, 0.1, 0.25)
            crop = frame[y0:y1, x0:x1].astype(np.float32)
            crop = crop * (1 - energy) + ENERGY * energy
            nw, nh = max(1, round(bw * sx)), max(1, round(bh * sy))
            crop_r = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
            alpha_r = cv2.resize(tight, (nw, nh), interpolation=cv2.INTER_LINEAR)
            px0, py0 = round(cx - nw / 2), round(cy - (cy - y0) * sy)
            canvas = np.zeros_like(frame)
            alpha = np.zeros((h, w), np.float32)
            ax0, ay0 = max(px0, 0), max(py0, 0)
            ax1, ay1 = min(px0 + nw, w), min(py0 + nh, h)
            if ax1 > ax0 and ay1 > ay0:
                sl = (slice(ay0 - py0, ay1 - py0), slice(ax0 - px0, ax1 - px0))
                canvas[ay0:ay1, ax0:ax1] = np.clip(crop_r[sl], 0, 255).astype(np.uint8)
                alpha[ay0:ay1, ax0:ax1] = alpha_r[sl] * keep
                out = blend(out, canvas, alpha, (ax0, ay0, ax1, ay1))

        # 2. Luz: línea vertical, destello y líneas de velocidad (capa a media resolución).
        line = bell(u, 0.3, 0.52, 0.62, 1.0)
        lines = bell(u, 0.12, 0.3, 0.55, 0.85)
        flash = bell(u, 0.0, 0.04, 0.08, 0.22)
        if line + lines + flash <= 0:
            return out
        s = 0.5
        lw, lh = max(2, round(w * s)), max(2, round(h * s))
        light = np.zeros((lh, lw, 3), np.float32)
        ccx, ccy = cx * s, cy * s
        if line > 0:
            stretch = 1.0 + 0.35 * smoothstep(0.55, 1.0, u)
            half_h = bh * sy * stretch * s / 2
            half_w = max(1.5, bw * sx * s * 0.25 * (1.0 - 0.7 * smoothstep(0.6, 1.0, u)))
            cv2.ellipse(
                light,
                (round(ccx), round(ccy)),
                (round(half_w), round(half_h)),
                0,
                0,
                360,
                (ENERGY * line).tolist(),
                -1,
                cv2.LINE_AA,
            )
        if lines > 0:
            radius = max(bw, bh) * s * 0.6
            travel = (self._offsets + u * 1.2) % 1.2
            r0 = radius * (0.3 + travel)
            r1 = r0 + radius * self._lengths
            cos, sin = np.cos(self._angles), np.sin(self._angles)
            col = (ENERGY * lines * 0.9).tolist()
            for a, b, c, d in zip(
                ccx + r0 * cos, ccy + r0 * sin, ccx + r1 * cos, ccy + r1 * sin, strict=True
            ):
                cv2.line(light, (round(a), round(b)), (round(c), round(d)), col, 1, cv2.LINE_AA)
        light = light + cv2.GaussianBlur(light, (0, 0), 4) * 2.0
        if flash > 0:
            light += ENERGY * flash * 0.18
        full = cv2.resize(cv2.convertScaleAbs(light), (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.add(out, full)
