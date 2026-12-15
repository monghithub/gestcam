"""Sustitución (Kawarimi no jutsu): una nube de humo procedural cubre la silueta y, al
disiparse, en su lugar queda un tronco dibujado por código (o solo el fondo)."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt

from gestocam.background import Masks
from gestocam.effects.base import ROI, Effect, EffectParams, bell, blend, expand_roi, hide_person
from gestocam.frame import Image
from gestocam.vision.types import Observation

SMOKE = np.array([228, 230, 232], np.float32)
SMOKE_DARK = np.array([150, 152, 158], np.float32)


class KawarimiParams(EffectParams):
    duration_s: float = 1.2
    substitute: Literal["log", "none"] = "log"
    puffs: int = 110


def draw_log(
    width: int, height: int, rng: np.random.Generator
) -> tuple[Image, npt.NDArray[np.float32]]:
    """Tronco vertical estilizado: (imagen BGR, alfa). Se dibuja al doble y se reduce para
    suavizar los bordes."""
    s = 2
    W, H = max(8, width * s), max(8, height * s)
    img = np.zeros((H, W, 3), np.uint8)
    alpha = np.zeros((H, W), np.uint8)
    cap = max(4, int(W * 0.16))
    body_x0, body_x1 = int(W * 0.12), int(W * 0.88)
    top, bottom = cap, H - cap
    # Cuerpo: degradado horizontal para que parezca cilíndrico.
    xs = np.linspace(-1, 1, body_x1 - body_x0, dtype=np.float32)
    shade = 0.45 + 0.55 * np.sqrt(np.clip(1 - xs**2, 0, 1))
    bark = np.array([38, 72, 118], np.float32)
    body = (bark[None, None, :] * shade[None, :, None]).repeat(bottom - top, axis=0)
    img[top:bottom, body_x0:body_x1] = np.clip(body, 0, 255).astype(np.uint8)
    alpha[top:bottom, body_x0:body_x1] = 255
    # Vetas de corteza.
    for _ in range(max(6, (body_x1 - body_x0) // 14)):
        x = int(rng.integers(body_x0 + 4, body_x1 - 4))
        y_a = int(rng.integers(top, bottom - 10))
        y_b = int(min(bottom, y_a + rng.integers(H // 6, H // 2)))
        cv2.line(
            img,
            (x, y_a),
            (x + int(rng.integers(-6, 7)), y_b),
            (22, 45, 78),
            int(rng.integers(2, 5)),
            cv2.LINE_AA,
        )
    # Base: elipse inferior del cilindro.
    cv2.ellipse(
        img,
        ((body_x0 + body_x1) // 2, bottom),
        ((body_x1 - body_x0) // 2, cap),
        0,
        0,
        180,
        (30, 58, 98),
        -1,
        cv2.LINE_AA,
    )
    cv2.ellipse(
        alpha,
        ((body_x0 + body_x1) // 2, bottom),
        ((body_x1 - body_x0) // 2, cap),
        0,
        0,
        180,
        255,
        -1,
        cv2.LINE_AA,
    )
    # Muñón de rama.
    by = int(H * 0.42)
    bx = body_x1 - 4
    pts = np.array(
        [
            [bx, by],
            [bx + int(W * 0.12), by - int(H * 0.05)],
            [bx + int(W * 0.12), by + int(H * 0.02)],
            [bx, by + int(H * 0.06)],
        ],
        np.int32,
    )
    cv2.fillConvexPoly(img, pts, (34, 66, 108), cv2.LINE_AA)
    cv2.fillConvexPoly(alpha, pts, 255, cv2.LINE_AA)
    cv2.ellipse(
        img,
        (bx + int(W * 0.12), by - int(H * 0.015)),
        (max(2, int(W * 0.03)), max(3, int(H * 0.035))),
        0,
        0,
        360,
        (110, 160, 205),
        -1,
        cv2.LINE_AA,
    )
    # Corte superior con anillos.
    center = ((body_x0 + body_x1) // 2, top)
    axes = ((body_x1 - body_x0) // 2, cap)
    cv2.ellipse(img, center, axes, 0, 0, 360, (120, 172, 214), -1, cv2.LINE_AA)
    cv2.ellipse(alpha, center, axes, 0, 0, 360, 255, -1, cv2.LINE_AA)
    for k in (0.8, 0.6, 0.4, 0.2):
        cv2.ellipse(
            img,
            center,
            (max(1, int(axes[0] * k)), max(1, int(axes[1] * k))),
            0,
            0,
            360,
            (80, 128, 176),
            2,
            cv2.LINE_AA,
        )
    cv2.ellipse(img, center, axes, 0, 0, 360, (28, 55, 92), 3, cv2.LINE_AA)
    img = cv2.resize(img, (max(1, width), max(1, height)), interpolation=cv2.INTER_AREA)
    a = cv2.resize(alpha, (max(1, width), max(1, height)), interpolation=cv2.INTER_AREA)
    return img, a.astype(np.float32) / 255.0


class Kawarimi(Effect):
    name = "kawarimi"
    Params = KawarimiParams
    params: KawarimiParams

    def on_start(self) -> None:
        self._box: ROI | None = None
        self._log: tuple[Image, npt.NDArray[np.float32], ROI] | None = None
        rng = self.ctx.rng
        n = self.params.puffs
        self._p0 = rng.normal(0.5, 0.2, (n, 2)).clip(0.05, 0.95).astype(np.float32)
        out = self._p0 - 0.5
        out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-6
        self._vel = (out * rng.uniform(0.15, 0.45, (n, 1)) + [0, -0.15]).astype(np.float32)
        self._r = rng.uniform(0.06, 0.15, n).astype(np.float32)
        self._w = rng.uniform(0.6, 1.0, n).astype(np.float32)
        noise = cv2.GaussianBlur(rng.random((24, 24)).astype(np.float32), (0, 0), 1.0)
        noise -= noise.min()
        self._noise = noise / (noise.max() or 1.0)

    def _setup(self, masks: Masks) -> ROI | None:
        if self._box is None and masks.bbox is not None:
            self._box = masks.bbox
            x0, y0, x1, y1 = masks.bbox
            bw, bh = x1 - x0, y1 - y0
            lw, lh = max(8, int(min(bw * 0.5, bh * 0.45))), max(8, int(bh * 0.8))
            img, alpha = draw_log(lw, lh, self.ctx.rng)
            lx0 = (x0 + x1) // 2 - lw // 2
            ly0 = y1 - lh
            self._log = (img, alpha, (lx0, ly0, lx0 + lw, ly0 + lh))
        return self._box

    def _with_substitute(self, frame: Image, masks: Masks) -> Image:
        out = hide_person(frame, masks)
        if self.params.substitute != "log" or self._log is None:
            return out
        img, alpha, (lx0, ly0, lx1, ly1) = self._log
        h, w = out.shape[:2]
        cx0, cy0, cx1, cy1 = max(lx0, 0), max(ly0, 0), min(lx1, w), min(ly1, h)
        if cx1 <= cx0 or cy1 <= cy0:
            return out
        canvas = np.zeros_like(out)
        a = np.zeros(out.shape[:2], np.float32)
        sl = (slice(cy0 - ly0, cy1 - ly0), slice(cx0 - lx0, cx1 - lx0))
        canvas[cy0:cy1, cx0:cx1] = img[sl]
        a[cy0:cy1, cx0:cx1] = alpha[sl]
        return blend(out, canvas, a, (cx0, cy0, cx1, cy1))

    def render(
        self, u: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        if masks is None:
            return frame
        box = self._setup(masks)
        if box is None:
            return frame
        base = frame if u < 0.42 else self._with_substitute(frame, masks)
        density = bell(u, 0.0, 0.3, 0.5, 1.0)
        if density <= 0:
            return base
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        size = max(bw, bh)
        h, w = frame.shape[:2]
        roi = expand_roi(box, int(size * 0.5), (w, h))
        rx0, ry0, rx1, ry1 = roi
        s = 0.25  # el humo se calcula a 1/4 de resolución
        sw, sh = max(4, round((rx1 - rx0) * s)), max(4, round((ry1 - ry0) * s))
        layer = np.zeros((sh, sw), np.float32)
        centers = self._p0 * [bw, bh] + [x0, y0] + self._vel * size * u
        radii = self._r * size * (0.6 + 0.9 * u)
        for (px, py), r, wgt in zip(centers, radii, self._w, strict=True):
            cv2.circle(
                layer,
                (round((px - rx0) * s), round((py - ry0) * s)),
                max(1, round(r * s)),
                float(wgt),
                -1,
                cv2.LINE_AA,
            )
        layer = cv2.GaussianBlur(layer, (0, 0), max(1.0, size * s * 0.025))
        noise = cv2.resize(self._noise, (sw, sh), interpolation=cv2.INTER_CUBIC)
        # 1 - exp(-x): las bocanadas se suman sin saturar a un bloque uniforme.
        alpha_small = (1.0 - np.exp(-layer * (0.5 + 1.2 * noise) * 3.2)) * density
        # Desvanecer hacia los bordes de la región para que no se vea un corte recto.
        ramp_x = np.minimum(np.linspace(0, 1, sw), np.linspace(1, 0, sw)) * 6
        ramp_y = np.minimum(np.linspace(0, 1, sh), np.linspace(1, 0, sh)) * 6
        alpha_small *= np.clip(ramp_y[:, None], 0, 1) * np.clip(ramp_x[None, :], 0, 1)
        rw, rh = rx1 - rx0, ry1 - ry0
        color_small = np.clip(SMOKE_DARK + (SMOKE - SMOKE_DARK) * noise[:, :, None], 0, 255)
        out = base.copy()
        out[ry0:ry1, rx0:rx1] = cv2.blendLinear(
            cv2.resize(color_small.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_LINEAR),
            np.ascontiguousarray(base[ry0:ry1, rx0:rx1]),
            (
                a := cv2.resize(
                    alpha_small.astype(np.float32), (rw, rh), interpolation=cv2.INTER_LINEAR
                )
            ),
            np.float32(1.0) - a,
        )
        return out

    def render_absent(
        self, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        if masks is None:
            return frame
        self._setup(masks)
        return self._with_substitute(frame, masks)
