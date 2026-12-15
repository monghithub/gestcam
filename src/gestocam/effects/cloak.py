"""Capa de invisibilidad: una onda recorre la silueta de abajo arriba y la vuelve
transparente, con refracción del fondo y un ligero reflejo de cristal que se mantiene
mientras la persona está «invisible»."""

from __future__ import annotations

import cv2
import numpy as np

from gestocam.background import Masks
from gestocam.effects.base import Effect, EffectParams, add_light, blend, expand_roi
from gestocam.frame import Image
from gestocam.vision.types import Observation

GLASS = np.array([255, 235, 200], np.float32)


class CloakParams(EffectParams):
    duration_s: float = 0.9
    refraction_px: float = 8.0
    shimmer: float = 0.22


class Cloak(Effect):
    name = "cloak"
    Params = CloakParams
    params: CloakParams

    def on_start(self) -> None:
        self._ticks = 0

    def _glass(self, frame: Image, masks: Masks, sheen_pos: float) -> tuple[Image, np.ndarray]:
        """Fondo refractado por la silueta + reflejo (bordes y una banda diagonal). Los campos
        se calculan a media resolución y se amplían: son suaves y así cuesta la cuarta parte."""
        h, w = frame.shape[:2]
        assert masks.bbox is not None
        x0, y0, x1, y1 = expand_roi(masks.bbox, 12, (w, h))
        rw, rh = x1 - x0, y1 - y0
        sw, sh = max(4, rw // 2), max(4, rh // 2)
        t = cv2.resize(masks.tight[y0:y1, x0:x1], (sw, sh), interpolation=cv2.INTER_AREA)
        t = cv2.GaussianBlur(t, (0, 0), 3)
        gx = cv2.Sobel(t, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(t, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx**2 + gy**2)
        norm = float(mag.max()) or 1.0
        k = self.params.refraction_px * 8 / norm
        xs = np.linspace(0, 1, sw, dtype=np.float32)[None, :]
        ys = np.linspace(0, 1, sh, dtype=np.float32)[:, None]
        band = np.exp(-(((xs + ys - sheen_pos * 2.4 + 0.2) / 0.12) ** 2))
        sheen = ((mag / norm) ** 0.7 * 0.8 + band * 0.25 * t) * self.params.shimmer
        up = cv2.INTER_LINEAR
        dx = cv2.resize(gx * k, (rw, rh), interpolation=up)
        dy = cv2.resize(gy * k, (rw, rh), interpolation=up)
        grid = self._grid(rw, rh)
        refracted = cv2.remap(
            masks.plate, grid[0] + x0 + dx, grid[1] + y0 + dy, up, borderMode=cv2.BORDER_REPLICATE
        )
        light = cv2.resize(sheen, (rw, rh), interpolation=up)[:, :, None] * GLASS
        glass = masks.plate.copy()
        glass[y0:y1, x0:x1] = cv2.add(refracted, cv2.convertScaleAbs(light))
        return glass, mag

    def _grid(self, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        cached = getattr(self, "_grid_cache", None)
        if cached is None or cached[0].shape != (h, w):
            gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            self._grid_cache = (gx, gy)
        return self._grid_cache

    def render(
        self, u: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        if masks is None or masks.bbox is None or u <= 0:
            return frame
        glass, _ = self._glass(frame, masks, u)
        x0, y0, x1, y1 = masks.bbox
        band = max(8.0, (y1 - y0) * 0.08)
        front = (y1 + band) - u * ((y1 - y0) + 2 * band)
        ys = np.arange(y0, y1, dtype=np.float32)[:, None]
        wave = np.clip((ys - (front - band)) / (2 * band), 0, 1)
        wave = wave * wave * (3 - 2 * wave)
        alpha = np.zeros(frame.shape[:2], np.float32)
        alpha[y0:y1, x0:x1] = masks.person[y0:y1, x0:x1] * wave
        out = blend(frame, glass, alpha, masks.bbox)
        # Línea brillante en el frente de la onda.
        glow_line = np.exp(-(((ys - front) / 5.0) ** 2)) * masks.tight[y0:y1, x0:x1]
        line = glow_line[:, :, None] * GLASS * 0.7 * (1 - u * 0.5)
        return add_light(out, line.astype(np.float32), offset=(x0, y0))

    def render_absent(
        self, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        if masks is None or masks.bbox is None:
            return frame
        self._ticks += 1
        glass, _ = self._glass(frame, masks, (self._ticks / 90.0) % 1.0)
        return blend(frame, glass, masks.person, masks.bbox)
