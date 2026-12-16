"""Escáner: tu imagen se congela y una línea de luz la recorre de arriba abajo, línea a
línea; por donde pasa, desapareces. Al volver, la línea sube desde abajo y te reconstruye."""

from __future__ import annotations

import cv2
import numpy as np

from gestocam.background import Masks
from gestocam.effects.base import (
    ROI,
    Direction,
    Effect,
    EffectParams,
    add_light,
    expand_roi,
    hide_person,
    smoothstep,
)
from gestocam.frame import Image
from gestocam.vision.types import Observation


class ScannerParams(EffectParams):
    duration_s: float = 1.6
    color: tuple[int, int, int] = (255, 225, 80)  # BGR cian
    line_px: int = 3
    tint: float = 0.3  # tinte del color del escáner sobre la imagen congelada
    band_px: int = 26  # franja que se deshace justo por encima de la línea


class Scanner(Effect):
    name = "scanner"
    Params = ScannerParams
    params: ScannerParams

    def on_start(self) -> None:
        self._frozen: tuple[Image, np.ndarray, ROI] | None = None
        self._tint_cache: Image | None = None

    def _snapshot(self, frame: Image, masks: Masks) -> tuple[Image, np.ndarray, ROI] | None:
        """Al desaparecer, la persona se congela en la primera imagen; al volver se usa la
        imagen en vivo (la persona ya se ha movido)."""
        if masks.bbox is None:
            return self._frozen
        if self.ctx.direction is Direction.IN:
            return frame, masks.tight, masks.bbox
        if self._frozen is None:
            self._frozen = (frame.copy(), masks.tight.copy(), masks.bbox)
            self._tint_cache = None
        return self._frozen

    def _tinted(self, img: Image, roi: ROI, u: float) -> Image:
        """Recorte de la persona con el tinte del escáner y líneas de barrido. Al
        desaparecer (imagen congelada) se calcula una sola vez."""
        tint = self.params.tint * smoothstep(0.0, 0.08, u)  # entra enseguida, no en u = 0
        x0, y0, x1, y1 = roi
        crop = img[y0:y1, x0:x1]
        full = tint >= self.params.tint
        if full and self.ctx.direction is Direction.OUT and self._tint_cache is not None:
            return self._tint_cache
        if tint <= 0:
            return crop
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        color = np.asarray(self.params.color, np.float32) / 255
        colored = cv2.merge([cv2.convertScaleAbs(gray, alpha=float(c)) for c in color])
        out = cv2.addWeighted(crop, 1 - tint, colored, tint, 0)
        out[::3] = cv2.convertScaleAbs(
            out[::3], alpha=1 - 0.18 * tint / max(self.params.tint, 1e-6)
        )
        if full and self.ctx.direction is Direction.OUT:
            self._tint_cache = out
        return out

    def render(
        self, u: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        if masks is None:
            return frame
        snap = self._snapshot(frame, masks)
        if snap is None:
            return frame
        img, tight, box = snap
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = expand_roi(box, 6, (w, h))
        line_y = y0 + u * (y1 - y0)  # u = 0: línea arriba, todo visible; u = 1: abajo
        out = hide_person(frame, masks)  # la persona en vivo nunca se ve durante el escaneo

        # Persona (congelada) solo por debajo de la línea, con la franja superior deshecha
        # en líneas sueltas, como si se borrara renglón a renglón. Solo se compone desde la
        # franja hacia abajo: lo de arriba ya es fondo.
        band = self.params.band_px
        sy0 = max(y0, int(line_y) - band)
        if sy0 < y1:
            rows = np.arange(sy0, y1, dtype=np.float32)
            keep = np.clip((rows - line_y) / 2.0 + 1.0, 0, 1)
            in_band = rows < line_y
            flicker = (self.ctx.rng.random(int(in_band.sum())) < 0.5).astype(np.float32)
            keep[in_band] = flicker * np.clip(1 - (line_y - rows[in_band]) / band, 0, 1)
            a = np.ascontiguousarray(tight[sy0:y1, x0:x1] * keep[:, None], dtype=np.float32)
            person = self._tinted(img, (x0, y0, x1, y1), u)[sy0 - y0 :]
            out[sy0:y1, x0:x1] = cv2.blendLinear(
                np.ascontiguousarray(person),
                np.ascontiguousarray(out[sy0:y1, x0:x1]),
                a,
                np.float32(1.0) - a,
            )

        # Línea de luz con halo, algo más ancha que la persona.
        if 0.0 < u < 1.0:
            mx = (x1 - x0) // 6
            lx0, lx1 = max(0, x0 - mx), min(w, x1 + mx)
            ly = round(line_y)
            pad = 24
            ly0, ly1 = max(0, ly - pad), min(h, ly + pad + 1)
            light = np.zeros((ly1 - ly0, lx1 - lx0, 3), np.float32)
            core = max(1, self.params.line_px)
            yy = np.arange(ly0, ly1, dtype=np.float32)[:, None] - line_y
            xx = np.linspace(-1, 1, lx1 - lx0, dtype=np.float32)[None, :]
            fade_x = np.clip(1.4 - np.abs(xx) * 1.2, 0, 1)
            glow = np.exp(-((yy / core) ** 2)) * 1.6 + np.exp(-((yy / (core * 5)) ** 2)) * 0.5
            light += (glow * fade_x)[:, :, None] * np.asarray(self.params.color, np.float32)
            out = add_light(out, light, offset=(lx0, ly0))
        return out
