"""Glitch: la imagen se descompone en franjas desplazadas y canales de color separados, y la
silueta se apaga a bloques, como una señal digital que se corta."""

from __future__ import annotations

import cv2
import numpy as np

from gestocam.background import Masks
from gestocam.effects.base import Effect, EffectParams, bell, blend, expand_roi, hide_person
from gestocam.frame import Image
from gestocam.vision.types import Observation


class GlitchParams(EffectParams):
    duration_s: float = 0.9
    block_px: int = 24  # tamaño de los bloques que se apagan
    max_shift: float = 0.08  # desplazamiento máximo de las franjas (fracción del ancho)
    rgb_split_px: int = 10


class Glitch(Effect):
    name = "glitch"
    Params = GlitchParams
    params: GlitchParams

    def on_start(self) -> None:
        w, h = self.ctx.size
        b = max(4, self.params.block_px)
        # Umbral aleatorio por bloque: cada bloque se apaga cuando u lo supera.
        self._blocks = self.ctx.rng.random((h // b + 1, w // b + 1)).astype(np.float32)

    def render(
        self, u: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        if masks is None or masks.bbox is None or u <= 0:
            return frame
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = expand_roi(masks.bbox, 20, (w, h))
        rng = self.ctx.rng
        strength = bell(u, 0.0, 0.25, 0.75, 1.0)
        b = max(4, self.params.block_px)

        person = frame[y0:y1, x0:x1].copy()
        # Franjas horizontales desplazadas.
        if strength > 0:
            y = 0
            while y < person.shape[0]:
                hh = int(rng.integers(4, 28))
                if rng.random() < 0.45 * strength + 0.05:
                    shift = int(rng.normal(0, self.params.max_shift * w * strength))
                    person[y : y + hh] = np.roll(person[y : y + hh], shift, axis=1)
                y += hh
            # Separación de canales.
            s = int(self.params.rgb_split_px * strength) + 1
            person[:, :, 0] = np.roll(person[:, :, 0], -s, axis=1)
            person[:, :, 2] = np.roll(person[:, :, 2], s, axis=1)
        glitched = frame.copy()
        glitched[y0:y1, x0:x1] = person

        # Visibilidad por bloques (con parpadeo en el borde del umbral).
        blocks = self._blocks + rng.normal(0, 0.04, self._blocks.shape).astype(np.float32)
        vis_blocks = (blocks > u).astype(np.float32)
        vis = cv2.resize(
            vis_blocks,
            (vis_blocks.shape[1] * b, vis_blocks.shape[0] * b),
            interpolation=cv2.INTER_NEAREST,
        )[:h, :w]
        alpha = np.zeros((h, w), np.float32)
        alpha[y0:y1, x0:x1] = masks.person[y0:y1, x0:x1] * vis[y0:y1, x0:x1]
        base = hide_person(frame, masks)
        out = blend(base, glitched, alpha, (x0, y0, x1, y1))
        if strength > 0.3 and rng.random() < 0.3:  # línea de ruido suelta
            yy = int(rng.integers(y0, max(y0 + 1, y1 - 3)))
            out[yy : yy + 2, x0:x1] = rng.integers(
                0, 255, (min(2, h - yy), x1 - x0, 3), dtype=np.uint8
            )
        return out
