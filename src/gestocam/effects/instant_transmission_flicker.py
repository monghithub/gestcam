"""Traslación instantánea con parpadeo: antes de irte, parpadeas durante medio segundo; tu
imagen aparece y desaparece a saltos, con ecos azulados algo desplazados. Después, la
traslación instantánea de siempre. Al volver, el mismo recorrido al revés: la línea de luz
te recompone y terminas de llegar parpadeando."""

from __future__ import annotations

import numpy as np

from gestocam.background import Masks
from gestocam.effects.base import blend, hide_person
from gestocam.effects.instant_transmission import (
    ENERGY,
    InstantTransmission,
    InstantTransmissionParams,
)
from gestocam.frame import Image
from gestocam.vision.types import Observation

VISIBLE, GONE, ECHO = 0, 1, 2


class InstantTransmissionFlickerParams(InstantTransmissionParams):
    duration_s: float = 1.1  # parpadeo + traslación
    flicker_s: float = 0.5  # cuánto dura el parpadeo
    flicker_hz: float = 16.0  # cambios por segundo
    echo_shift: float = 0.06  # desplazamiento de los ecos (fracción del ancho de la persona)


class InstantTransmissionFlicker(InstantTransmission):
    name = "instant_transmission_flicker"
    Params = InstantTransmissionFlickerParams
    params: InstantTransmissionFlickerParams

    def on_start(self) -> None:
        super().on_start()
        p = self.params
        n = max(1, round(p.flicker_s * p.flicker_hz))
        rng = self.ctx.rng
        # Cada tramo: visible, ausente o eco. Cada vez hay menos de ti: al principio casi
        # siempre se te ve; al final, sobre todo ausencias y ecos. Alternando siempre, para
        # que se note el salto.
        gone_p = np.linspace(0.15, 0.75, n)
        draws = rng.random(n)
        states = np.where(draws < gone_p, GONE, VISIBLE)
        states[(states == VISIBLE) & (rng.random(n) < 0.35)] = ECHO
        for i in range(1, n):
            if states[i] == states[i - 1]:
                states[i] = GONE if states[i] != GONE else VISIBLE
        states[0] = VISIBLE
        self._states = states
        self._shifts = rng.choice([-1.0, 1.0], n) * rng.uniform(0.5, 1.0, n)

    def _split(self) -> float:
        p = self.params
        return float(np.clip(p.flicker_s / max(p.duration_s, 1e-6), 0.0, 0.9))

    def render(
        self, u: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        f = self._split()
        if u >= f:
            return super().render((u - f) / (1.0 - f), frame, masks, landmarks)
        if masks is None or masks.bbox is None or u <= 0:
            return frame
        n = len(self._states)
        i = min(n - 1, int(u / f * n))
        state = self._states[i]
        if state == VISIBLE:
            return frame
        out = hide_person(frame, masks)
        if state == GONE:
            return out
        # Eco: tú, translúcido, teñido de energía y desplazado en horizontal.
        x0, y0, x1, y1 = masks.bbox
        h, w = frame.shape[:2]
        dx = round(self._shifts[i] * self.params.echo_shift * (x1 - x0))
        sx0, sx1 = max(0, x0 + dx), min(w, x1 + dx)
        if sx1 <= sx0:
            return out
        src = slice(sx0 - dx, sx1 - dx)
        tinted = frame[y0:y1, src].astype(np.float32) * 0.55 + ENERGY * 0.45
        canvas = out.copy()
        canvas[y0:y1, sx0:sx1] = np.clip(tinted, 0, 255).astype(np.uint8)
        alpha = np.zeros((h, w), np.float32)
        alpha[y0:y1, sx0:sx1] = masks.tight[y0:y1, src] * 0.6
        return blend(out, canvas, alpha, (sx0, y0, sx1, y1))
