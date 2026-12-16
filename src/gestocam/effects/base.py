"""Interfaz común de los efectos y utilidades de composición.

Un efecto de desaparición se escribe como función de `u` (cantidad de desaparición):
u = 0 persona visible, u = 1 persona sustituida por el fondo. La reaparición recorre el
mismo camino al revés (u de 1 a 0), así que cada efecto se programa una sola vez.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar, Literal

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from gestocam.background import Mask, Masks
from gestocam.frame import Image
from gestocam.vision.types import Observation

ROI = tuple[int, int, int, int]  # x0, y0, x1, y1


class Direction(Enum):
    OUT = "out"  # desaparecer
    IN = "in"  # reaparecer


class EffectParams(BaseModel):
    """Parámetros configurables de un efecto (`effects.params.<nombre>` en el YAML)."""

    model_config = ConfigDict(extra="forbid")
    duration_s: float = Field(0.6, gt=0)
    absent_view: Literal["live", "freeze", "plate"] = Field(
        "live",
        description="Solo efectos de desaparición. Qué se emite mientras estás ausente: "
        "live = la imagen en vivo con tu silueta tapada por el fondo; freeze = la imagen "
        "congelada al terminar de desaparecer (no se ve nada de lo que hagas); plate = el "
        "fondo capturado tal cual.",
    )


@dataclass(slots=True)
class EffectContext:
    direction: Direction
    size: tuple[int, int]  # (ancho, alto) de salida
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    anchor: tuple[float, float] | None = None  # punto del gesto, en píxeles de salida


class Effect(ABC):
    name: ClassVar[str]
    kind: ClassVar[Literal["vanish", "reaction"]] = "vanish"
    Params: ClassVar[type[EffectParams]] = EffectParams

    def __init__(self, params: EffectParams | None = None) -> None:
        self.params = params if params is not None else self.Params()
        self.ctx = EffectContext(Direction.OUT, (0, 0))
        self.elapsed = 0.0

    # --- interfaz pública ------------------------------------------------------------------
    def start(self, ctx: EffectContext) -> None:
        self.ctx = ctx
        self.elapsed = 0.0
        self.on_start()

    def update(
        self, dt: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        self.elapsed += dt
        return self.render(self.vanish_amount, frame, masks, landmarks)

    def is_finished(self) -> bool:
        return self.elapsed >= self.params.duration_s

    def render_absent(
        self, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        """Imagen mientras la persona está ausente (por defecto, solo el fondo)."""
        return frame if masks is None else hide_person(frame, masks)

    # --- a implementar ---------------------------------------------------------------------
    def on_start(self) -> None:  # noqa: B027 - opcional en las subclases
        """Preparación al empezar (precalcular partículas, sprites...)."""

    @abstractmethod
    def render(
        self, u: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        """Dibuja el estado del efecto para una cantidad de desaparición u ∈ [0, 1]."""

    # --- auxiliares ------------------------------------------------------------------------
    @property
    def progress(self) -> float:
        return float(np.clip(self.elapsed / self.params.duration_s, 0.0, 1.0))

    @property
    def vanish_amount(self) -> float:
        return self.progress if self.ctx.direction is Direction.OUT else 1.0 - self.progress


# --- funciones de apoyo --------------------------------------------------------------------


def smoothstep(e0: float, e1: float, x: float) -> float:
    if e1 == e0:
        return float(x >= e1)
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def bell(x: float, start: float, peak_start: float, peak_end: float, end: float) -> float:
    """Sube de 0 a 1 entre start y peak_start, se mantiene y baja a 0 en end."""
    return smoothstep(start, peak_start, x) * (1.0 - smoothstep(peak_end, end, x))


def full_roi(img: Image) -> ROI:
    return 0, 0, img.shape[1], img.shape[0]


def blend(
    base: Image, top: Image, alpha: Mask, roi: ROI | None = None, strength: float = 1.0
) -> Image:
    """base · (1 - alpha) + top · alpha, calculado solo dentro de `roi` (con
    cv2.blendLinear, varias veces más rápido que NumPy). Devuelve una copia."""
    out = base.copy()
    x0, y0, x1, y1 = roi or full_roi(base)
    if x1 <= x0 or y1 <= y0 or strength <= 0:
        return out
    a = np.ascontiguousarray(alpha[y0:y1, x0:x1], dtype=np.float32)
    if strength != 1.0:
        a = a * np.float32(strength)
    out[y0:y1, x0:x1] = cv2.blendLinear(
        np.ascontiguousarray(top[y0:y1, x0:x1]),
        np.ascontiguousarray(base[y0:y1, x0:x1]),
        a,
        np.float32(1.0) - a,
    )
    return out


def hide_person(frame: Image, masks: Masks, amount: float = 1.0) -> Image:
    return blend(frame, masks.plate, masks.person, masks.bbox, amount)


def add_light(
    img: Image,
    light: npt.NDArray[np.float32],
    roi: ROI | None = None,
    offset: tuple[int, int] | None = None,
) -> Image:
    """Suma aditiva y saturada de una capa de luz en float. Con `offset`, la capa cubre solo
    la región que empieza en (x, y) = offset; sin él, cubre toda la imagen (y se suma solo
    dentro de `roi`)."""
    out = img.copy()
    if offset is not None:
        ox, oy = offset
        lh, lw = light.shape[:2]
        x0, y0, x1, y1 = ox, oy, ox + lw, oy + lh
        layer = light
    else:
        x0, y0, x1, y1 = roi or full_roi(img)
        layer = light[y0:y1, x0:x1]
    out[y0:y1, x0:x1] = cv2.add(out[y0:y1, x0:x1], cv2.convertScaleAbs(layer))
    return out


def expand_roi(roi: ROI, margin: int, size: tuple[int, int]) -> ROI:
    w, h = size
    x0, y0, x1, y1 = roi
    return max(0, x0 - margin), max(0, y0 - margin), min(w, x1 + margin), min(h, y1 + margin)


def glow(layer: npt.NDArray[np.float32], sigma: float) -> npt.NDArray[np.float32]:
    """Halo: la capa más una versión desenfocada de sí misma."""
    return layer + cv2.GaussianBlur(layer, (0, 0), sigma) * 1.5
