"""Tipo de fotograma que circula por el pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

Image = npt.NDArray[np.uint8]


@dataclass(slots=True)
class Frame:
    image: Image  # BGR, uint8, HxWx3
    index: int
    t_capture: float  # time.perf_counter() al leer el fotograma
    timings: dict[str, float] = field(default_factory=dict)  # segundos por etapa
