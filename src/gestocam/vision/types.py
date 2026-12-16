"""Resultados de visión en coordenadas normalizadas de imagen (x, y en [0, 1]).

`aspect` (ancho/alto) permite pasar a unidades isótropas: x * aspect, y."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float32]


def _bbox(values: list[float]) -> tuple[float, float, float, float]:
    x, y, w, h = (float(v) for v in values)
    return x, y, w, h


@dataclass(slots=True)
class Hand:
    landmarks: FloatArray  # (21, 3): x, y normalizados; z relativo a la muñeca (escala de x)
    handedness: str = "Unknown"
    score: float = 1.0


@dataclass(slots=True)
class Face:
    bbox: tuple[float, float, float, float]  # x, y, ancho, alto normalizados
    keypoints: FloatArray  # (6, 2): ojo der., ojo izq., nariz, boca, oreja der., oreja izq.
    score: float = 1.0


@dataclass(slots=True)
class Expression:
    """Expresión de la cara (FaceLandmarker). Izquierda y derecha son las de la persona."""

    blink_left: float  # 0 = ojo abierto, 1 = cerrado
    blink_right: float
    jaw_open: float
    brow_up: float
    eye_left: tuple[float, float]  # centro del ojo, normalizado
    eye_right: tuple[float, float]
    width: float = 0.2  # ancho de la cara (distancia entre sienes), normalizado en x

    def to_json(self) -> dict[str, Any]:
        return {
            "blink_left": round(self.blink_left, 4),
            "blink_right": round(self.blink_right, 4),
            "jaw_open": round(self.jaw_open, 4),
            "brow_up": round(self.brow_up, 4),
            "eye_left": [round(v, 5) for v in self.eye_left],
            "eye_right": [round(v, 5) for v in self.eye_right],
            "width": round(self.width, 5),
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Expression:
        return cls(
            float(d["blink_left"]),
            float(d["blink_right"]),
            float(d["jaw_open"]),
            float(d["brow_up"]),
            (float(d["eye_left"][0]), float(d["eye_left"][1])),
            (float(d["eye_right"][0]), float(d["eye_right"][1])),
            float(d.get("width", 0.2)),
        )


@dataclass(slots=True)
class Observation:
    aspect: float
    hands: list[Hand] = field(default_factory=list)
    face: Face | None = None
    t: float = 0.0
    person_mask: npt.NDArray[np.float32] | None = None  # (H, W) en [0, 1], hito (c)
    expression: Expression | None = None  # solo si hay gestos de cara activos

    def to_json(self) -> dict[str, Any]:
        extra = {} if self.expression is None else {"expression": self.expression.to_json()}
        return {
            **extra,
            "aspect": self.aspect,
            "hands": [
                {"handedness": h.handedness, "landmarks": h.landmarks.round(5).tolist()}
                for h in self.hands
            ],
            "face": None
            if self.face is None
            else {
                "bbox": [round(v, 5) for v in self.face.bbox],
                "keypoints": self.face.keypoints.round(5).tolist(),
            },
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Observation:
        face = data.get("face")
        return cls(
            aspect=float(data["aspect"]),
            hands=[
                Hand(np.asarray(h["landmarks"], dtype=np.float32), h.get("handedness", "Unknown"))
                for h in data.get("hands", [])
            ],
            face=None
            if face is None
            else Face(
                _bbox(face["bbox"]),
                np.asarray(face["keypoints"], dtype=np.float32),
            ),
            t=float(data.get("t", 0.0)),
            expression=Expression.from_json(data["expression"]) if "expression" in data else None,
        )
