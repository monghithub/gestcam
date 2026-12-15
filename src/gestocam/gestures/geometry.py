"""Geometría de los 21 landmarks de la mano de MediaPipe.

Todas las funciones trabajan en unidades isótropas («métricas»): x multiplicada por la
proporción de la imagen, de modo que una distancia vale lo mismo en horizontal y vertical.
"""

from __future__ import annotations

from enum import Enum
from itertools import pairwise

import numpy as np
import numpy.typing as npt

Points = npt.NDArray[np.float32]

WRIST = 0
THUMB = (1, 2, 3, 4)  # CMC, MCP, IP, TIP
INDEX = (5, 6, 7, 8)  # MCP, PIP, DIP, TIP
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)
FINGERS = {"thumb": THUMB, "index": INDEX, "middle": MIDDLE, "ring": RING, "pinky": PINKY}
TIPS = {name: idx[3] for name, idx in FINGERS.items()}

# Pares de landmarks para dibujar la mano.
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19),
    (19, 20),
)  # fmt: skip


class FingerState(Enum):
    EXTENDED = "extended"
    FOLDED = "folded"
    UNKNOWN = "unknown"  # a medio camino: no cuenta ni como extendido ni como plegado


def to_metric(landmarks: Points, aspect: float) -> Points:
    """(21, 3) normalizados -> métricos. z (escala de x) también se multiplica por aspect."""
    pts = np.asarray(landmarks, dtype=np.float32).copy()
    pts[:, 0] *= aspect
    pts[:, 2] *= aspect
    return pts


def point_to_metric(xy: npt.ArrayLike, aspect: float) -> Points:
    p = np.asarray(xy, dtype=np.float32).copy()
    p[..., 0] *= aspect
    return p


def dist(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Distancia euclídea en el plano de la imagen (x, y)."""
    d = np.asarray(a, dtype=np.float32)[:2] - np.asarray(b, dtype=np.float32)[:2]
    return float(np.hypot(d[0], d[1]))


def joint_angle(a: npt.ArrayLike, b: npt.ArrayLike, c: npt.ArrayLike) -> float:
    """Ángulo en b (grados) entre los segmentos b->a y b->c, en 3D. 180 = recto."""
    v1 = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    v2 = np.asarray(c, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-9:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))))


def hand_size(pts: Points) -> float:
    """Escala de la mano: muñeca a nudillo del corazón, en 3D (estable sea cual sea la
    postura de los dedos)."""
    return max(float(np.linalg.norm(pts[MIDDLE[0]] - pts[WRIST])), 1e-6)


def tilt_from_vertical(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Ángulo (grados) entre el vector a->b y la vertical hacia arriba de la imagen."""
    v = np.asarray(b, dtype=np.float64)[:2] - np.asarray(a, dtype=np.float64)[:2]
    n = np.linalg.norm(v)
    if n < 1e-9:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(-v[1] / n, -1.0, 1.0))))


def straightness(pts: Points, finger: str) -> float:
    """Distancia nudillo-yema dividida por la longitud del dedo: 1 = recto, ~0,4 = cerrado.
    Mucho más estable ante el temblor de los landmarks que los ángulos de cada falange."""
    base, a, b, tip = FINGERS[finger]
    length = (
        np.linalg.norm(pts[a] - pts[base])
        + np.linalg.norm(pts[b] - pts[a])
        + np.linalg.norm(pts[tip] - pts[b])
    )
    return float(np.linalg.norm(pts[tip] - pts[base]) / max(float(length), 1e-6))


def finger_state(
    pts: Points,
    finger: str,
    extended_ratio: float = 0.90,
    folded_ratio: float = 0.65,
    thumb_angle: float = 140,
) -> FingerState:
    if finger == "thumb":
        cmc, mcp, ip, tip = THUMB
        mcp_angle = joint_angle(pts[cmc], pts[mcp], pts[ip])
        ip_angle = joint_angle(pts[mcp], pts[ip], pts[tip])
        # yema lejos del nudillo del índice (3D: no depende de cómo gire la mano)
        reach = float(np.linalg.norm(pts[tip] - pts[INDEX[0]])) / hand_size(pts)
        if mcp_angle >= thumb_angle and ip_angle >= thumb_angle and reach > 0.55:
            return FingerState.EXTENDED
        if reach < 0.45 or ip_angle < thumb_angle - 30:
            return FingerState.FOLDED
        return FingerState.UNKNOWN
    _, pip, _, tip = FINGERS[finger]
    wrist = pts[WRIST]
    tip_far = np.linalg.norm(pts[tip] - wrist) > np.linalg.norm(pts[pip] - wrist)
    ratio = straightness(pts, finger)
    if ratio >= extended_ratio and tip_far:
        return FingerState.EXTENDED
    if ratio <= folded_ratio or not tip_far:
        return FingerState.FOLDED
    return FingerState.UNKNOWN


def palm_width(pts: Points) -> float:
    """Ancho aparente de la palma (nudillo del índice a nudillo del meñique, en la imagen)
    en tamaños de mano: ~0,65 de frente, pequeño si la mano se ve de canto."""
    return dist(pts[INDEX[0]], pts[PINKY[0]]) / hand_size(pts)


def fingertip_gap(pts: Points) -> float:
    """Separación media entre yemas vecinas (índice-corazón-anular-meñique)."""
    tips = [INDEX[3], MIDDLE[3], RING[3], PINKY[3]]
    gaps = [dist(pts[a], pts[b]) for a, b in pairwise(tips)]
    return float(np.mean(gaps)) / hand_size(pts)


def finger_states(
    pts: Points, extended_ratio: float = 0.90, folded_ratio: float = 0.65, thumb_angle: float = 140
) -> dict[str, FingerState]:
    return {f: finger_state(pts, f, extended_ratio, folded_ratio, thumb_angle) for f in FINGERS}
