"""Clasificador geométrico de gestos sobre los landmarks de mano y cara.

Cada gesto es una función pura que recibe la observación ya convertida a unidades métricas
y devuelve un `Match` (dónde está el gesto y a qué escala) o None. Si varios gestos
coinciden en el mismo fotograma, gana el primero en `priority`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from gestocam.config import GestureName, GesturesConfig, GestureThresholds
from gestocam.gestures.geometry import (
    INDEX,
    MIDDLE,
    THUMB,
    TIPS,
    WRIST,
    FingerState,
    Points,
    dist,
    finger_states,
    fingertip_gap,
    hand_size,
    palm_width,
    point_to_metric,
    tilt_from_vertical,
    to_metric,
)
from gestocam.vision.types import Face, Observation

EXT, FOLD = FingerState.EXTENDED, FingerState.FOLDED
FOUR = ("index", "middle", "ring", "pinky")


@dataclass(slots=True)
class HandFeatures:
    pts: Points
    size: float
    states: dict[str, FingerState]

    def all(self, state: FingerState, *fingers: str) -> bool:
        return all(self.states[f] is state for f in fingers)

    @property
    def anchor(self) -> Points:
        return np.asarray(self.pts[MIDDLE[0], :2], dtype=np.float32)


@dataclass(slots=True)
class FaceFeatures:
    forehead: Points  # (2,) métrico
    width: float
    mouth_y: float


@dataclass(slots=True)
class Scene:
    hands: list[HandFeatures]
    face: FaceFeatures | None


@dataclass(frozen=True, slots=True)
class Match:
    anchor: Points  # punto métrico que sigue al gesto (para medir si la mano está quieta)
    scale: float  # tamaño de mano, para normalizar velocidades


@dataclass(slots=True)
class Classification:
    gesture: GestureName | None
    matches: list[GestureName] = field(default_factory=list)
    match: Match | None = None


def face_features(face: Face, aspect: float, forehead_offset: float) -> FaceFeatures:
    kps = point_to_metric(face.keypoints, aspect)
    eyes = (kps[0] + kps[1]) / 2
    mouth = kps[3]
    forehead = eyes + forehead_offset * (eyes - mouth)
    return FaceFeatures(forehead, face.bbox[2] * aspect, float(mouth[1]))


def build_scene(obs: Observation, th: GestureThresholds) -> Scene:
    hands = []
    for h in obs.hands:
        pts = to_metric(h.landmarks, obs.aspect)
        states = finger_states(
            pts, th.finger_extended_ratio, th.finger_folded_ratio, th.thumb_extended_angle
        )
        hands.append(HandFeatures(pts, hand_size(pts), states))
    face = None if obs.face is None else face_features(obs.face, obs.aspect, th.forehead_offset)
    return Scene(hands, face)


def _single(h: HandFeatures) -> Match:
    return Match(h.anchor, h.size)


# --- Gestos -------------------------------------------------------------------------------


def _two_fingers(h: HandFeatures) -> bool:
    """Índice y corazón extendidos; anular y meñique sin extender y al menos uno plegado
    (mucha gente no cierra del todo el meñique). El pulgar da igual."""
    if not h.all(EXT, "index", "middle"):
        return False
    rest = (h.states["ring"], h.states["pinky"])
    return EXT not in rest and FOLD in rest


def _tips_gap(h: HandFeatures) -> float:
    return dist(h.pts[TIPS["index"]], h.pts[TIPS["middle"]]) / h.size


def _tips_mid(h: HandFeatures) -> Points:
    return np.asarray((h.pts[TIPS["index"]] + h.pts[TIPS["middle"]]) / 2, dtype=np.float32)


def two_fingers_forehead(scene: Scene, th: GestureThresholds) -> Match | None:
    if scene.face is None:
        return None
    for h in scene.hands:
        if _two_fingers(h) and _tips_gap(h) <= th.fingers_together_max:
            d = dist(_tips_mid(h), scene.face.forehead) / scene.face.width
            if d <= th.forehead_near_max:
                return _single(h)
    return None


def v_sign(scene: Scene, th: GestureThresholds) -> Match | None:
    for h in scene.hands:
        if not (_two_fingers(h) and _tips_gap(h) >= th.v_spread_min):
            continue
        if scene.face is not None:
            d = dist(_tips_mid(h), scene.face.forehead) / scene.face.width
            if d < th.forehead_far_min:
                continue
        return _single(h)
    return None


def _two_hands(scene: Scene) -> tuple[HandFeatures, HandFeatures, float] | None:
    if len(scene.hands) < 2:
        return None
    a, b = scene.hands[0], scene.hands[1]
    return a, b, (a.size + b.size) / 2


def _pair_match(a: HandFeatures, b: HandFeatures, size: float) -> Match:
    return Match(np.asarray((a.anchor + b.anchor) / 2, dtype=np.float32), size)


def _below_mouth(scene: Scene, y: float, margin: float) -> bool:
    return scene.face is None or y >= scene.face.mouth_y + margin


def palms_together(scene: Scene, th: GestureThresholds) -> Match | None:
    pair = _two_hands(scene)
    if pair is not None:
        a, b, size = pair
        ok = (
            dist(a.pts[WRIST], b.pts[WRIST]) / size <= th.palms_wrist_max
            and dist(a.pts[MIDDLE[3]], b.pts[MIDDLE[3]]) / size <= th.palms_tips_max
            and all(
                h.states["middle"] is not FOLD
                and tilt_from_vertical(h.pts[WRIST], h.pts[MIDDLE[3]]) <= 45
                for h in (a, b)
            )
            and _below_mouth(scene, (a.pts[WRIST][1] + b.pts[WRIST][1]) / 2, 0.0)
        )
        if ok:
            return _pair_match(a, b, size)
    # Con las palmas pegadas y de canto, MediaPipe suele ver una sola mano: dedos rectos y
    # juntos, palma muy estrecha, vertical y por debajo de la boca.
    for h in scene.hands:
        if (
            h.all(EXT, *FOUR)
            and palm_width(h.pts) <= th.palms_single_width_max
            and fingertip_gap(h.pts) <= th.fingers_closed_gap_max
            and tilt_from_vertical(h.pts[WRIST], h.pts[MIDDLE[3]]) <= 30
            and _below_mouth(scene, float(h.pts[WRIST][1]), 0.5 * h.size)
        ):
            return _single(h)
    return None


def heart_hands(scene: Scene, th: GestureThresholds) -> Match | None:
    pair = _two_hands(scene)
    if pair is None:
        return None
    a, b, size = pair
    ia, ib = a.pts[INDEX[3]], b.pts[INDEX[3]]
    ta, tb = a.pts[THUMB[3]], b.pts[THUMB[3]]
    if dist(ia, ib) / size > th.heart_tips_max or dist(ta, tb) / size > th.heart_tips_max:
        return None
    # Índices arriba, pulgares abajo, muñecas separadas: forma de corazón.
    if (ia[1] + ib[1]) / 2 > (ta[1] + tb[1]) / 2 - 0.3 * size:
        return None
    if dist(a.pts[WRIST], b.pts[WRIST]) / size <= 1.0:
        return None
    return _pair_match(a, b, size)


def thumbs_up(scene: Scene, th: GestureThresholds) -> Match | None:
    for h in scene.hands:
        if h.states["thumb"] is not EXT or not h.all(FOLD, *FOUR):
            continue
        tip = h.pts[THUMB[3]]
        if tilt_from_vertical(h.pts[THUMB[1]], tip) > th.thumbs_up_max_tilt:
            continue
        others = np.delete(h.pts, THUMB, axis=0)  # muñeca y los otros cuatro dedos
        if tip[1] < float(np.min(others[:, 1])) - 0.3 * h.size:  # el pulgar sobresale arriba
            return _single(h)
    return None


def open_palm(scene: Scene, th: GestureThresholds) -> Match | None:
    for h in scene.hands:
        if not h.all(EXT, *FOUR) or h.states["thumb"] is FOLD:
            continue
        if palm_width(h.pts) < th.open_palm_width_min:  # de canto: no es «palma abierta»
            continue
        if tilt_from_vertical(h.pts[WRIST], h.pts[MIDDLE[0]]) <= th.open_palm_max_tilt:
            return _single(h)
    return None


GESTURES: dict[GestureName, Callable[[Scene, GestureThresholds], Match | None]] = {
    "two_fingers_forehead": two_fingers_forehead,
    "palms_together": palms_together,
    "v_sign": v_sign,
    "open_palm": open_palm,
    "thumbs_up": thumbs_up,
    "heart_hands": heart_hands,
}


class GestureClassifier:
    def __init__(self, cfg: GesturesConfig) -> None:
        self._th = cfg.thresholds
        enabled = set(cfg.enabled)
        order = [g for g in cfg.priority if g in enabled]
        # Los habilitados que no figuren en la prioridad van al final.
        self.order: list[GestureName] = [*order, *(g for g in cfg.enabled if g not in order)]

    def classify(self, obs: Observation) -> Classification:
        if not obs.hands:
            return Classification(None)
        scene = build_scene(obs, self._th)
        found = [(g, m) for g in self.order if (m := GESTURES[g](scene, self._th)) is not None]
        if not found:
            return Classification(None)
        return Classification(found[0][0], [g for g, _ in found], found[0][1])
