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
    PINKY,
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
from gestocam.vision.types import Expression, Face, Observation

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
    expression: Expression | None = None
    aspect: float = 1.0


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
    return Scene(hands, face, obs.expression, obs.aspect)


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


def _is_open_palm(h: HandFeatures, th: GestureThresholds) -> bool:
    return (
        h.all(EXT, *FOUR)
        and h.states["thumb"] is not FOLD
        and palm_width(h.pts) >= th.open_palm_width_min
        and tilt_from_vertical(h.pts[WRIST], h.pts[MIDDLE[0]]) <= th.open_palm_max_tilt
    )


def ok_sign(scene: Scene, th: GestureThresholds) -> Match | None:
    """Pulgar e índice formando un círculo (yemas juntas) y los otros tres dedos estirados."""
    for h in scene.hands:
        if h.states["index"] is EXT or not h.all(EXT, "middle", "ring", "pinky"):
            continue
        if dist(h.pts[THUMB[3]], h.pts[INDEX[3]]) / h.size <= th.ok_touch_max:
            return _single(h)
    return None


def _pointing(h: HandFeatures) -> bool:
    return h.states["index"] is EXT and h.all(FOLD, "middle", "ring", "pinky")


def index_touch(scene: Scene, th: GestureThresholds) -> Match | None:
    """Las dos manos señalando, con las yemas de los índices juntas («chocar los índices»)."""
    pair = _two_hands(scene)
    if pair is None:
        return None
    a, b, size = pair
    if not (_pointing(a) and _pointing(b)):
        return None
    if dist(a.pts[INDEX[3]], b.pts[INDEX[3]]) / size > th.index_touch_max:
        return None
    mid = (a.pts[INDEX[3], :2] + b.pts[INDEX[3], :2]) / 2
    return Match(np.asarray(mid, dtype=np.float32), size)


def both_palms(scene: Scene, th: GestureThresholds) -> Match | None:
    """Las dos manos abiertas, separadas y de frente («manos arriba»)."""
    pair = _two_hands(scene)
    if pair is None:
        return None
    a, b, size = pair
    if not (_is_open_palm(a, th) and _is_open_palm(b, th)):
        return None
    if dist(a.pts[WRIST], b.pts[WRIST]) / size < th.both_palms_wrist_min:
        return None
    return _pair_match(a, b, size)


def horns(scene: Scene, th: GestureThresholds) -> Match | None:
    """Cuernos: índice y meñique estirados, corazón y anular plegados."""
    for h in scene.hands:
        if h.all(EXT, "index", "pinky") and h.all(FOLD, "middle", "ring"):
            return _single(h)
    return None


def shaka(scene: Scene, th: GestureThresholds) -> Match | None:
    """Shaka («hang loose»): pulgar y meñique estirados, el resto plegados."""
    for h in scene.hands:
        # el meñique debe apartarse del pulgar (si no, se confunde con un puño)
        if (
            h.states["thumb"] is EXT
            and h.states["pinky"] is EXT
            and h.all(FOLD, *FOUR[:3])
            and dist(h.pts[PINKY[3]], h.pts[THUMB[3]]) / h.size > 0.9
        ):
            return _single(h)
    return None


def three_fingers(scene: Scene, th: GestureThresholds) -> Match | None:
    """Índice, corazón y anular estirados; meñique plegado."""
    for h in scene.hands:
        if h.all(EXT, "index", "middle", "ring") and h.states["pinky"] is FOLD:
            return _single(h)
    return None


def point_up(scene: Scene, th: GestureThresholds) -> Match | None:
    """Solo el índice estirado y apuntando hacia arriba."""
    for h in scene.hands:
        if not _pointing(h) or h.states["thumb"] is EXT:
            continue
        if tilt_from_vertical(h.pts[INDEX[0]], h.pts[INDEX[3]]) <= th.point_up_max_tilt:
            return _single(h)
    return None


def fist(scene: Scene, th: GestureThresholds) -> Match | None:
    """Puño cerrado: los cuatro dedos y el pulgar plegados."""
    for h in scene.hands:
        if h.all(FOLD, *FOUR) and h.states["thumb"] is FOLD:
            return _single(h)
    return None


# --- Gestos de cara -----------------------------------------------------------------------


def _face_match(scene: Scene, point: tuple[float, float]) -> Match:
    e = scene.expression
    assert e is not None
    anchor = np.array([point[0] * scene.aspect, point[1]], dtype=np.float32)
    return Match(anchor, max(e.width * scene.aspect, 1e-3))


def _wink(scene: Scene, th: GestureThresholds, left: bool) -> Match | None:
    e = scene.expression
    if e is None:
        return None
    closed, other = (e.blink_left, e.blink_right) if left else (e.blink_right, e.blink_left)
    if closed >= th.wink_closed_min and other <= th.wink_open_max:
        return _face_match(scene, e.eye_left if left else e.eye_right)
    return None


def wink_left(scene: Scene, th: GestureThresholds) -> Match | None:
    """Guiño con el ojo izquierdo (el tuyo), con el derecho abierto."""
    return _wink(scene, th, left=True)


def wink_right(scene: Scene, th: GestureThresholds) -> Match | None:
    return _wink(scene, th, left=False)


def _eyes_mid(e: Expression) -> tuple[float, float]:
    return ((e.eye_left[0] + e.eye_right[0]) / 2, (e.eye_left[1] + e.eye_right[1]) / 2)


def mouth_open(scene: Scene, th: GestureThresholds) -> Match | None:
    """Boca muy abierta («¡oh!»), mantenida."""
    e = scene.expression
    if e is None or e.jaw_open < th.mouth_open_min:
        return None
    return _face_match(scene, _eyes_mid(e))


def eyebrows_raised(scene: Scene, th: GestureThresholds) -> Match | None:
    """Cejas levantadas, mantenidas."""
    e = scene.expression
    if e is None or e.brow_up < th.eyebrows_raised_min:
        return None
    return _face_match(scene, _eyes_mid(e))


GESTURES: dict[GestureName, Callable[[Scene, GestureThresholds], Match | None]] = {
    "two_fingers_forehead": two_fingers_forehead,
    "palms_together": palms_together,
    "v_sign": v_sign,
    "open_palm": open_palm,
    "thumbs_up": thumbs_up,
    "heart_hands": heart_hands,
    "ok_sign": ok_sign,
    "index_touch": index_touch,
    "both_palms": both_palms,
    "horns": horns,
    "shaka": shaka,
    "three_fingers": three_fingers,
    "point_up": point_up,
    "fist": fist,
    "wink_left": wink_left,
    "wink_right": wink_right,
    "mouth_open": mouth_open,
    "eyebrows_raised": eyebrows_raised,
}


class GestureClassifier:
    def __init__(self, cfg: GesturesConfig) -> None:
        self._th = cfg.thresholds
        enabled = set(cfg.enabled)
        order = [g for g in cfg.priority if g in enabled]
        # Los habilitados que no figuren en la prioridad van al final.
        self.order: list[GestureName] = [*order, *(g for g in cfg.enabled if g not in order)]

    def classify(self, obs: Observation) -> Classification:
        if not obs.hands and obs.expression is None:
            return Classification(None)
        scene = build_scene(obs, self._th)
        found = [(g, m) for g in self.order if (m := GESTURES[g](scene, self._th)) is not None]
        if not found:
            return Classification(None)
        return Classification(found[0][0], [g for g, _ in found], found[0][1])
