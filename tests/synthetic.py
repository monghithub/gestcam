"""Generador sintético de landmarks de mano y cara para probar el clasificador sin cámara.

Una mano se construye como cadena cinemática 3D en unidades métricas (x · aspect, y) con la
muñeca en el origen y los dedos hacia arriba (-y). Flexionar una articulación gira el dedo
hacia la cámara (-z) y luego hacia abajo, como hace una mano real.

`python -m tests.synthetic` regenera los JSON de tests/data/gestures/.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from gestocam.vision.types import Expression, Face, Hand, Observation

ASPECT = 16 / 9
DATA_DIR = Path(__file__).parent / "data" / "gestures"

# Nudillo (x, y) en unidades del tamaño de la mano, longitudes de falanges y ángulo base.
_FINGER_GEOM = {
    "index": ((-0.32, -0.92), (0.42, 0.25, 0.21), -8.0),
    "middle": ((0.0, -1.0), (0.47, 0.29, 0.22), 0.0),
    "ring": ((0.22, -0.93), (0.44, 0.27, 0.21), 7.0),
    "pinky": ((0.42, -0.80), (0.34, 0.20, 0.18), 15.0),
}
_THUMB_CMC = (-0.22, -0.25)
_THUMB_LEN = (0.32, 0.28, 0.24)

EXTENDED = (0.0, 0.0, 0.0)
SLIGHT = (15.0, 15.0, 10.0)
HALF = (40.0, 50.0, 30.0)
FOLDED = (80.0, 100.0, 60.0)

THUMB_EXTENDED = (-60.0, -60.0, -60.0)
THUMB_FOLDED = (-30.0, 30.0, 75.0)
THUMB_RELAXED = (-40.0, -20.0, 0.0)


@dataclass
class HandPose:
    fingers: dict[str, tuple[float, float, float]] = field(
        default_factory=lambda: dict.fromkeys(_FINGER_GEOM, EXTENDED)
    )
    spread: dict[str, float] = field(default_factory=dict)  # grados extra por dedo
    thumb: tuple[float, float, float] = THUMB_RELAXED  # ángulo de cada falange (grados)
    roll: float = 0.0  # giro en el plano de la imagen (grados, + = horario)
    yaw: float = 0.0  # giro alrededor del eje vertical (grados)
    mirror: bool = False  # mano del otro lado (índice hacia +x)
    scale: float = 0.2  # muñeca -> nudillo del corazón, en unidades métricas
    wrist: tuple[float, float] = (0.9, 0.7)  # posición métrica de la muñeca


def _rotate(v: np.ndarray, axis: np.ndarray, deg: float) -> np.ndarray:
    th = math.radians(deg)
    k = axis / np.linalg.norm(axis)
    return v * math.cos(th) + np.cross(k, v) * math.sin(th) + k * np.dot(k, v) * (1 - math.cos(th))


def hand_points(pose: HandPose) -> np.ndarray:
    """(21, 3) en unidades métricas."""
    pts = np.zeros((21, 3))
    for base, (name, ((mx, my), lengths, angle)) in zip(
        (5, 9, 13, 17), _FINGER_GEOM.items(), strict=True
    ):
        a = math.radians(angle + pose.spread.get(name, 0.0))
        d0 = np.array([math.sin(a), -math.cos(a), 0.0])
        axis = np.array([math.cos(a), math.sin(a), 0.0])
        pos = np.array([mx, my, 0.0])
        pts[base] = pos
        flex = 0.0
        for j, (length, f) in enumerate(zip(lengths, pose.fingers[name], strict=True)):
            flex += f
            pos = pos + length * _rotate(d0, axis, flex)
            pts[base + j + 1] = pos
    pos = np.array([*_THUMB_CMC, 0.0])
    pts[1] = pos
    for j, (length, ang) in enumerate(zip(_THUMB_LEN, pose.thumb, strict=True)):
        a = math.radians(ang)
        pos = pos + length * np.array([math.sin(a), -math.cos(a), -0.15])
        pts[2 + j] = pos
    if pose.mirror:
        pts[:, 0] *= -1
    pts = np.array([_rotate(p, np.array([0.0, 1.0, 0.0]), pose.yaw) for p in pts])
    pts = np.array([_rotate(p, np.array([0.0, 0.0, 1.0]), pose.roll) for p in pts])
    pts *= pose.scale
    pts[:, 0] += pose.wrist[0]
    pts[:, 1] += pose.wrist[1]
    return pts


def make_hand(pose: HandPose, aspect: float = ASPECT) -> Hand:
    pts = hand_points(pose)
    norm = pts.copy()
    norm[:, 0] /= aspect
    norm[:, 2] = (pts[:, 2] - pts[0, 2]) / aspect
    return Hand(norm.astype(np.float32), "Left" if pose.mirror else "Right")


def make_face(
    center: tuple[float, float] = (0.9, 0.35), width: float = 0.3, aspect: float = ASPECT
) -> Face:
    cx, cy = center
    w = width
    kps = np.array(
        [
            (cx - 0.21 * w, cy - 0.18 * w), (cx + 0.21 * w, cy - 0.18 * w),  # ojos
            (cx, cy + 0.05 * w), (cx, cy + 0.27 * w),  # nariz, boca
            (cx - 0.47 * w, cy - 0.10 * w), (cx + 0.47 * w, cy - 0.10 * w),  # orejas
        ]
    )  # fmt: skip
    kps[:, 0] /= aspect
    return Face(((cx - w / 2) / aspect, cy - w / 2, w / aspect, w), kps.astype(np.float32))


FACE = make_face()
FOREHEAD = (0.9, 0.35 - 0.18 * 0.3 - 0.7 * 0.45 * 0.3)  # ojos + 0.7 · (ojos - boca)


def _fingers(**states: tuple[float, float, float]) -> dict[str, tuple[float, float, float]]:
    base = dict.fromkeys(_FINGER_GEOM, FOLDED)
    base.update(states)
    return base


def two_fingers_pose(together: bool, wrist: tuple[float, float], roll: float = 0.0) -> HandPose:
    spread = {"index": 14.0, "middle": -4.0} if together else {"index": -10.0, "middle": 14.0}
    return HandPose(
        fingers=_fingers(index=EXTENDED, middle=EXTENDED),
        spread=spread,
        thumb=THUMB_FOLDED,
        roll=roll,
        wrist=wrist,
    )


def forehead_wrist(scale: float = 0.2) -> tuple[float, float]:
    """Muñeca colocada para que las yemas de índice y corazón queden en la frente."""
    tips = hand_points(two_fingers_pose(True, (0.0, 0.0)))[[8, 12], :2].mean(axis=0)
    return (FOREHEAD[0] - tips[0], FOREHEAD[1] - tips[1])


def palms_pair() -> list[Hand]:
    common = {"fingers": dict.fromkeys(_FINGER_GEOM, EXTENDED), "thumb": THUMB_RELAXED}
    return [
        make_hand(HandPose(**common, yaw=75, wrist=(0.86, 0.78))),  # type: ignore[arg-type]
        make_hand(HandPose(**common, yaw=-75, mirror=True, wrist=(0.94, 0.78))),  # type: ignore[arg-type]
    ]


def heart_pair() -> list[Hand]:
    curl = {"index": (20.0, 70.0, 50.0), "middle": FOLDED, "ring": FOLDED, "pinky": FOLDED}
    thumb = (-60.0, -90.0, -120.0)
    return [
        make_hand(HandPose(fingers=curl, thumb=thumb, roll=35, mirror=True, wrist=(0.7, 0.62))),
        make_hand(HandPose(fingers=curl, thumb=thumb, roll=-35, wrist=(1.1, 0.62))),
    ]


def ok_hand(wrist: tuple[float, float]) -> Hand:
    """Signo OK: índice curvado con la yema tocando la del pulgar; el resto estirados."""
    pose = HandPose(
        fingers=_fingers(index=(30.0, 60.0, 40.0), middle=EXTENDED, ring=EXTENDED, pinky=EXTENDED),
        thumb=(-50.0, -20.0, 10.0),
        wrist=wrist,
    )
    pts = hand_points(pose)
    tip = pts[8]
    # pulgar: lleva IP y yema hasta la yema del índice (cerrando el círculo)
    pts[3] = (pts[2] + tip) / 2 + np.array([-0.01, 0.0, 0.0])
    pts[4] = tip + np.array([-0.012, 0.004, 0.0])
    norm = pts.copy()
    norm[:, 0] /= ASPECT
    norm[:, 2] = (pts[:, 2] - pts[0, 2]) / ASPECT
    return Hand(norm.astype(np.float32), "Right")


def index_touch_pair(gap: float = 0.0) -> list[Hand]:
    """Dos manos señalando la una a la otra, con las yemas de los índices juntas."""
    point = _fingers(index=EXTENDED)
    a = HandPose(fingers=point, thumb=THUMB_FOLDED, roll=80, wrist=(0.0, 0.0))
    b = HandPose(fingers=point, thumb=THUMB_FOLDED, roll=-80, mirror=True, wrist=(0.0, 0.0))
    target = np.array([0.9, 0.75])
    ta, tb = hand_points(a)[8, :2], hand_points(b)[8, :2]
    a.wrist = tuple(target - ta - np.array([gap / 2, 0]))  # type: ignore[assignment]
    b.wrist = tuple(target - tb + np.array([gap / 2, 0]))  # type: ignore[assignment]
    return [make_hand(a), make_hand(b)]


def expression(
    blink_left: float = 0.05,
    blink_right: float = 0.05,
    jaw_open: float = 0.05,
    brow_up: float = 0.1,
    face: Face = FACE,
) -> Expression:
    kps = face.keypoints
    # en la imagen sin espejo, el ojo izquierdo de la persona queda a la derecha
    return Expression(
        blink_left,
        blink_right,
        jaw_open,
        brow_up,
        (float(kps[1][0]), float(kps[1][1])),
        (float(kps[0][0]), float(kps[0][1])),
        float(face.bbox[2]),
    )


def noisy_expression(e: Expression | None, rng: np.random.Generator) -> Expression | None:
    """Temblor de los blendshapes (±0,04) para las pruebas de robustez."""
    if e is None:
        return None

    def j(v: float) -> float:
        return float(np.clip(v + rng.normal(0, 0.04), 0, 1))

    return Expression(
        j(e.blink_left),
        j(e.blink_right),
        j(e.jaw_open),
        j(e.brow_up),
        e.eye_left,
        e.eye_right,
        e.width,
    )


def scenarios() -> dict[str, tuple[str | None, Observation]]:
    """nombre -> (gesto esperado, observación)."""
    chest = (1.25, 0.85)

    def obs(
        hands: list[Hand], face: Face | None = FACE, expr: Expression | None = None
    ) -> Observation:
        return Observation(aspect=ASPECT, hands=hands, face=face, expression=expr)

    h = make_hand
    return {
        "forehead_two_fingers": (
            "two_fingers_forehead",
            obs([h(two_fingers_pose(True, forehead_wrist()))]),
        ),
        "forehead_two_fingers_tilted": (
            "two_fingers_forehead",
            obs([h(two_fingers_pose(True, forehead_wrist(), 8))]),
        ),
        "forehead_without_face": (None, obs([h(two_fingers_pose(True, forehead_wrist()))], None)),
        "v_sign_chest": ("v_sign", obs([h(two_fingers_pose(False, chest))])),
        "v_sign_no_face": ("v_sign", obs([h(two_fingers_pose(False, chest))], None)),
        "v_sign_at_forehead": (None, obs([h(two_fingers_pose(False, forehead_wrist()))])),
        "two_fingers_together_chest": (None, obs([h(two_fingers_pose(True, chest))])),
        "palms_together": ("palms_together", obs(palms_pair())),
        "palms_above_mouth": (
            None,
            obs(
                [
                    make_hand(HandPose(yaw=75, wrist=(0.86, 0.38))),
                    make_hand(HandPose(yaw=-75, mirror=True, wrist=(0.94, 0.38))),
                ]
            ),
        ),
        "heart_hands": ("heart_hands", obs(heart_pair())),
        "thumbs_up": (
            "thumbs_up",
            obs([h(HandPose(fingers=_fingers(), thumb=THUMB_EXTENDED, roll=60, wrist=chest))]),
        ),
        "thumb_sideways": (
            None,
            obs([h(HandPose(fingers=_fingers(), thumb=THUMB_EXTENDED, roll=0, wrist=chest))]),
        ),
        "open_palm": ("open_palm", obs([h(HandPose(thumb=THUMB_EXTENDED, wrist=chest))])),
        "open_palm_sideways": (
            None,
            obs([h(HandPose(thumb=THUMB_EXTENDED, roll=80, wrist=chest))]),
        ),
        "fist": ("fist", obs([h(HandPose(fingers=_fingers(), thumb=THUMB_FOLDED, wrist=chest))])),
        "pointing": (
            "point_up",
            obs([h(HandPose(fingers=_fingers(index=EXTENDED), thumb=THUMB_FOLDED, wrist=chest))]),
        ),
        "pointing_sideways": (
            None,
            obs(
                [
                    h(
                        HandPose(
                            fingers=_fingers(index=EXTENDED),
                            thumb=THUMB_FOLDED,
                            roll=70,
                            wrist=chest,
                        )
                    )
                ]
            ),
        ),
        "ok_sign": ("ok_sign", obs([ok_hand(chest)])),
        "index_touch": ("index_touch", obs(index_touch_pair())),
        "index_apart": (None, obs(index_touch_pair(gap=0.25))),
        "both_palms": (
            "both_palms",
            obs(
                [
                    h(HandPose(thumb=THUMB_EXTENDED, wrist=(0.5, 0.8))),
                    h(HandPose(thumb=THUMB_EXTENDED, mirror=True, wrist=(1.3, 0.8))),
                ]
            ),
        ),
        "horns": (
            "horns",
            obs(
                [
                    h(
                        HandPose(
                            fingers=_fingers(index=EXTENDED, pinky=EXTENDED),
                            thumb=THUMB_FOLDED,
                            wrist=chest,
                        )
                    )
                ]
            ),
        ),
        "shaka": (
            "shaka",
            obs([h(HandPose(fingers=_fingers(pinky=EXTENDED), thumb=THUMB_EXTENDED, wrist=chest))]),
        ),
        "three_fingers": (
            "three_fingers",
            obs(
                [
                    h(
                        HandPose(
                            fingers=_fingers(index=EXTENDED, middle=EXTENDED, ring=EXTENDED),
                            thumb=THUMB_FOLDED,
                            wrist=chest,
                        )
                    )
                ]
            ),
        ),
        "wink_left": ("wink_left", obs([], expr=expression(blink_left=0.8))),
        "wink_right": ("wink_right", obs([], expr=expression(blink_right=0.75))),
        "blink_both": (None, obs([], expr=expression(blink_left=0.9, blink_right=0.85))),
        "squint": (None, obs([], expr=expression(blink_left=0.55, blink_right=0.4))),
        "mouth_open": ("mouth_open", obs([], expr=expression(jaw_open=0.7))),
        "eyebrows_raised": ("eyebrows_raised", obs([], expr=expression(brow_up=0.8))),
        "neutral_face": (None, obs([], expr=expression())),
        "relaxed_half_curl": (
            None,
            obs([h(HandPose(fingers=dict.fromkeys(_FINGER_GEOM, HALF), wrist=chest))]),
        ),
        "hand_on_chin": (
            None,
            obs(
                [
                    h(
                        HandPose(
                            fingers=dict.fromkeys(_FINGER_GEOM, SLIGHT), roll=-70, wrist=(0.7, 0.5)
                        )
                    )
                ]
            ),
        ),
        "two_hands_apart": (
            None,
            obs(
                [
                    h(HandPose(fingers=dict.fromkeys(_FINGER_GEOM, HALF), wrist=(0.5, 0.8))),
                    h(
                        HandPose(
                            fingers=dict.fromkeys(_FINGER_GEOM, HALF), mirror=True, wrist=(1.3, 0.8)
                        )
                    ),
                ]
            ),
        ),
        "no_hands": (None, obs([])),
    }


def write_fixtures(directory: Path = DATA_DIR) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, (expected, observation) in scenarios().items():
        path = directory / f"{name}.json"
        payload = {"expected": expected, "observation": observation.to_json()}
        path.write_text(json.dumps(payload, indent=1) + "\n")
        paths.append(path)
    return paths


if __name__ == "__main__":
    for p in write_fixtures():
        print(p)
