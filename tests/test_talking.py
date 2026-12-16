"""Criterio 2 con datos sintéticos: los gestos sostenidos se disparan en < 1,2 s y una
conversación gesticulada de 2 minutos produce como mucho 1 falso positivo."""

from __future__ import annotations

import numpy as np
import pytest

from gestocam.config import AppConfig, GestureName, GesturesConfig
from gestocam.engine import GestureEngine, watched_gestures
from gestocam.vision.types import Hand, Observation

from . import synthetic
from .synthetic import FOLDED, HALF, SLIGHT, THUMB_FOLDED, THUMB_RELAXED, HandPose, make_hand

FPS = 30


def _jitter(obs: Observation, rng: np.random.Generator, sigma: float = 0.003) -> Observation:
    return Observation(
        obs.aspect,
        [
            Hand(h.landmarks + rng.normal(0, sigma, h.landmarks.shape).astype(np.float32))
            for h in obs.hands
        ],
        obs.face,
        t=obs.t,
        expression=synthetic.noisy_expression(obs.expression, rng),
    )


@pytest.mark.parametrize(
    "scenario",
    [
        "forehead_two_fingers",
        "palms_together",
        "v_sign_chest",
        "thumbs_up",
        "heart_hands",
        "open_palm",
        "ok_sign",
        "index_touch",
        "both_palms",
        "horns",
        "shaka",
        "three_fingers",
        "wink_left",
        "wink_right",
        "mouth_open",
        "eyebrows_raised",
    ],
)
def test_held_gesture_fires_within_budget(scenario: str) -> None:
    expected, obs = synthetic.scenarios()[scenario]
    engine = GestureEngine(GesturesConfig())
    rng = np.random.default_rng(1)
    fired_at = None
    for i in range(2 * FPS):
        frame = _jitter(obs, rng)
        frame.t = i / FPS
        _, ev = engine.update(frame)
        if ev:
            assert ev.gesture == expected
            fired_at = frame.t
            break
    assert fired_at is not None and fired_at < 1.2


def _talking_pose(rng: np.random.Generator) -> HandPose:
    """Posturas típicas al hablar: mano relajada, a medio cerrar, señalando, puño, abierta
    de lado... en posiciones y giros aleatorios delante del cuerpo."""
    names = ("index", "middle", "ring", "pinky")
    kind = rng.choice(["relaxed", "half", "point", "fist", "open_side", "mixed"])
    if kind == "relaxed":
        fingers = dict.fromkeys(names, SLIGHT)
    elif kind == "half":
        fingers = dict.fromkeys(names, HALF)
    elif kind == "point":
        fingers = {"index": SLIGHT, "middle": FOLDED, "ring": FOLDED, "pinky": FOLDED}
    elif kind == "fist":
        fingers = dict.fromkeys(names, FOLDED)
    elif kind == "open_side":
        fingers = dict.fromkeys(names, SLIGHT)
    else:
        fingers = {n: (SLIGHT, HALF, FOLDED)[rng.integers(3)] for n in names}
    roll = (
        float(rng.uniform(55, 110) * rng.choice([-1, 1]))
        if kind == "open_side"
        else float(rng.uniform(-60, 60))
    )
    return HandPose(
        fingers=fingers,
        thumb=(THUMB_RELAXED, THUMB_FOLDED)[rng.integers(2)],
        roll=roll,
        yaw=float(rng.uniform(-40, 40)),
        mirror=bool(rng.integers(2)),
        wrist=(float(rng.uniform(0.4, 1.4)), float(rng.uniform(0.6, 1.0))),
    )


def _default_watched() -> GesturesConfig:
    """Los gestos que vigila la emisión con la configuración por defecto (los que tienen
    efecto asignado). El puño y el índice arriba no vienen asignados: son posturas
    habituales al hablar."""
    cfg = AppConfig()
    return cfg.gestures.model_copy(update={"enabled": sorted(watched_gestures(cfg))})


def test_two_minutes_of_talking_at_most_one_false_positive() -> None:
    rng = np.random.default_rng(2024)
    engine = GestureEngine(_default_watched())
    events: list[GestureName] = []
    t = 0.0
    while t < 120.0:
        # Cada postura dura entre 0,15 y 1,5 s, con una o dos manos (o ninguna).
        n_hands = int(rng.choice([0, 1, 1, 2]))
        poses = [_talking_pose(rng) for _ in range(n_hands)]
        hands = [make_hand(p) for p in poses]
        seconds = rng.uniform(0.15, 1.5)
        # Cara al hablar: boca moviéndose, cejas expresivas y parpadeos (de los dos ojos, a
        # veces algo asimétricos; un parpadeo dura menos de 0,3 s).
        blink = 0.9 if seconds < 0.3 and rng.random() < 0.5 else rng.uniform(0.0, 0.3)
        expr = synthetic.expression(
            blink_left=float(np.clip(blink + rng.normal(0, 0.08), 0, 1)),
            blink_right=float(np.clip(blink + rng.normal(0, 0.08), 0, 1)),
            jaw_open=float(rng.uniform(0.0, 0.5)),
            brow_up=float(rng.uniform(0.0, 0.5)),
        )
        base = Observation(synthetic.ASPECT, hands, synthetic.FACE, expression=expr)
        for _ in range(int(seconds * FPS)):
            frame = _jitter(base, rng)
            frame.t = t
            _, ev = engine.update(frame)
            if ev:
                events.append(ev.gesture)
            t += 1 / FPS
    assert len(events) <= 1, events
