import numpy as np
import pytest

from gestocam.gestures.classifier import Match
from gestocam.gestures.state_machine import GestureEvent, GestureStateMachine

DT = 1 / 30


def feed(sm: GestureStateMachine, seq: list[str | None], t0: float = 0.0) -> list[GestureEvent]:
    events = []
    for i, g in enumerate(seq):
        ev = sm.update(g, t0 + i * DT)  # type: ignore[arg-type]
        if ev:
            events.append(ev)
    return events


def make(**kw: float) -> GestureStateMachine:
    params = {"min_frames": 5, "grace_frames": 2, "cooldown_s": 2.0} | kw
    return GestureStateMachine({"v_sign": 0.8, "palms_together": 0.5}, **params)  # type: ignore[arg-type]


def test_fires_after_hold_time() -> None:
    sm = make()
    events = feed(sm, ["v_sign"] * 30)
    assert len(events) == 1
    assert events[0].gesture == "v_sign"
    assert events[0].t == pytest.approx(0.8, abs=DT)


def test_does_not_fire_if_released_early() -> None:
    assert feed(make(), ["v_sign"] * 20 + [None] * 10) == []


def test_min_frames_required_even_if_time_passed() -> None:
    sm = make(min_frames=10)
    # 3 fotogramas muy espaciados (cámara lenta): pasa el tiempo pero no los fotogramas
    assert sm.update("v_sign", 0.0) is None
    assert sm.update("v_sign", 0.5) is None
    assert sm.update("v_sign", 1.0) is None


def test_grace_frames_tolerate_dropouts() -> None:
    seq = ["v_sign"] * 10 + [None, None] + ["v_sign"] * 20
    assert len(feed(make(), seq)) == 1


def test_longer_dropout_resets() -> None:
    seq = (["v_sign"] * 20 + [None] * 3) * 3
    assert feed(make(), seq) == []


def test_other_gesture_resets_immediately() -> None:
    seq = ["v_sign"] * 20 + ["palms_together"] * 10
    assert feed(make(), seq) == []
    sm = make()
    events = feed(sm, ["v_sign"] * 20 + ["palms_together"] * 20)
    assert [e.gesture for e in events] == ["palms_together"]


def test_must_release_before_refiring() -> None:
    events = feed(make(cooldown_s=0.0), ["v_sign"] * 200)
    assert len(events) == 1


def test_cooldown_blocks_and_then_allows() -> None:
    sm = make(cooldown_s=2.0)
    seq = ["v_sign"] * 30 + [None] * 5 + ["v_sign"] * 30  # vuelve antes de 2 s
    assert len(feed(sm, seq)) == 1
    later = feed(sm, ["v_sign"] * 30, t0=10.0)
    assert len(later) == 1


def test_held_through_cooldown_fires_when_it_ends() -> None:
    sm = make(cooldown_s=1.5)
    feed(sm, ["v_sign"] * 30)  # dispara en 0,8 s
    events = feed(sm, ["palms_together"] * 60, t0=30 * DT)
    assert len(events) == 1
    assert events[0].t >= 0.8 + 1.5 - DT


def test_progress_and_cooldown_flags() -> None:
    sm = make()
    assert sm.progress == 0.0
    feed(sm, ["v_sign"] * 13)  # 0,4 s
    assert sm.progress == pytest.approx(0.5, abs=0.05)
    feed(sm, ["v_sign"] * 20, t0=13 * DT)
    assert sm.progress == 0.0  # ya disparado
    assert sm.in_cooldown


def test_unknown_gesture_uses_default_hold() -> None:
    sm = GestureStateMachine({}, min_frames=1, default_hold_s=0.1)
    assert sm.hold_for("thumbs_up") == 0.1
    assert len(feed(sm, ["thumbs_up"] * 10)) == 1


def _match(x: float) -> Match:
    return Match(np.array([x, 0.0], dtype=np.float32), 0.2)


def test_moving_hand_does_not_fire_until_still() -> None:
    sm = make(max_speed=2.0)
    events = []
    # 1,5 s moviéndose a 0,1 por fotograma = 15 tamaños de mano por segundo
    for i in range(45):
        ev = sm.update("v_sign", i * DT, _match(0.1 * i))
        events += [ev] if ev else []
    assert events == []
    assert sm.speed > 2.0
    # se detiene: dispara en cuanto la velocidad media baja del límite
    for i in range(45, 90):
        ev = sm.update("v_sign", i * DT, _match(4.5))
        events += [ev] if ev else []
    assert len(events) == 1
    assert events[0].t < 90 * DT


def test_still_hand_fires_normally() -> None:
    sm = make(max_speed=2.0)
    events = [e for i in range(30) if (e := sm.update("v_sign", i * DT, _match(0.5)))]
    assert len(events) == 1
    assert sm.speed == 0.0
