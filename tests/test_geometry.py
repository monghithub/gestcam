import numpy as np
import pytest

from gestocam.gestures.geometry import (
    FingerState,
    dist,
    finger_state,
    finger_states,
    hand_size,
    joint_angle,
    point_to_metric,
    tilt_from_vertical,
    to_metric,
)

from .synthetic import (
    EXTENDED,
    FOLDED,
    HALF,
    THUMB_EXTENDED,
    THUMB_FOLDED,
    HandPose,
    hand_points,
)


def test_joint_angle() -> None:
    assert joint_angle((0, 1, 0), (0, 0, 0), (0, -1, 0)) == pytest.approx(180)
    assert joint_angle((1, 0, 0), (0, 0, 0), (0, 1, 0)) == pytest.approx(90)
    assert joint_angle((0, 0, 0), (0, 0, 0), (1, 0, 0)) == 180  # degenerado


def test_to_metric_scales_x_and_z() -> None:
    pts = np.array([[0.5, 0.5, 0.1]] * 21, dtype=np.float32)
    m = to_metric(pts, 2.0)
    assert m[0].tolist() == pytest.approx([1.0, 0.5, 0.2])
    assert pts[0, 0] == pytest.approx(0.5)  # no muta la entrada
    assert point_to_metric([0.25, 0.4], 2.0).tolist() == pytest.approx([0.5, 0.4])


def test_dist_and_tilt() -> None:
    assert dist((0, 0), (3, 4)) == pytest.approx(5)
    assert tilt_from_vertical((0, 1), (0, 0)) == pytest.approx(0)
    assert tilt_from_vertical((0, 0), (1, 0)) == pytest.approx(90)
    assert tilt_from_vertical((0, 0), (0, 1)) == pytest.approx(180)
    assert tilt_from_vertical((0, 0), (0, 0)) == 180


def test_hand_size_matches_scale() -> None:
    pts = hand_points(HandPose(scale=0.25))
    assert hand_size(pts.astype(np.float32)) == pytest.approx(0.25, rel=1e-3)


@pytest.mark.parametrize(
    ("flex", "expected"),
    [(EXTENDED, FingerState.EXTENDED), (FOLDED, FingerState.FOLDED), (HALF, FingerState.UNKNOWN)],
)
def test_finger_states(flex: tuple[float, float, float], expected: FingerState) -> None:
    pose = HandPose(fingers=dict.fromkeys(("index", "middle", "ring", "pinky"), flex))
    pts = hand_points(pose).astype(np.float32)
    for finger in ("index", "middle", "ring", "pinky"):
        assert finger_state(pts, finger) is expected


@pytest.mark.parametrize("roll", [-60, 0, 45, 120])
@pytest.mark.parametrize("yaw", [0, 50])
def test_states_invariant_to_rotation(roll: float, yaw: float) -> None:
    pose = HandPose(
        fingers={"index": EXTENDED, "middle": FOLDED, "ring": EXTENDED, "pinky": FOLDED},
        thumb=THUMB_EXTENDED,
        roll=roll,
        yaw=yaw,
    )
    states = finger_states(hand_points(pose).astype(np.float32))
    assert states == {
        "thumb": FingerState.EXTENDED,
        "index": FingerState.EXTENDED,
        "middle": FingerState.FOLDED,
        "ring": FingerState.EXTENDED,
        "pinky": FingerState.FOLDED,
    }


def test_thumb_folded() -> None:
    pts = hand_points(HandPose(thumb=THUMB_FOLDED)).astype(np.float32)
    assert finger_state(pts, "thumb") is FingerState.FOLDED


def test_thumb_unknown_when_bent_but_far() -> None:
    pts = hand_points(HandPose(thumb=(-90.0, -60.0, -10.0))).astype(np.float32)
    assert finger_state(pts, "thumb") is FingerState.UNKNOWN
