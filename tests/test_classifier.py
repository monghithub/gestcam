import json
from pathlib import Path

import numpy as np
import pytest

from gestocam.config import GesturesConfig
from gestocam.gestures.classifier import GestureClassifier
from gestocam.vision.types import Hand, Observation

from . import synthetic
from .synthetic import THUMB_EXTENDED, HandPose, make_hand

FIXTURES = sorted(synthetic.DATA_DIR.glob("*.json"))


def _load(path: Path) -> tuple[str | None, Observation]:
    data = json.loads(path.read_text())
    return data["expected"], Observation.from_json(data["observation"])


def test_fixtures_exist_and_are_current(tmp_path: Path) -> None:
    """Los JSON del repositorio coinciden con lo que produce el generador."""
    regenerated = {p.name: p.read_text() for p in synthetic.write_fixtures(tmp_path)}
    assert regenerated == {p.name: p.read_text() for p in FIXTURES}
    assert len(FIXTURES) >= 15


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_fixture(path: Path) -> None:
    expected, obs = _load(path)
    assert GestureClassifier(GesturesConfig()).classify(obs).gesture == expected


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_fixture_robust_to_noise(path: Path) -> None:
    """Ruido de ±0,3 % de la imagen (similar al temblor de MediaPipe): ≥ 90 % de aciertos."""
    expected, obs = _load(path)
    classifier = GestureClassifier(GesturesConfig())
    rng = np.random.default_rng(42)
    hits = 0
    for _ in range(50):
        noisy = Observation(
            obs.aspect,
            [
                Hand(h.landmarks + rng.normal(0, 0.003, h.landmarks.shape).astype(np.float32))
                for h in obs.hands
            ],
            obs.face,
            expression=synthetic.noisy_expression(obs.expression, rng),
        )
        hits += classifier.classify(noisy).gesture == expected
    assert hits >= 45


def test_roundtrip_json() -> None:
    _, obs = synthetic.scenarios()["palms_together"]
    back = Observation.from_json(json.loads(json.dumps(obs.to_json())))
    assert len(back.hands) == 2 and back.face is not None
    np.testing.assert_allclose(back.hands[0].landmarks, obs.hands[0].landmarks, atol=1e-5)


def _two_open_palms_together() -> Observation:
    """Coincide a la vez con palms_together y open_palm: sirve para probar prioridades."""
    pose = {
        "thumb": THUMB_EXTENDED,
        "fingers": dict.fromkeys(("index", "middle", "ring", "pinky"), (0.0, 0.0, 0.0)),
    }
    return Observation(
        synthetic.ASPECT,
        [
            make_hand(HandPose(**pose, wrist=(0.86, 0.8))),  # type: ignore[arg-type]
            make_hand(HandPose(**pose, mirror=True, wrist=(0.94, 0.8))),
        ],  # type: ignore[arg-type]
        synthetic.FACE,
    )


def test_priority_resolves_conflicts() -> None:
    obs = _two_open_palms_together()
    default = GestureClassifier(GesturesConfig()).classify(obs)
    assert set(default.matches) == {"palms_together", "open_palm"}
    assert default.gesture == "palms_together"
    reordered = GesturesConfig(priority=["open_palm", "palms_together"])
    assert GestureClassifier(reordered).classify(obs).gesture == "open_palm"


def test_disabled_gestures_are_ignored() -> None:
    obs = _two_open_palms_together()
    cfg = GesturesConfig(enabled=["open_palm"])
    assert GestureClassifier(cfg).classify(obs).matches == ["open_palm"]


def test_enabled_but_unprioritised_go_last() -> None:
    cfg = GesturesConfig(enabled=["v_sign", "open_palm"], priority=["open_palm"])
    assert GestureClassifier(cfg).order == ["open_palm", "v_sign"]
