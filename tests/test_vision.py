import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from gestocam.config import VisionConfig
from gestocam.vision import models
from gestocam.vision.inference import inference_size
from gestocam.vision.models import ModelError, ModelSpec, default_models_dir, model_path

REPO = Path(__file__).parent.parent


def test_inference_size() -> None:
    assert inference_size(1280, 720, 480) == (852, 480)
    assert inference_size(640, 360, 480) == (640, 360)  # no se amplía


def test_models_dir_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GESTOCAM_MODELS_DIR", str(tmp_path))
    assert default_models_dir() == tmp_path
    monkeypatch.delenv("GESTOCAM_MODELS_DIR")
    assert default_models_dir() == REPO / "models"


def test_model_path_missing_and_bad_hash(tmp_path: Path) -> None:
    with pytest.raises(ModelError, match="fetch_models"):
        model_path("face_detector", tmp_path)
    (tmp_path / models.MODELS["face_detector"].filename).write_bytes(b"corrupto")
    with pytest.raises(ModelError, match="hash"):
        model_path("face_detector", tmp_path)
    assert model_path("face_detector", tmp_path, verify=False).exists()


def _load_fetch_script():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("fetch_models", REPO / "scripts/fetch_models.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fetch_script_verifies_hashes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "src"
    src.mkdir()
    good, bad = src / "good.bin", src / "bad.bin"
    good.write_bytes(b"modelo bueno")
    bad.write_bytes(b"modelo manipulado")
    fake = {
        "good": ModelSpec("good.bin", good.as_uri(), hashlib.sha256(b"modelo bueno").hexdigest()),
        "bad": ModelSpec("bad.bin", bad.as_uri(), "0" * 64),
    }
    fetch = _load_fetch_script()
    monkeypatch.setattr(fetch, "MODELS", fake)
    out = tmp_path / "out"
    assert fetch.fetch(out) == 1
    assert (out / "good.bin").read_bytes() == b"modelo bueno"
    assert not (out / "bad.bin").exists()
    assert list(out.iterdir()) == [out / "good.bin"]  # sin temporales
    assert fetch.fetch(out) == 1  # el bueno ya está y no se vuelve a bajar


def _models_available() -> bool:
    try:
        for name in models.MODELS:
            model_path(name)
    except ModelError:
        return False
    return True


@pytest.mark.skipif(not _models_available(), reason="modelos no descargados")
def test_real_inference_on_blank_frame() -> None:
    from gestocam.vision.inference import VisionInference

    inf = VisionInference(VisionConfig(face_every=1))
    timings: dict[str, float] = {}
    obs = inf.run(np.zeros((720, 1280, 3), dtype=np.uint8), 1.0, timings)
    obs2 = inf.run(np.zeros((720, 1280, 3), dtype=np.uint8), 1.0, timings)  # misma marca
    inf.close()
    assert obs.hands == [] and obs.face is None and obs2.hands == []
    assert obs.aspect == pytest.approx(16 / 9)
    assert {"prep", "hands", "face"} <= timings.keys()


def test_adaptive_resolution_degrades_and_recovers() -> None:
    from gestocam.config import PerformanceConfig
    from gestocam.vision.inference import AdaptiveResolution

    ar = AdaptiveResolution(480, PerformanceConfig(budget_ms=30))
    assert (ar.height, ar.hands_every) == (480, 1)
    for _ in range(200):  # 2 s por escalón a 40 ms: baja hasta el último recurso
        ar.report(40.0, 0.033)
    assert ar.height == 256 and ar.hands_every == 2
    for _ in range(1000):
        ar.report(5.0, 0.033)
    assert ar.height == 480 and ar.hands_every == 1
    off = AdaptiveResolution(480, PerformanceConfig(adaptive=False))
    for _ in range(200):
        off.report(100.0, 0.033)
    assert off.height == 480
    custom = AdaptiveResolution(300, PerformanceConfig())
    assert custom.steps == [300, 256]  # nunca por encima de la altura configurada
