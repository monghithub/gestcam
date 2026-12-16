"""Registro de modelos de MediaPipe: nombre de fichero, URL de descarga y SHA-256.

La descarga solo la hace `scripts/fetch_models.py`; en ejecución solo se leen y verifican
los ficheros locales (cero llamadas de red)."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

_BASE = "https://storage.googleapis.com/mediapipe-models"


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    url: str
    sha256: str


MODELS: dict[str, ModelSpec] = {
    "hand_landmarker": ModelSpec(
        "hand_landmarker.task",
        f"{_BASE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    ),
    "face_detector": ModelSpec(
        "blaze_face_short_range.tflite",
        f"{_BASE}/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
    ),
    "face_landmarker": ModelSpec(  # solo para los gestos de cara (guiño, boca, cejas)
        "face_landmarker.task",
        f"{_BASE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    "selfie_segmenter": ModelSpec(
        "selfie_segmenter.tflite",
        f"{_BASE}/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite",
        "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b",
    ),
}

_REPO_MODELS = Path(__file__).resolve().parents[3] / "models"
_USER_MODELS = Path.home() / ".local" / "share" / "gestocam" / "models"


class ModelError(RuntimeError):
    pass


def default_models_dir() -> Path:
    """GESTOCAM_MODELS_DIR, o `models/` del repositorio si existe, o ~/.local/share."""
    env = os.environ.get("GESTOCAM_MODELS_DIR")
    if env:
        return Path(env).expanduser()
    if (_REPO_MODELS.parent / "pyproject.toml").exists():
        return _REPO_MODELS
    return _USER_MODELS


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_path(name: str, models_dir: Path | None = None, verify: bool = True) -> Path:
    """Ruta local de un modelo, comprobando que existe y que su hash es el esperado."""
    spec = MODELS[name]
    path = (models_dir or default_models_dir()) / spec.filename
    if not path.exists():
        raise ModelError(
            f"Falta el modelo {path}. Descárgalo una vez con: uv run scripts/fetch_models.py"
        )
    if verify and sha256_of(path) != spec.sha256:
        raise ModelError(
            f"El hash de {path} no coincide. Bórralo y ejecuta scripts/fetch_models.py"
        )
    return path
