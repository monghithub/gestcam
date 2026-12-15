"""Configuración de GestoCam: YAML validado con Pydantic."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

CONFIG_DIR = Path.home() / ".config" / "gestocam"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "config.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CameraConfig(_Strict):
    """Webcam de entrada."""

    device: int | str = Field(0, description="Índice (0) o ruta (/dev/video0) de la webcam.")
    width: int = Field(1280, gt=0)
    height: int = Field(720, gt=0)
    fps: int = Field(30, gt=0, le=120)
    mjpg: bool = Field(True, description="Pedir MJPG a la webcam si lo soporta.")


class OutputConfig(_Strict):
    """Cámara virtual de salida (v4l2loopback)."""

    device: str = "/dev/video10"
    width: int = Field(1280, gt=0)
    height: int = Field(720, gt=0)
    fps: int = Field(30, gt=0, le=120)
    pixel_format: Literal["yu12", "yuyv"] = Field(
        "yu12", description="Formato publicado: yu12 (I420) o yuyv."
    )
    mirror: bool = Field(False, description="Voltear horizontalmente la salida.")


class StatsConfig(_Strict):
    interval_s: float = Field(2.0, gt=0, description="Cada cuánto se registran estadísticas.")


class AppConfig(_Strict):
    camera: CameraConfig = Field(default_factory=CameraConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    stats: StatsConfig = Field(default_factory=StatsConfig)


def load_config(path: Path | None = None) -> AppConfig:
    """Carga la configuración. Si no se indica ruta y no existe el fichero, usa los valores
    por defecto. Si se indica una ruta que no existe, es un error."""
    if path is None:
        path = DEFAULT_CONFIG_PATH
        if not path.exists():
            return AppConfig()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: la raíz del YAML debe ser un mapa")
    return AppConfig.model_validate(data)
