"""Capturas de pantalla: lo emitido (con efectos) y la imagen original de la webcam.

Solo se escriben en disco cuando el usuario las pide (botón, tecla o atajo)."""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from functools import cache
from pathlib import Path

import cv2

from gestocam.config import ScreenshotConfig
from gestocam.frame import Image

log = logging.getLogger(__name__)


@cache
def pictures_dir() -> Path:
    """Carpeta de imágenes del usuario (XDG: ~/Imágenes en español), o ~/Pictures."""
    if shutil.which("xdg-user-dir"):
        try:
            out = subprocess.run(
                ["xdg-user-dir", "PICTURES"], capture_output=True, text=True, timeout=2, check=False
            ).stdout.strip()
            if out and Path(out) != Path.home():
                return Path(out)
        except (OSError, subprocess.TimeoutExpired):
            pass
    return Path.home() / "Pictures"


def target_dir(cfg: ScreenshotConfig) -> Path:
    return (cfg.dir.expanduser() if cfg.dir else pictures_dir() / "GestoCam").resolve()


def save_screenshot(
    cfg: ScreenshotConfig, output: Image | None, webcam: Image | None, now: float | None = None
) -> list[Path]:
    """Guarda las imágenes pedidas y devuelve sus rutas."""
    folder = target_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    t = time.time() if now is None else now
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(t)) + f"-{int(t * 1000) % 1000:03d}"
    paths = []
    for kind, img, wanted in (("emitida", output, cfg.output), ("webcam", webcam, cfg.webcam)):
        if wanted and img is not None:
            path = folder / f"gestocam-{stamp}-{kind}.png"
            if not cv2.imwrite(str(path), img):
                raise OSError(f"No se pudo escribir {path}")
            paths.append(path)
    return paths


class ScreenshotSaver:
    """Guarda en segundo plano para no frenar el procesado."""

    def __init__(self, cfg: ScreenshotConfig) -> None:
        self.cfg = cfg
        self.last: list[Path] = []

    def __call__(self, output: Image, webcam: Image) -> None:
        out, cam = output.copy(), webcam.copy()
        threading.Thread(target=self._save, args=(out, cam), daemon=True).start()

    def _save(self, output: Image, webcam: Image) -> None:
        try:
            self.last = save_screenshot(self.cfg, output, webcam)
            log.info("Captura guardada: %s", ", ".join(str(p) for p in self.last))
        except OSError as exc:
            log.error("No se pudo guardar la captura: %s", exc)
