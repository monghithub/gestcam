"""Reproducción de sonidos con `pacat`: a los altavoces y, si el micro virtual está activo,
también al sumidero de mezcla para que se oigan en la reunión. No bloquea: cada sonido se
reproduce en su propio hilo."""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
from collections.abc import Callable

import numpy as np

from gestocam.audio.mixer import MIX_SINK, SinkCache
from gestocam.audio.sounds import RATE, SOUNDS, render
from gestocam.config import AudioConfig

log = logging.getLogger(__name__)


class SoundPlayer:
    def __init__(
        self,
        cfg: AudioConfig,
        mix_available: Callable[[], bool] | None = None,
        runner: Callable[[list[str], bytes], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self._mix = mix_available or SinkCache()
        self._run = runner or _pacat
        self._warned = False

    def targets(self) -> list[str | None]:
        """None = salida predeterminada (altavoces)."""
        out: list[str | None] = []
        if self.cfg.speakers:
            out.append(None)
        if self._mix():
            out.append(MIX_SINK)
        return out

    def play(self, name: str) -> bool:
        """Reproduce un sonido. Devuelve si se ha lanzado."""
        if not self.cfg.enabled or name not in SOUNDS:
            return False
        if self._run is _pacat and shutil.which("pacat") is None:
            if not self._warned:
                log.warning("Falta pacat (pulseaudio-utils): no se reproducirán sonidos")
                self._warned = True
            return False
        targets = self.targets()
        if not targets:
            return False
        pcm = (np.clip(render(name) * self.cfg.volume, -1, 1)).astype("<f4").tobytes()
        for device in targets:
            cmd = [
                "pacat", "--playback", "--raw", "--format=float32le", f"--rate={RATE}",
                "--channels=1", "--client-name=GestoCam", f"--stream-name={name}",
            ]  # fmt: skip
            if device is not None:
                cmd.append(f"--device={device}")
            threading.Thread(target=self._run, args=(cmd, pcm), daemon=True).start()
        return True

    def play_for_effect(self, effect: str) -> bool:
        sound = self.cfg.effect_sounds.get(effect)
        return self.play(sound) if sound else False


def _pacat(cmd: list[str], pcm: bytes) -> None:
    try:
        subprocess.run(cmd, input=pcm, capture_output=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.warning("No se pudo reproducir el sonido: %s", exc)
