"""Micrófono virtual «GestoCam Micro» (PulseAudio o PipeWire con pipewire-pulse).

    micrófono real ──loopback──▶ ┌──────────────┐
                                 │ gestocam_mix │ (sumidero nulo) ──monitor──▶ GestoCam Micro
    sonidos de efectos ────────▶ └──────────────┘

En Teams, Zoom o Meet se elige «GestoCam Micro» como micrófono: llevan tu voz y los
sonidos mezclados. Solo usa `pactl`; los módulos se descargan al desactivarlo.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

MIX_SINK = "gestocam_mix"
MIC_SOURCE = "gestocam_mic"
MIC_LABEL = "GestoCam Micro"
_OURS = (f"sink_name={MIX_SINK}", f"sink={MIX_SINK}", f"source_name={MIC_SOURCE}")


class AudioError(RuntimeError):
    pass


def _pactl(*args: str, timeout: float = 5.0) -> str:
    if shutil.which("pactl") is None:
        raise AudioError("Falta pactl (paquete pulseaudio-utils).")
    try:
        res = subprocess.run(
            ["pactl", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "LC_ALL": "C.UTF-8"},
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioError("pactl no responde") from exc
    if res.returncode != 0:
        raise AudioError(f"pactl {' '.join(args)}: {res.stderr.strip() or res.returncode}")
    return res.stdout


@dataclass(frozen=True, slots=True)
class Source:
    name: str
    description: str


def _describe(d: dict[str, Any]) -> str:
    props = d.get("properties") or {}
    for value in (d.get("description"), props.get("device.description"), props.get("node.nick")):
        if value and value != "(null)":
            return str(value)
    return str(d["name"])


def list_sources() -> list[Source]:
    """Micrófonos reales (sin monitores ni el propio micro virtual)."""
    try:
        data = json.loads(_pactl("--format=json", "list", "sources"))
        items = [(d["name"], _describe(d)) for d in data]
    except (ValueError, KeyError, AudioError):
        items = [
            (line.split("\t")[1], line.split("\t")[1])
            for line in _pactl("list", "short", "sources").splitlines()
            if "\t" in line
        ]
    return [Source(n, d) for n, d in items if not n.endswith(".monitor") and n != MIC_SOURCE]


def default_source() -> str | None:
    for line in _pactl("info").splitlines():
        if line.startswith("Default Source:"):
            return line.split(":", 1)[1].strip() or None
    return None


def _our_modules() -> list[str]:
    ids = []
    for line in _pactl("list", "short", "modules").splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and any(tag in parts[2] for tag in _OURS):
            ids.append(parts[0])
    return ids


def sink_exists(name: str = MIX_SINK) -> bool:
    try:
        return any(
            line.split("\t")[1:2] == [name]
            for line in _pactl("list", "short", "sinks").splitlines()
        )
    except AudioError:
        return False


class SinkCache:
    """¿Existe el sumidero de mezcla? Consultado como mucho cada `ttl` segundos."""

    def __init__(self, ttl: float = 3.0) -> None:
        self.ttl = ttl
        self._value = False
        self._checked = -1e9

    def __call__(self) -> bool:
        now = time.monotonic()
        if now - self._checked > self.ttl:
            self._value, self._checked = sink_exists(), now
        return self._value


def status() -> dict[str, object]:
    try:
        mods = _our_modules()
        active = sink_exists() and bool(mods)
        loop = next(
            (
                line.split("\t")[2]
                for line in _pactl("list", "short", "modules").splitlines()
                if "module-loopback" in line and f"sink={MIX_SINK}" in line
            ),
            "",
        )
        mic = next((a.split("=", 1)[1] for a in loop.split() if a.startswith("source=")), None)
        return {"available": True, "active": active, "mic": mic, "error": None}
    except AudioError as exc:
        return {"available": False, "active": False, "mic": None, "error": str(exc)}


def start(mic: str | None = None, latency_ms: int = 30) -> str:
    """Crea (o recrea) el micro virtual mezclando `mic` (o el predeterminado). Devuelve el
    micrófono real usado."""
    stop()
    real = mic or default_source()
    if not real or real == MIC_SOURCE or real.endswith(".monitor"):
        raise AudioError(
            "Elige el micrófono real que se mezcla (el predeterminado es el propio "
            "GestoCam Micro o un monitor)."
        )
    try:
        _pactl(
            "load-module", "module-null-sink", f"sink_name={MIX_SINK}",
            "sink_properties=device.description=GestoCam-Mezcla",
        )  # fmt: skip
        _pactl(
            "load-module", "module-loopback", f"source={real}", f"sink={MIX_SINK}",
            f"latency_msec={latency_ms}", "source_dont_move=true", "sink_dont_move=true",
        )  # fmt: skip
        _pactl(
            "load-module", "module-remap-source", f"master={MIX_SINK}.monitor",
            f"source_name={MIC_SOURCE}",
            "source_properties=device.description=GestoCam\\ Micro",
        )  # fmt: skip
    except AudioError:
        stop()
        raise
    log.info("Micro virtual «%s» activo (mezcla %s + sonidos)", MIC_LABEL, real)
    return real


def stop() -> bool:
    """Descarga los módulos del micro virtual. Devuelve si había alguno."""
    ids = _our_modules()
    for mod in reversed(ids):
        try:
            _pactl("unload-module", mod)
        except AudioError as exc:
            log.warning("No se pudo descargar el módulo %s: %s", mod, exc)
    if ids:
        log.info("Micro virtual desactivado")
    return bool(ids)
