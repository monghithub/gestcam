"""Atajos globales: lee los teclados directamente de /dev/input (evdev), así funcionan
aunque tengas Teams o el navegador en primer plano, también en Wayland.

Leer /dev/input exige permiso (grupo `input`): quien lo tiene puede leer todo lo que se
teclea, por eso es una opción que se activa a propósito. Con `grab`, el teclado elegido
queda reservado: sus pulsaciones no llegan a ninguna otra aplicación (para un teclado
dedicado a GestoCam; nunca se permite con «todos los teclados»).
"""

from __future__ import annotations

import contextlib
import fcntl
import logging
import os
import re
import select
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from gestocam.actions import KEY_NAMES

log = logging.getLogger(__name__)

EV_KEY = 1
EVIOCGRAB = 0x40044590  # _IOW('E', 0x90, int)
EVENT = struct.Struct("llHHi")  # struct input_event: timeval, type, code, value
DEVICES_FILE = Path("/proc/bus/input/devices")


@dataclass(frozen=True, slots=True)
class InputDevice:
    name: str
    path: str
    keys: int  # número de teclas que declara (los teclados de verdad tienen decenas)
    keypad: bool  # tiene teclado numérico

    @property
    def readable(self) -> bool:
        return os.access(self.path, os.R_OK)


def _bits(hexwords: str) -> set[int]:
    """Bitmap de /proc (palabras hexadecimales, la más significativa primero)."""
    words = hexwords.split()
    out = set()
    for i, word in enumerate(reversed(words)):
        value = int(word, 16)
        for b in range(64):
            if value >> b & 1:
                out.add(i * 64 + b)
    return out


def list_keyboards(text: str | None = None) -> list[InputDevice]:
    """Teclados conectados (con al menos 20 teclas), según /proc/bus/input/devices."""
    if text is None:
        try:
            text = DEVICES_FILE.read_text()
        except OSError:
            return []
    found = []
    for block in text.strip().split("\n\n"):
        name = re.search(r'^N: Name="(.*)"$', block, re.M)
        handlers = re.search(r"^H: Handlers=(.*)$", block, re.M)
        keys = re.search(r"^B: KEY=(.*)$", block, re.M)
        if not (name and handlers and keys) or "kbd" not in handlers.group(1):
            continue
        event = re.search(r"\b(event\d+)\b", handlers.group(1))
        codes = _bits(keys.group(1))
        if event is None or len(codes & set(range(1, 128))) < 20:
            continue  # botón de encendido, teclas multimedia sueltas...
        found.append(
            InputDevice(name.group(1), f"/dev/input/{event.group(1)}", len(codes), 79 in codes)
        )
    return found


class KeyListener:
    """Hilo que lee uno o varios teclados y llama a `on_key(nombre)` en cada pulsación."""

    def __init__(
        self,
        devices: list[InputDevice],
        on_key: Callable[[str], None],
        grab: bool = False,
    ) -> None:
        if grab and len(devices) != 1:
            raise ValueError("El uso exclusivo solo se permite con un teclado concreto.")
        self.devices = devices
        self.on_key = on_key
        self.grab = grab
        self.last_key: tuple[str, float] | None = None
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._fds: dict[int, InputDevice] = {}
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        for dev in self.devices:
            try:
                fd = os.open(dev.path, os.O_RDONLY | os.O_NONBLOCK)
            except OSError as exc:
                self.errors.append(f"{dev.name}: {exc.strerror}")
                continue
            if self.grab:
                try:
                    fcntl.ioctl(fd, EVIOCGRAB, 1)
                except OSError as exc:
                    self.errors.append(f"{dev.name}: no se pudo reservar ({exc.strerror})")
            self._fds[fd] = dev
        if not self._fds:
            raise PermissionError("; ".join(self.errors) or "No hay teclados que leer")
        self._thread = threading.Thread(target=self._run, name="keyboard", daemon=True)
        self._thread.start()
        log.info(
            "Atajos globales activos en: %s%s",
            ", ".join(d.name for d in self._fds.values()),
            " (uso exclusivo)" if self.grab else "",
        )

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run(self) -> None:
        while not self._stop.is_set() and self._fds:
            ready, _, _ = select.select(list(self._fds), [], [], 0.25)
            for fd in ready:
                try:
                    data = os.read(fd, EVENT.size * 64)
                except BlockingIOError:
                    continue
                except OSError:
                    log.warning("Teclado desconectado: %s", self._fds[fd].name)
                    self._close(fd)
                    continue
                for off in range(0, len(data) - EVENT.size + 1, EVENT.size):
                    _, _, etype, code, value = EVENT.unpack_from(data, off)
                    if etype == EV_KEY and value == 1 and (name := KEY_NAMES.get(code)):
                        self.last_key = (name, time.time())
                        try:
                            self.on_key(name)
                        except Exception:  # un atajo que falla no debe parar la escucha
                            log.exception("Error al lanzar el atajo %s", name)

    def _close(self, fd: int) -> None:
        if self.grab:
            with contextlib.suppress(OSError):
                fcntl.ioctl(fd, EVIOCGRAB, 0)
        with contextlib.suppress(OSError):
            os.close(fd)
        self._fds.pop(fd, None)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        for fd in list(self._fds):
            self._close(fd)
