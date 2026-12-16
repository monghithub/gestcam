"""Atajos globales: detección de teclados y lectura de eventos (con un FIFO como teclado)."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

from gestocam.keyboard import EV_KEY, EVENT, InputDevice, KeyListener, list_keyboards

PROC = """I: Bus=0019 Vendor=0000 Product=0001 Version=0000
N: Name="Power Button"
H: Handlers=kbd event1
B: EV=3
B: KEY=10000000000000 0

I: Bus=0011 Vendor=0001 Product=0001 Version=ab41
N: Name="AT Translated Set 2 keyboard"
H: Handlers=sysrq kbd event2 leds
B: EV=120013
B: KEY=402000000 3803078f800d001 feffffdfffefffff fffffffffffffffe

I: Bus=0003 Vendor=046d Product=c534 Version=0111
N: Name="Logitech USB Receiver Mouse"
H: Handlers=mouse0 event7
B: EV=17
B: KEY=ffff0000 0 0 0 0
"""


def test_list_keyboards_from_proc() -> None:
    kbs = list_keyboards(PROC)
    assert [k.name for k in kbs] == ["AT Translated Set 2 keyboard"]
    assert kbs[0].path == "/dev/input/event2" and kbs[0].keypad
    assert list_keyboards("") == []


def _press(code: int, value: int = 1) -> bytes:
    return EVENT.pack(0, 0, EV_KEY, code, value)


def test_listener_reads_key_presses(tmp_path: Path) -> None:
    fifo = tmp_path / "kbd"
    os.mkfifo(fifo)
    got: list[str] = []
    dev = InputDevice("Teclado de prueba", str(fifo), 100, True)
    listener = KeyListener([dev], got.append)
    # el lado de escritura debe existir para que la lectura no bloquee ni vea EOF
    writer_ready = threading.Event()
    fds: list[int] = []

    def open_writer() -> None:
        fds.append(os.open(fifo, os.O_WRONLY))
        writer_ready.set()

    threading.Thread(target=open_writer, daemon=True).start()
    listener.start()
    assert writer_ready.wait(2)
    # KP1 pulsada, soltada (value 0), repetición (2), tecla desconocida y otro tipo de evento
    os.write(fds[0], _press(79) + _press(79, 0) + _press(79, 2) + _press(999) + _press(80))
    os.write(fds[0], EVENT.pack(0, 0, 2, 0, 5))  # EV_REL: se ignora
    end = time.monotonic() + 2
    while len(got) < 2 and time.monotonic() < end:
        time.sleep(0.01)
    assert got == ["KP1", "KP2"]
    assert listener.active and listener.last_key is not None and listener.last_key[0] == "KP2"
    listener.stop()
    os.close(fds[0])
    assert not listener.active


def test_listener_errors() -> None:
    dev = InputDevice("Nadie", "/dev/input/no-existe", 100, False)
    with pytest.raises(PermissionError, match="Nadie"):
        KeyListener([dev], print).start()
    with pytest.raises(ValueError):
        KeyListener([dev, dev], print, grab=True)
