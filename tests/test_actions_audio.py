"""Acciones sin gesto, sonidos, reproductor, micro virtual (simulado) y capturas."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from gestocam.actions import (
    KEY_CODES,
    KEY_NAMES,
    PREVIEW_KEYS,
    Action,
    parse_action,
    validate_bindings,
    validate_sounds,
)
from gestocam.audio import mixer
from gestocam.audio.player import SoundPlayer
from gestocam.audio.sounds import RATE, SOUNDS, render
from gestocam.config import DEFAULT_EFFECT_SOUNDS, DEFAULT_KEY_BINDINGS, AppConfig, AudioConfig
from gestocam.effects import REGISTRY
from gestocam.effects.manager import EffectManager, Presence
from gestocam.engine import VisionProcessor
from gestocam.frame import Frame
from gestocam.screenshot import ScreenshotSaver, save_screenshot, target_dir

from .test_engine import FakeInference

# --- acciones -----------------------------------------------------------------------------


def test_parse_actions() -> None:
    assert parse_action("stardust") == Action("effect", "stardust")
    assert parse_action(" sound:ding ") == Action("sound", "ding")
    assert parse_action("screenshot").kind == "screenshot"
    assert parse_action("return").text == "return"
    assert Action("sound", "ding").text == "sound:ding"
    for bad in ("nope", "sound:nope", ""):
        with pytest.raises(ValueError):
            parse_action(bad)


def test_default_bindings_and_sounds_are_valid() -> None:
    validate_bindings(DEFAULT_KEY_BINDINGS)
    validate_sounds(DEFAULT_EFFECT_SOUNDS)
    assert set(DEFAULT_EFFECT_SOUNDS) == set(REGISTRY)  # todos los efectos suenan
    with pytest.raises(ValueError, match="Tecla desconocida"):
        validate_bindings({"KP99": "stardust"})
    with pytest.raises(ValueError, match="KP1"):
        validate_bindings({"KP1": "nope"})
    with pytest.raises(ValueError):
        validate_sounds({"nope": "ding"})
    with pytest.raises(ValueError):
        validate_sounds({"stardust": "nope"})


def test_key_tables() -> None:
    assert KEY_CODES["KP1"] == 79 and KEY_NAMES[79] == "KP1"
    assert KEY_CODES["F13"] == 183 and KEY_CODES["F24"] == 194
    assert KEY_CODES["A"] == 30 and KEY_CODES["0"] == 11
    assert len(KEY_NAMES) == len(KEY_CODES)  # sin códigos repetidos
    assert PREVIEW_KEYS[ord("5")] == "KP5" and PREVIEW_KEYS[13] == "KPENTER"


# --- sonidos ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(SOUNDS))
def test_sounds_render(name: str) -> None:
    a = render(name)
    assert a.dtype == np.float32 and a.ndim == 1
    assert 0.2 * RATE < len(a) < 4 * RATE
    assert np.isfinite(a).all()
    assert 0.5 < float(np.abs(a).max()) <= 0.91
    assert abs(float(a[-1])) < 0.05  # sin chasquido al final


def test_player_targets_and_commands() -> None:
    calls: list[tuple[list[str], bytes]] = []
    mix = [False]
    player = SoundPlayer(
        AudioConfig(volume=0.5),
        mix_available=lambda: mix[0],
        runner=lambda cmd, pcm: calls.append((cmd, pcm)),
    )
    assert player.targets() == [None]
    mix[0] = True
    assert player.targets() == [None, mixer.MIX_SINK]
    assert player.play("ding")
    _wait(lambda: len(calls) == 2)
    devices = sorted(next((a for a in c if a.startswith("--device")), "") for c, _ in calls)
    assert devices == ["", f"--device={mixer.MIX_SINK}"]
    pcm = np.frombuffer(calls[0][1], "<f4")
    assert len(pcm) == len(render("ding")) and float(np.abs(pcm).max()) <= 0.46
    assert not player.play("nope")
    assert player.play_for_effect("stardust")
    assert not player.play_for_effect("unknown")
    player.cfg = AudioConfig(enabled=False)
    assert not player.play("ding")
    player.cfg = AudioConfig(speakers=False)
    mix[0] = False
    assert not player.play("ding")  # sin destino


def _wait(cond, timeout: float = 5.0) -> None:  # type: ignore[no-untyped-def]
    import time

    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.01)
    assert cond()


# --- micro virtual (pactl simulado) ----------------------------------------------------------


class FakePactl:
    def __init__(self) -> None:
        self.modules: dict[str, str] = {}
        self.next = 100
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, *args: str, timeout: float = 5.0) -> str:
        self.calls.append(args)
        if args[:1] == ("info",):
            return "Server Name: PulseAudio\nDefault Source: alsa_input.mic\n"
        if args == ("list", "short", "modules"):
            return "".join(f"{i}\t{a.split()[0]}\t{a}\n" for i, a in self.modules.items())
        if args == ("list", "short", "sinks"):
            on = any(f"sink_name={mixer.MIX_SINK}" in a for a in self.modules.values())
            return f"5\t{mixer.MIX_SINK}\tmodule-null-sink.c\n" if on else ""
        if args[0] == "load-module":
            self.next += 1
            self.modules[str(self.next)] = " ".join(args[1:])
            return f"{self.next}\n"
        if args[0] == "unload-module":
            self.modules.pop(args[1], None)
            return ""
        if args[:3] == ("--format=json", "list", "sources"):
            return (
                '[{"name": "alsa_input.mic", "description": "(null)",'
                ' "properties": {"device.description": "Micrófono"}},'
                ' {"name": "x.monitor", "description": "Monitor"}]'
            )
        raise AssertionError(args)


def test_virtual_mic_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakePactl()
    monkeypatch.setattr(mixer, "_pactl", fake)
    assert mixer.status()["active"] is False
    assert mixer.start() == "alsa_input.mic"
    st = mixer.status()
    assert st["active"] and st["mic"] == "alsa_input.mic"
    assert len(fake.modules) == 3
    mixer.start("otro_mic")  # recrea sin duplicar
    assert len(fake.modules) == 3 and mixer.status()["mic"] == "otro_mic"
    assert mixer.list_sources() == [mixer.Source("alsa_input.mic", "Micrófono")]
    assert mixer.stop() and not fake.modules and not mixer.stop()
    with pytest.raises(mixer.AudioError):
        mixer.start(mixer.MIC_SOURCE)  # nunca se mezcla consigo mismo


def test_sink_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    n = [0]

    def exists(name: str = mixer.MIX_SINK) -> bool:
        n[0] += 1
        return True

    monkeypatch.setattr(mixer, "sink_exists", exists)
    cache = mixer.SinkCache(ttl=60)
    assert cache() and cache() and n[0] == 1


# --- disparo sin gesto ----------------------------------------------------------------------


def test_manager_trigger_toggles_and_reacts() -> None:
    started: list[str] = []
    cfg = AppConfig().effects
    m = EffectManager(cfg, (160, 90), on_start=lambda name, _d: started.append(name))
    assert m.trigger("confetti") and m.state is Presence.PRESENTE and len(m.reactions) == 1
    assert m.trigger("scanner") and m.state is Presence.DESAPARECIENDO
    assert not m.trigger("glitch")  # en plena transición
    m.state = Presence.AUSENTE
    assert m.on_gesture("palms_together")  # desapareció con tecla: vale cualquier gesto
    assert m.state is Presence.APARECIENDO
    m.state = Presence.AUSENTE
    assert m.request_return() and not m.request_return()
    assert started[:2] == ["confetti", "scanner"]
    with pytest.raises(ValueError):
        m.trigger("nope")


class FakeSounds:
    def __init__(self) -> None:
        self.played: list[str] = []

    def play(self, name: str) -> bool:
        self.played.append(name)
        return True

    def play_for_effect(self, effect: str) -> bool:
        self.played.append("effect:" + effect)
        return True


def test_processor_applies_actions(tmp_path: Path) -> None:
    from gestocam.live_status import StatusWriter, read_status

    cfg = AppConfig()
    cfg.output.width, cfg.output.height = 160, 90
    cfg.background.saved_plate = tmp_path / "none.png"
    sounds = FakeSounds()
    status = tmp_path / "s.json"
    from gestocam.vision.types import Observation

    proc = VisionProcessor(
        cfg,
        FakeInference(Observation(16 / 9)),
        status=StatusWriter(status, interval_s=0),
        sounds=sounds,  # type: ignore[arg-type]
    )
    img = np.zeros((90, 160, 3), np.uint8)
    for action in ("lightning", "sound:ding", "background", "glitch", "return"):
        proc.request_action(parse_action(action))
    proc.process(Frame(img, 0, 0.0))
    assert sounds.played == ["effect:lightning", "ding", "effect:glitch"]
    assert proc.background.capture is not None
    assert proc.effects.state is Presence.DESAPARECIENDO
    data = read_status(status)
    assert data is not None
    events = {e["gesture"]: e["action"] for e in data["events"]}
    assert events["sound:ding"] == "hecho" and events["return"] is None
    assert events["glitch"] == "desaparece (glitch)" and data["events"][0]["source"] == "action"


# --- capturas -----------------------------------------------------------------------------


def test_save_screenshot(tmp_path: Path) -> None:
    from gestocam.config import ScreenshotConfig

    cfg = ScreenshotConfig(dir=tmp_path / "shots")
    out = np.full((40, 60, 3), 200, np.uint8)
    cam = np.zeros((40, 60, 3), np.uint8)
    paths = save_screenshot(cfg, out, cam, now=0.0)
    assert [p.name.split("-")[-1] for p in paths] == ["emitida.png", "webcam.png"]
    assert cv2.imread(str(paths[0]))[0, 0, 0] == 200
    only = save_screenshot(ScreenshotConfig(dir=tmp_path, webcam=False), out, cam, now=1.0)
    assert len(only) == 1
    assert target_dir(ScreenshotConfig()).name == "GestoCam"
    saver = ScreenshotSaver(cfg)
    saver(out, cam)
    _wait(lambda: len(saver.last) == 2)


@pytest.mark.parametrize("view", ["freeze", "plate", "live"])
def test_absent_view(view: str) -> None:
    """Ausente: con freeze no se ve nada de lo que pase delante; con plate, el fondo."""
    from gestocam.background import Masks

    cfg = AppConfig().effects
    cfg.params = {"instant_transmission": {"absent_view": view}}
    m = EffectManager(cfg, (160, 90))
    person = np.zeros((90, 160), np.float32)
    person[20:80, 60:100] = 1
    plate = np.full((90, 160, 3), 50, np.uint8)
    masks = Masks(person, person, plate, (60, 20, 100, 80))
    m.trigger("instant_transmission")
    frame = np.full((90, 160, 3), 200, np.uint8)
    while m.state is not Presence.AUSENTE:
        m.render(0.1, frame, masks, None)
    moved = np.full((90, 160, 3), 120, np.uint8)  # la persona se mueve: todo cambia
    out = m.render(0.1, moved, masks, None)
    if view == "freeze":
        assert int(out[5, 5, 0]) == 200 and int(out[50, 80, 0]) == 50
    elif view == "plate":
        assert (out == 50).all()
    else:
        assert int(out[5, 5, 0]) == 120 and int(out[50, 80, 0]) == 50
    m.request_return()
    assert m._still is None


def test_instant_transmission_freezes_by_default() -> None:
    assert REGISTRY["instant_transmission"].Params().absent_view == "freeze"
    assert REGISTRY["instant_transmission_flicker"].Params().absent_view == "freeze"
    assert REGISTRY["stardust"].Params().absent_view == "live"
