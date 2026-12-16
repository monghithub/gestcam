"""Consola web: API, validación, protecciones y gestión del proceso de emisión."""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from gestocam.config import AppConfig, OutputConfig
from gestocam.console.server import (
    ConsoleApp,
    Runner,
    RunOptions,
    effect_info,
    make_handler,
    meta,
    save_config,
    validate_config,
)
from gestocam.engine import VisionProcessor
from gestocam.frame import Frame
from gestocam.live_status import StatusWriter, read_status

from . import synthetic
from .test_engine import FakeInference


@pytest.fixture
def console(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, ConsoleApp]]:
    from gestocam.audio import mixer

    from .test_actions_audio import FakePactl

    monkeypatch.setattr(mixer, "_pactl", FakePactl())  # nunca tocar el audio real
    cfg_path = tmp_path / "config.yaml"
    app = ConsoleApp(cfg_path, Runner(cfg_path, tmp_path / "status.json"))
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app, 0))
    port = server.server_address[1]
    server.RequestHandlerClass = make_handler(app, port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}", app
    app.runner.stop()
    app.close()
    server.shutdown()
    server.server_close()


def call(
    url: str, method: str = "GET", body: Any = None, headers: dict[str, str] | None = None
) -> tuple[int, Any]:
    h = {"X-GestoCam": "1", "Content-Type": "application/json"} if method != "GET" else {}
    h.update(headers or {})
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = r.read()
            ctype = r.headers.get("Content-Type", "")
            return r.status, json.loads(raw) if "json" in ctype else raw.decode()
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_page_and_meta(console: tuple[str, ConsoleApp]) -> None:
    base, _ = console
    status, page = call(base + "/")
    assert status == 200 and "GestoCam" in page and "<script>" in page
    assert "http" not in page.split("<script>")[1].replace("http://", "")  # sin recursos externos
    _, m = call(base + "/api/meta")
    assert {g["name"] for g in m["gestures"]} >= {"v_sign", "palms_together"}
    kinds = {e["name"]: e["kind"] for e in m["effects"]}
    assert kinds["kawarimi"] == "vanish" and kinds["confetti"] == "reaction"


def test_effect_labels_come_from_docstrings() -> None:
    assert effect_info("stardust")["label"] == "Polvo de estrellas"
    assert effect_info("hearts")["label"] == "Corazones"
    assert "duration_s" in effect_info("cloak")["params"]["properties"]
    assert meta()["defaults"] == AppConfig().model_dump(mode="json")


def test_config_roundtrip(console: tuple[str, ConsoleApp]) -> None:
    base, app = console
    _, cfg = call(base + "/api/config")
    assert cfg == AppConfig().model_dump(mode="json")  # sin fichero: valores por defecto
    del cfg["effects"]["vanish"]["v_sign"]
    cfg["effects"]["reactions"]["v_sign"] = "confetti"
    cfg["effects"]["params"] = {"kawarimi": {"substitute": "none"}}
    status, res = call(base + "/api/config", "PUT", cfg)
    assert status == 200, res
    saved = yaml.safe_load(app.config_path.read_text())
    assert saved["effects"]["reactions"]["v_sign"] == "confetti"
    _, again = call(base + "/api/config")
    assert again == cfg


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"effects": {"vanish": {"v_sign": "hearts"}}}, "no es un efecto de desaparición"),
        ({"effects": {"reactions": {"v_sign": "nope"}}}, "desconocido"),
        ({"effects": {"params": {"stardust": {"bogus": 1}}}}, "bogus"),
        ({"effects": {"params": {"nope": {}}}}, "desconocido"),
        ({"gestures": {"cooldown_s": -1}}, "cooldown_s"),
    ],
)
def test_invalid_config_rejected(
    console: tuple[str, ConsoleApp], body: dict[str, Any], message: str
) -> None:
    base, app = console
    status, res = call(base + "/api/config", "PUT", body)
    assert status in (409, 422)
    assert message in json.dumps(res, ensure_ascii=False)
    assert not app.config_path.exists()


def test_save_keeps_backup_of_original(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("# mis comentarios\ngestures: {cooldown_s: 3}\n")
    save_config(validate_config({"gestures": {"cooldown_s": 1}}), path)
    save_config(validate_config({"gestures": {"cooldown_s": 2}}), path)
    assert "mis comentarios" in (tmp_path / "config.yaml.bak").read_text()
    assert yaml.safe_load(path.read_text())["gestures"]["cooldown_s"] == 2


def test_mutations_need_header_and_local_host(console: tuple[str, ConsoleApp]) -> None:
    base, _ = console
    status, _ = call(base + "/api/stop", "POST", {}, headers={"X-GestoCam": ""})
    assert status == 403
    status, _ = call(base + "/api/meta", headers={"Host": "evil.example:80"})
    assert status == 403
    status, _ = call(base + "/api/nope")
    assert status == 404


def test_run_options_to_args() -> None:
    args = RunOptions(input="~/v.mp4", loop=True, dry_run=True, preview=False).args()
    assert "--dry-run" in args and "--no-preview" in args and "--loop" in args
    assert str(Path("~/v.mp4").expanduser()) in args
    assert "--loop" not in RunOptions(loop=True).args()  # bucle solo con vídeo
    with pytest.raises(ValueError):
        RunOptions.model_validate({"rm": True})


def _video(path: Path) -> Path:
    import cv2

    w = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 30.0, (320, 180))
    for i in range(300):
        w.write(np.full((180, 320, 3), i % 256, dtype=np.uint8))
    w.release()
    return path


def _wait(cond: Any, timeout: float = 20.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.1)
    return False


def test_start_and_stop_run(console: tuple[str, ConsoleApp], tmp_path: Path) -> None:
    base, _ = console
    video = _video(tmp_path / "v.avi")
    opts = {"preview": False, "dry_run": True, "vision": False, "input": str(video), "loop": True}
    status, snap = call(base + "/api/run", "POST", opts)
    assert status == 200 and snap["running"] and snap["mode"] == "run"
    status, res = call(base + "/api/run", "POST", opts)
    assert status == 409 and "en marcha" in res["error"]
    status, res = call(base + "/api/capture-bg", "POST", {})
    assert status == 409 and "no-vision" in res["error"]
    # esperar a que la emisión esté de verdad en marcha (registra estadísticas cada 2 s)
    assert _wait(
        lambda: any("FPS[" in line["text"] for line in call(base + "/api/logs")[1]["lines"])
    )
    status, res = call(base + "/api/stop", "POST", {})
    assert status == 200 and res["stopped"]
    _, st = call(base + "/api/status")
    assert not st["process"]["running"] and st["process"]["exit_code"] == 0
    logs = call(base + "/api/logs")[1]["lines"]
    assert any("Cerrado limpio" in line["text"] for line in logs)
    assert call(base + f"/api/logs?after={logs[-1]['seq']}")[1]["lines"] == []
    assert call(base + "/api/stop", "POST", {})[1] == {"stopped": False}


def test_runner_kills_unresponsive_child(tmp_path: Path) -> None:
    runner = Runner(tmp_path / "c.yaml", tmp_path / "s.json")
    code = (
        "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); "
        "print('ok', flush=True); time.sleep(60)"
    )
    runner._spawn("run", [sys.executable, "-c", code], {})
    assert _wait(lambda: any("ok" in line["text"] for line in runner.logs()["lines"]))
    t0 = time.monotonic()
    assert runner.stop(timeout=0.3)
    assert time.monotonic() - t0 < 6 and not runner.running


def test_status_writer_atomic_and_throttled(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    w = StatusWriter(path, interval_s=10)
    assert w.frame(presence="presente")
    assert not w.frame(presence="ausente")  # dentro del intervalo no reescribe
    w.event("v_sign", "desaparece (stardust)")
    assert w.frame(presence="ausente")  # un evento fuerza la escritura
    data = read_status(path)
    assert data is not None and data["presence"] == "ausente"
    assert data["events"][0]["gesture"] == "v_sign"
    assert read_status(path, max_age_s=-1) is None  # caducado
    assert read_status(tmp_path / "no.json") is None


def test_vision_processor_publishes_status(tmp_path: Path) -> None:
    _, obs = synthetic.scenarios()["v_sign_chest"]
    cfg = AppConfig(output=OutputConfig(width=320, height=180))
    cfg.background.saved_plate = tmp_path / "none.png"
    path = tmp_path / "status.json"
    proc = VisionProcessor(cfg, FakeInference(obs), status=StatusWriter(path, interval_s=0))
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    for i in range(40):
        proc.process(Frame(img, i, i / 30))
    data = read_status(path)
    assert data is not None
    assert data["presence"] in ("desapareciendo", "ausente")
    assert data["effect"] == "stardust" and data["face"] is True
    assert data["events"][0] == {**data["events"][0], "gesture": "v_sign"}
    assert data["events"][0]["action"] == "desaparece (stardust)"
    assert "v_sign" in data["watched"]


def test_actions_endpoint(console: tuple[str, ConsoleApp], monkeypatch: pytest.MonkeyPatch) -> None:
    base, app = console
    played: list[str] = []
    monkeypatch.setattr(app.player, "play", lambda name: played.append(name) or True)
    status, res = call(base + "/api/action", "POST", {"action": "sound:ding"})
    assert status == 200 and res["result"] == "hecho" and played == ["ding"]
    status, res = call(base + "/api/action", "POST", {"action": "stardust"})
    assert status == 409 and "no está en marcha" in res["error"]
    status, res = call(base + "/api/action", "POST", {"action": "nope"})
    assert status == 409 and "desconocida" in res["error"]
    _, st = call(base + "/api/status")
    assert [r["action"] for r in st["recent"]] == ["stardust", "sound:ding"]
    sent: list[str] = []
    monkeypatch.setattr(app.runner, "send", sent.append)
    app.cfg.keys.bindings = {"KP5": "glitch"}
    app.on_key("KP5")
    app.on_key("KP9")  # sin asignar: nada
    assert sent == ["glitch"]


def test_mic_endpoint_and_devices(console: tuple[str, ConsoleApp]) -> None:
    base, _ = console
    _, st = call(base + "/api/status")
    assert st["audio"]["available"] and not st["audio"]["active"]
    status, res = call(base + "/api/mic", "POST", {"active": True})
    assert status == 200 and res["active"] and res["mic"] == "alsa_input.mic"
    status, res = call(base + "/api/mic", "POST", {"active": False})
    assert status == 200 and not res["active"]
    _, dev = call(base + "/api/devices")
    assert dev["sources"] == [{"name": "alsa_input.mic", "label": "Micrófono"}]
    assert isinstance(dev["keyboards"], list)


def test_keys_config_applied(
    console: tuple[str, ConsoleApp], monkeypatch: pytest.MonkeyPatch
) -> None:
    base, app = console
    from gestocam.console import server

    monkeypatch.setattr(server, "list_keyboards", lambda: [])
    _, cfg = call(base + "/api/config")
    cfg["keys"]["mode"] = "global"
    cfg["keys"]["device"] = "Teclado dedicado"
    status, _ = call(base + "/api/config", "PUT", cfg)
    assert status == 200
    _, st = call(base + "/api/status")
    assert not st["keyboard"]["active"] and "no está conectado" in st["keyboard"]["error"].lower()
    cfg["keys"]["device"] = None
    cfg["keys"]["grab"] = True
    status, res = call(base + "/api/config", "PUT", cfg)
    assert status == 409 and "teclado concreto" in res["error"]
    cfg["keys"]["grab"] = False
    cfg["keys"]["bindings"] = {"KP1": "sound:nope"}
    status, res = call(base + "/api/config", "PUT", cfg)
    assert status == 409 and "nope" in res["error"]
    cfg["keys"]["bindings"] = {"KP1": "stardust"}
    call(base + "/api/config", "PUT", cfg)
    assert app.key_error and "setup_keyboard_access" in app.key_error  # sin teclados legibles


def test_meta_lists_actions() -> None:
    m = meta()
    assert {"ding", "scan"} <= {x["name"] for x in m["sounds"]}
    assert {"screenshot", "return", "background"} == {x["name"] for x in m["special_actions"]}
    assert "KP1" in m["keys"] and "F13" in m["keys"]
    assert any(g["face"] for g in m["gestures"]) and len(m["gestures"]) == 18


def test_run_receives_actions_and_screenshots(
    console: tuple[str, ConsoleApp], tmp_path: Path
) -> None:
    base, _ = console
    _, cfg = call(base + "/api/config")
    cfg["screenshots"]["dir"] = str(tmp_path / "shots")
    call(base + "/api/config", "PUT", cfg)
    opts = {
        "preview": False,
        "dry_run": True,
        "vision": False,
        "loop": True,
        "input": str(_video(tmp_path / "v.avi")),
    }
    assert call(base + "/api/run", "POST", opts)[0] == 200
    assert _wait(
        lambda: any("FPS[" in line["text"] for line in call(base + "/api/logs")[1]["lines"])
    )
    assert call(base + "/api/action", "POST", {"action": "screenshot"})[0] == 200
    assert _wait(lambda: len(list((tmp_path / "shots").glob("*.png"))) == 2)
    call(base + "/api/action", "POST", {"action": "stardust"})  # sin visión: aviso, no fallo
    assert _wait(
        lambda: any(
            "no disponible sin detección" in line["text"]
            for line in call(base + "/api/logs")[1]["lines"]
        )
    )
    assert call(base + "/api/stop", "POST", {})[1]["stopped"]
