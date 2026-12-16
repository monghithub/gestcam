import json

import numpy as np

from gestocam.config import AppConfig, OutputConfig
from gestocam.engine import VisionProcessor
from gestocam.frame import Frame, Image
from gestocam.gestures.state_machine import GestureEvent
from gestocam.vision.types import Observation

from . import synthetic


class FakeInference:
    def __init__(self, obs: Observation) -> None:
        self.obs = obs
        self.closed = False

    def run(
        self,
        img: Image,
        t: float,
        timings: dict[str, float] | None = None,
        want_mask: bool = False,
    ) -> Observation:
        if timings is not None:
            timings["hands"] = 0.001
        mask = None
        if want_mask:
            mask = np.zeros(img.shape[:2], dtype=np.float32)
            mask[img.shape[0] // 4 :, img.shape[1] // 3 : 2 * img.shape[1] // 3] = 1.0
        return Observation(self.obs.aspect, self.obs.hands, self.obs.face, t=t, person_mask=mask)

    def segment_last(self, timings: dict[str, float] | None = None) -> np.ndarray | None:
        return None

    def report(self, process_s: float, dt: float) -> None:
        self.reports = getattr(self, "reports", 0) + 1

    def close(self) -> None:
        self.closed = True


def _cfg(mirror: bool = False) -> AppConfig:
    return AppConfig(output=OutputConfig(width=320, height=180, mirror=mirror))


def _run(proc: VisionProcessor, n: int) -> list[Image]:
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    return [proc.process(Frame(img, i, i / 30)) for i in range(n)]


def test_event_fired_and_reported() -> None:
    _, obs = synthetic.scenarios()["v_sign_chest"]
    got: list[GestureEvent] = []
    proc = VisionProcessor(_cfg(), FakeInference(obs), on_event=got.append)
    out = _run(proc, 40)
    assert [e.gesture for e in got] == ["v_sign"]
    assert proc.events == got
    assert out[-1].shape == (180, 320, 3)
    assert not out[0].any()  # sin overlay y antes del gesto, la imagen no se toca


def test_overlay_only_in_preview() -> None:
    """La capa de depuración va a la vista previa; la cámara virtual sale limpia."""
    for mirror in (False, True):
        _, obs = synthetic.scenarios()["thumbs_up"]
        cfg = _cfg(mirror)
        cfg.effects.reactions = {}  # sin efectos: lo único que se dibujaría es la capa
        proc = VisionProcessor(cfg, FakeInference(obs), overlay=True)
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        for i in range(20):
            frame = Frame(img, i, i / 30)
            out = proc.process(frame)
            assert not out.any()  # nada de landmarks ni círculos en la salida
            assert frame.preview is not None and frame.preview.any()
    plain = VisionProcessor(_cfg(), FakeInference(obs))
    frame = Frame(img, 0, 0.0)
    plain.process(frame)
    assert frame.preview is None


def test_close_closes_inference() -> None:
    inf = FakeInference(Observation(1.0))
    VisionProcessor(_cfg(), inf).close()
    assert inf.closed


def test_timings_recorded() -> None:
    proc = VisionProcessor(_cfg(), FakeInference(Observation(1.0)))
    frame = Frame(np.zeros((180, 320, 3), dtype=np.uint8), 0, 0.0)
    proc.process(frame)
    assert {"hands", "gestures"} <= frame.timings.keys()
    json.dumps(frame.timings)


def test_vanish_and_return_end_to_end(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from gestocam.effects.manager import Presence

    _, obs = synthetic.scenarios()["v_sign_chest"]
    cfg = _cfg()
    cfg.background.saved_plate = tmp_path / "none.png"
    cfg.effects.vanish = {"v_sign": "fade"}
    cfg.effects.reactions = {}
    cfg.gestures.cooldown_s = 0.5
    inf = FakeInference(obs)
    proc = VisionProcessor(cfg, inf)
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[90:, 213:426] = (0, 0, 255)  # «persona» roja donde la FakeInference pone la máscara
    states = []
    for i in range(200):
        inf.obs = obs if (i < 60 or i >= 90) else Observation(obs.aspect)  # suelta y repite
        out = proc.process(Frame(img, i, i / 30))
        states.append(proc.effects.state)
        if proc.effects.state is Presence.AUSENTE and states.count(Presence.AUSENTE) == 1:
            assert out[120:, 120:200, 2].mean() < 100  # la persona ya no se ve
    assert Presence.AUSENTE in states and Presence.APARECIENDO in states
    assert states[-1] is Presence.PRESENTE
    assert inf.reports == 200


def test_background_capture_request(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = _cfg(mirror=True)
    cfg.background.saved_plate = tmp_path / "none.png"
    cfg.background.capture_frames = 3
    cfg.background.capture_countdown_s = 0.1
    proc = VisionProcessor(cfg, FakeInference(Observation(16 / 9)))
    proc.request_background_capture()
    img = np.full((180, 320, 3), 50, dtype=np.uint8)
    first = proc.process(Frame(img, 0, 0.0))
    assert first[150:, :, :].max() == 255  # texto de cuenta atrás
    for i in range(1, 60):
        proc.process(Frame(img, i, i / 30))
        if proc.background.capture is not None:
            proc.background.capture.wait(5)
    assert proc.background.has_plate


def test_background_view_only_in_preview() -> None:
    cfg = _cfg()
    proc = VisionProcessor(cfg, FakeInference(Observation(1.0)))
    plate = np.full((180, 320, 3), 200, np.uint8)
    proc.background.set_plate(plate)
    img = np.zeros((360, 640, 3), dtype=np.uint8)

    def step(i: int) -> Frame:
        frame = Frame(img, i, i / 30)
        out = proc.process(frame)
        assert not out.any()  # la cámara virtual no cambia
        return frame

    assert step(0).preview is None
    proc.toggle_background_view(seconds=1.0)
    shown = step(1)
    assert shown.preview is not None and (shown.preview == 200).mean() > 0.9
    assert step(20).preview is not None
    assert step(40).preview is None  # se cierra sola al pasar el tiempo
    proc.toggle_background_view(seconds=1.0)
    assert step(41).preview is not None
    proc.toggle_background_view(seconds=1.0)  # la misma tecla la cierra
    assert step(42).preview is None
    assert "memoria" in proc.background.source


def test_background_view_without_plate_uses_blur() -> None:
    proc = VisionProcessor(_cfg(), FakeInference(Observation(1.0)))
    assert not proc.background.has_plate and "desenfocado" in proc.background.source
    proc.toggle_background_view()
    frame = Frame(np.full((360, 640, 3), 90, np.uint8), 0, 0.0)
    proc.process(frame)
    assert frame.preview is not None and frame.preview.shape == (180, 320, 3)
