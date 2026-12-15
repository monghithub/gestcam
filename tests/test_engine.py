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

    def run(self, img: Image, t: float, timings: dict[str, float] | None = None) -> Observation:
        if timings is not None:
            timings["hands"] = 0.001
        return Observation(self.obs.aspect, self.obs.hands, self.obs.face, t=t)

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
    assert not out[-1].any()  # sin overlay, la imagen no se toca


def test_overlay_draws_something() -> None:
    for mirror in (False, True):
        _, obs = synthetic.scenarios()["palms_together"]
        proc = VisionProcessor(_cfg(mirror), FakeInference(obs), overlay=True)
        out = _run(proc, 40)
        assert out[10].any() and out[-1].any()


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
