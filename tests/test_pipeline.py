import threading

import numpy as np
import pytest

from gestocam.config import OutputConfig
from gestocam.frame import Frame, Image
from gestocam.pipeline import PassthroughProcessor, Pipeline
from gestocam.stats import Stats, format_report

from .conftest import FakeSource, ListSink


def _pipeline(
    src: FakeSource, sink: ListSink, processor=None, fps: float = 200.0, stats: Stats | None = None
) -> Pipeline:
    out = OutputConfig(width=32, height=24, fps=30)
    return Pipeline(
        src,
        processor or PassthroughProcessor(out),
        sink,
        fps=fps,
        stats=stats or Stats(enabled=False),
    )


def test_runs_to_end_and_releases(fake_source: FakeSource, list_sink: ListSink) -> None:
    p = _pipeline(fake_source, list_sink)
    p.run()
    assert fake_source.released and list_sink.closed
    assert list_sink.frames, "no se publicó ningún fotograma"
    assert all(f.shape == (24, 32, 3) for f in list_sink.frames)


def test_stop_from_other_thread(list_sink: ListSink) -> None:
    src = FakeSource(n=None, fps=30)
    p = _pipeline(src, list_sink, fps=30)
    threading.Timer(0.3, p.stop).start()
    p.run()
    assert src.released and list_sink.closed
    assert not (p.capture.is_alive() or p.process.is_alive() or p.output.is_alive())


def test_processor_error_propagates(list_sink: ListSink) -> None:
    class Boom:
        def process(self, frame: Frame) -> Image:
            raise RuntimeError("boom")

    p = _pipeline(FakeSource(n=None), list_sink, processor=Boom())
    with pytest.raises(RuntimeError, match="boom"):
        p.run()
    assert list_sink.closed


def test_passthrough_mirror() -> None:
    img = np.zeros((2, 4, 3), dtype=np.uint8)
    img[:, 0] = 255
    proc = PassthroughProcessor(OutputConfig(width=4, height=2, mirror=True))
    out = proc.process(Frame(img, 0, 0.0))
    assert out[:, 3].min() == 255 and out[:, 0].max() == 0


def test_stats_collected(list_sink: ListSink) -> None:
    stats = Stats(interval_s=1e6)  # un único informe, forzado al final
    p = _pipeline(FakeSource(n=20, fps=100), list_sink, stats=stats, fps=100)
    p.run()
    report = stats.maybe_report(now=stats._window_start + 2e6)
    assert report is not None
    for stage in ("capture", "process", "output", "latency"):
        assert f"{stage}_ms_avg" in report
    assert "cpu_percent" in report
    assert "CPU=" in format_report(report)


def test_stats_window() -> None:
    s = Stats(interval_s=1.0)
    s.add("process", 0.010)
    s.add("process", 0.030)
    s.tick("output")
    t0 = s._window_start
    assert s.maybe_report(now=t0 + 0.5) is None
    r = s.maybe_report(now=t0 + 2.0)
    assert r is not None
    assert r["process_ms_avg"] == pytest.approx(20.0)
    assert r["output_fps"] == pytest.approx(0.5)


def test_stats_disabled() -> None:
    s = Stats(enabled=False)
    s.add("x", 1.0)
    assert s.maybe_report(now=1e9) is None


def test_preview_image_never_published(fake_source: FakeSource, list_sink: ListSink) -> None:
    class Annotating:
        def process(self, frame: Frame) -> Image:
            frame.preview = np.full((24, 32, 3), 255, np.uint8)  # capa de depuración
            return np.zeros((24, 32, 3), np.uint8)

    p = _pipeline(fake_source, list_sink, processor=Annotating())
    p.run()
    assert list_sink.frames and not any(f.any() for f in list_sink.frames)
    last = p.output.last
    assert last is not None and last.preview is not None and last.preview.all()
