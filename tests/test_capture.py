import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from gestocam.capture import CaptureThread, VideoFileSource
from gestocam.frame import Frame
from gestocam.queues import LatestSlot

from .conftest import FakeSource


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 100.0, (64, 48))
    for i in range(5):
        writer.write(np.full((48, 64, 3), i * 40, dtype=np.uint8))
    writer.release()
    return path


def test_video_file_source_reads_all(video: Path) -> None:
    src = VideoFileSource(video)
    assert src.fps == pytest.approx(100.0)
    frames = []
    while (img := src.read()) is not None:
        frames.append(img)
    src.release()
    assert len(frames) == 5
    assert frames[0].shape == (48, 64, 3)


def test_video_file_source_loops(video: Path) -> None:
    src = VideoFileSource(video, loop=True)
    assert all(src.read() is not None for _ in range(12))
    src.release()


def test_video_file_source_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        VideoFileSource(tmp_path / "missing.mp4")


def test_capture_thread_stops_at_end() -> None:
    src = FakeSource(n=3)
    slot: LatestSlot[Frame] = LatestSlot()
    t = CaptureThread(src, slot, threading.Event())
    t.start()
    assert t.finished.wait(2)
    assert t.frames == 3
    last = slot.get(timeout=0)
    assert last is not None and last.index == 2
    assert "capture" in last.timings


def test_capture_thread_honours_stop() -> None:
    stop = threading.Event()
    t = CaptureThread(FakeSource(n=None), LatestSlot(), stop)
    t.start()
    stop.set()
    assert t.finished.wait(2)
