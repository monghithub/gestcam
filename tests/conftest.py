from __future__ import annotations

import numpy as np
import pytest

from gestocam.frame import Image


class FakeSource:
    """Fuente sintética: entrega `n` fotogramas de color creciente (n=None: infinitos)."""

    def __init__(
        self, n: int | None = 10, size: tuple[int, int] = (64, 48), fps: float = 1000.0
    ) -> None:
        self.n, self.size, self.fps = n, size, fps
        self.i = 0
        self.released = False

    def read(self) -> Image | None:
        if self.n is not None and self.i >= self.n:
            return None
        w, h = self.size
        img = np.full((h, w, 3), self.i % 256, dtype=np.uint8)
        self.i += 1
        return img

    def release(self) -> None:
        self.released = True


class ListSink:
    def __init__(self) -> None:
        self.frames: list[Image] = []
        self.closed = False

    def send(self, img: Image) -> None:
        self.frames.append(img)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_source() -> FakeSource:
    return FakeSource()


@pytest.fixture
def list_sink() -> ListSink:
    return ListSink()


@pytest.fixture(autouse=True)
def _isolated_home(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Las pruebas no leen ni escriben la configuración real del usuario (~/.config)."""
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
