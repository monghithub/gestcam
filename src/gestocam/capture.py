"""Fuentes de vídeo (webcam o fichero) y el hilo de captura."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Protocol

import cv2

from gestocam.config import CameraConfig
from gestocam.frame import Frame, Image
from gestocam.queues import LatestSlot

log = logging.getLogger(__name__)


class FrameSource(Protocol):
    fps: float

    def read(self) -> Image | None: ...

    def release(self) -> None: ...


class CameraSource:
    """Webcam V4L2 vía OpenCV, en MJPG si la cámara lo admite."""

    def __init__(self, cfg: CameraConfig) -> None:
        self._cap = cv2.VideoCapture(cfg.device, cv2.CAP_V4L2)
        if not self._cap.isOpened():
            raise RuntimeError(f"No se pudo abrir la webcam {cfg.device!r}")
        if cfg.mjpg:
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        self._cap.set(cv2.CAP_PROP_FPS, cfg.fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or cfg.fps)
        log.info("Webcam %s abierta a %dx%d @ %.1f FPS", cfg.device, w, h, self.fps)

    def read(self) -> Image | None:
        ok, img = self._cap.read()
        return img if ok else None

    def release(self) -> None:
        self._cap.release()


class VideoFileSource:
    """Fichero de vídeo leído a su velocidad nominal (para probar sin webcam)."""

    def __init__(self, path: Path, loop: bool = False) -> None:
        if not path.exists():
            raise FileNotFoundError(path)
        self._path = path
        self._loop = loop
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise RuntimeError(f"No se pudo abrir el vídeo {path}")
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self._period = 1.0 / self.fps
        self._next = time.perf_counter()

    def read(self) -> Image | None:
        # Ritmo de tiempo real: un fichero no debe leerse más rápido que una cámara.
        delay = self._next - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        self._next = max(self._next + self._period, time.perf_counter() - self._period)
        ok, img = self._cap.read()
        if not ok and self._loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, img = self._cap.read()
        return img if ok else None

    def release(self) -> None:
        self._cap.release()


class CaptureThread(threading.Thread):
    """Lee fotogramas y los deja en un buzón de tamaño 1."""

    def __init__(self, source: FrameSource, out: LatestSlot[Frame], stop: threading.Event):
        super().__init__(name="capture", daemon=True)
        self._source = source
        self._out = out
        self._halt = stop
        self.finished = threading.Event()  # la fuente se agotó (fin de vídeo o fallo)
        self.frames = 0

    def run(self) -> None:
        try:
            while not self._halt.is_set():
                t0 = time.perf_counter()
                img = self._source.read()
                if img is None:
                    log.info("La fuente de vídeo no entrega más fotogramas")
                    break
                t1 = time.perf_counter()
                self._out.put(Frame(img, self.frames, t1, {"capture": t1 - t0}))
                self.frames += 1
        finally:
            self.finished.set()
