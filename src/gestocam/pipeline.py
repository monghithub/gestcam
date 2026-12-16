"""Pipeline con hilos y buzones de tamaño 1:

    captura -> procesado (inferencia + efectos) -> salida a FPS constante

Cada hilo solo ve el fotograma más reciente del anterior: si una etapa se retrasa, se
descartan fotogramas en vez de acumular latencia.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Protocol

import cv2

from gestocam.capture import CaptureThread, FrameSource
from gestocam.config import OutputConfig
from gestocam.frame import Frame, Image
from gestocam.output import FrameSink
from gestocam.queues import LatestSlot
from gestocam.stats import Stats

log = logging.getLogger(__name__)

PREVIEW_WINDOW = "GestoCam (vista previa)"


class Processor(Protocol):
    def process(self, frame: Frame) -> Image: ...


def _close(obj: object) -> None:
    close = getattr(obj, "close", None)
    if callable(close):
        close()


class PassthroughProcessor:
    """Paso directo (hito a): ajusta tamaño y espejo, sin efectos."""

    def __init__(self, out: OutputConfig) -> None:
        self._size = (out.width, out.height)
        self._mirror = out.mirror

    def process(self, frame: Frame) -> Image:
        img = frame.image
        if (img.shape[1], img.shape[0]) != self._size:
            img = cv2.resize(img, self._size, interpolation=cv2.INTER_AREA)
        if self._mirror:
            img = cv2.flip(img, 1)
        return img


class ProcessThread(threading.Thread):
    def __init__(
        self,
        processor: Processor,
        inp: LatestSlot[Frame],
        out: LatestSlot[Frame],
        stop: threading.Event,
        source_done: threading.Event,
        stats: Stats,
    ) -> None:
        super().__init__(name="process", daemon=True)
        self._processor, self._in, self._out = processor, inp, out
        self._halt, self._source_done, self._stats = stop, source_done, stats
        self.finished = threading.Event()
        self.screenshot = threading.Event()
        self.on_screenshot: Callable[[Image, Image], None] | None = None
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            while not self._halt.is_set():
                frame = self._in.get(timeout=0.1)
                if frame is None:
                    if self._source_done.is_set() and self._in.peek() is None:
                        break
                    continue
                t0 = time.perf_counter()
                img = self._processor.process(frame)
                dt = time.perf_counter() - t0
                for stage, seconds in frame.timings.items():
                    self._stats.add(stage, seconds)
                self._stats.add("process", dt)
                self._stats.tick("process")
                if self.screenshot.is_set() and self.on_screenshot is not None:
                    self.screenshot.clear()
                    self.on_screenshot(img, frame.image)
                self._out.put(
                    Frame(
                        img,
                        frame.index,
                        frame.t_capture,
                        {**frame.timings, "process": dt},
                        preview=frame.preview,
                    )
                )
        except BaseException as exc:  # se propaga al hilo principal
            self.error = exc
            log.exception("Error en el hilo de procesado")
        finally:
            self.finished.set()


class OutputThread(threading.Thread):
    """Envía al destino a FPS constante; si no hay fotograma nuevo, repite el último."""

    def __init__(
        self,
        sink: FrameSink,
        inp: LatestSlot[Frame],
        fps: float,
        stop: threading.Event,
        upstream_done: threading.Event,
        stats: Stats,
    ) -> None:
        super().__init__(name="output", daemon=True)
        self._sink, self._in, self._period = sink, inp, 1.0 / fps
        self._halt, self._upstream_done, self._stats = stop, upstream_done, stats
        self.last: Frame | None = None
        self.sent = 0
        self.error: BaseException | None = None

    def run(self) -> None:
        next_t = time.perf_counter()
        try:
            while not self._halt.is_set():
                fresh = self._in.get(timeout=0)
                if fresh is not None:
                    self.last = fresh
                elif self._upstream_done.is_set():
                    break
                if self.last is not None:
                    t0 = time.perf_counter()
                    self._sink.send(self.last.image)
                    t1 = time.perf_counter()
                    self.sent += 1
                    self._stats.tick("output")
                    self._stats.add("output", t1 - t0)
                    if fresh is not None:
                        self._stats.add("latency", t1 - fresh.t_capture)
                next_t += self._period
                delay = next_t - time.perf_counter()
                if delay > 0:
                    self._halt.wait(delay)
                else:
                    next_t = time.perf_counter()  # vamos tarde: no intentar recuperar
        except BaseException as exc:
            self.error = exc
            log.exception("Error en el hilo de salida")


class Pipeline:
    def __init__(
        self,
        source: FrameSource,
        processor: Processor,
        sink: FrameSink,
        fps: float,
        stats: Stats,
        preview: bool = False,
        on_key: Callable[[int], None] | None = None,
        on_screenshot: Callable[[Image, Image], None] | None = None,
    ) -> None:
        self.stop_event = threading.Event()
        self._on_key = on_key
        self._source, self._sink, self._stats, self._preview = source, sink, stats, preview
        self._processor = processor
        self._captured: LatestSlot[Frame] = LatestSlot()
        self._processed: LatestSlot[Frame] = LatestSlot()
        self.capture = CaptureThread(source, self._captured, self.stop_event)
        self.process = ProcessThread(
            processor,
            self._captured,
            self._processed,
            self.stop_event,
            self.capture.finished,
            stats,
        )
        self.process.on_screenshot = on_screenshot
        self.output = OutputThread(
            sink, self._processed, fps, self.stop_event, self.process.finished, stats
        )

    def stop(self) -> None:
        self.stop_event.set()

    def request_screenshot(self) -> None:
        """Guarda el próximo fotograma procesado: lo emitido y la webcam original."""
        self.process.screenshot.set()

    def run(self) -> None:
        """Bloquea hasta que se agota la fuente, se pide parar (stop/SIGINT) o falla un hilo.
        Siempre libera la cámara y el dispositivo virtual al salir."""
        threads = (self.capture, self.process, self.output)
        for t in threads:
            t.start()
        try:
            while not self.stop_event.is_set() and self.output.is_alive():
                self._stats.maybe_report()
                if self._preview:
                    self._show_preview()
                else:
                    self.stop_event.wait(0.05)
        finally:
            self.stop_event.set()
            for t in threads:
                t.join(timeout=2.0)
            self._source.release()
            self._sink.close()
            _close(self._processor)
            if self._preview:
                cv2.destroyAllWindows()
        for err in (self.process.error, self.output.error):
            if err is not None:
                raise err

    def _show_preview(self) -> None:
        last = self.output.last
        if last is not None:
            cv2.imshow(PREVIEW_WINDOW, last.preview if last.preview is not None else last.image)
        key = cv2.waitKey(15) & 0xFF
        if key in (ord("q"), 27):
            self.stop()
        elif key != 0xFF and self._on_key is not None:
            self._on_key(key)
