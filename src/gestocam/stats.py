"""Medidas de rendimiento: FPS, latencia por etapa y uso de CPU."""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict

import psutil

log = logging.getLogger("gestocam.stats")


class Stats:
    """Acumula muestras por etapa y las resume en ventanas de `interval_s` segundos."""

    def __init__(self, interval_s: float = 2.0, enabled: bool = True) -> None:
        self.enabled = enabled
        self.interval_s = interval_s
        self._lock = threading.Lock()
        self._samples: dict[str, list[float]] = defaultdict(list)
        self._counts: dict[str, int] = defaultdict(int)
        self._window_start = time.perf_counter()
        self._proc = psutil.Process()
        self._proc.cpu_percent(None)  # la primera lectura siempre es 0
        self.last_report: dict[str, float] = {}

    def add(self, stage: str, seconds: float) -> None:
        if self.enabled:
            with self._lock:
                self._samples[stage].append(seconds)

    def tick(self, counter: str) -> None:
        if self.enabled:
            with self._lock:
                self._counts[counter] += 1

    def maybe_report(self, now: float | None = None) -> dict[str, float] | None:
        """Si ha pasado el intervalo, registra y devuelve el resumen de la ventana."""
        if not self.enabled:
            return None
        now = time.perf_counter() if now is None else now
        elapsed = now - self._window_start
        if elapsed < self.interval_s:
            return None
        with self._lock:
            samples, self._samples = self._samples, defaultdict(list)
            counts, self._counts = self._counts, defaultdict(int)
            self._window_start = now
        report: dict[str, float] = {f"{k}_fps": v / elapsed for k, v in counts.items()}
        for stage, values in samples.items():
            values.sort()
            report[f"{stage}_ms_avg"] = 1000 * sum(values) / len(values)
            report[f"{stage}_ms_p95"] = 1000 * values[min(len(values) - 1, int(0.95 * len(values)))]
        report["cpu_percent"] = self._proc.cpu_percent(None)
        self.last_report = report
        log.info(format_report(report))
        return report


def format_report(report: dict[str, float]) -> str:
    fps = " ".join(f"{k[:-4]}={v:.1f}" for k, v in sorted(report.items()) if k.endswith("_fps"))
    lat = " ".join(
        f"{k[:-7]}={v:.1f}/{report.get(k[:-7] + '_ms_p95', 0):.1f}"
        for k, v in sorted(report.items())
        if k.endswith("_ms_avg")
    )
    return f"FPS[{fps}] ms avg/p95[{lat}] CPU={report.get('cpu_percent', 0):.0f}%"
