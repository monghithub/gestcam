"""Estado en vivo para la consola web: un JSON pequeño que `run --status-file` reescribe
unas cinco veces por segundo (gesto en curso, presencia, FPS, últimos eventos).

Solo contiene datos derivados (nombres de gestos, contadores); nunca imágenes."""

from __future__ import annotations

import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Any


class StatusWriter:
    def __init__(self, path: Path, interval_s: float = 0.2, max_events: int = 20) -> None:
        self.path = path
        self.interval_s = interval_s
        self._events: deque[dict[str, Any]] = deque(maxlen=max_events)
        self._next_write = 0.0
        self._frames = 0
        self._window_start = time.monotonic()
        self.fps = 0.0

    def event(self, gesture: str, action: str | None, source: str = "gesture") -> None:
        """Registra un gesto confirmado (o una acción lanzada con tecla o desde la consola,
        source="action") y lo que ha provocado (None si nada)."""
        self._events.appendleft(
            {"time": time.time(), "gesture": gesture, "action": action, "source": source}
        )
        self._next_write = 0.0  # publicarlo ya

    def frame(self, **fields: Any) -> bool:
        """Cuenta un fotograma procesado y, si toca, escribe el estado. Devuelve si escribió."""
        self._frames += 1
        now = time.monotonic()
        if now - self._window_start >= 1.0:
            self.fps = self._frames / (now - self._window_start)
            self._frames, self._window_start = 0, now
        if now < self._next_write:
            return False
        self._next_write = now + self.interval_s
        self.write(fields)
        return True

    def write(self, fields: dict[str, Any]) -> None:
        data = {
            "time": time.time(),
            "pid": os.getpid(),
            "fps": round(self.fps, 1),
            **fields,
            "events": list(self._events),
        }
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, self.path)  # quien lee nunca ve un fichero a medias


def read_status(path: Path, max_age_s: float = 3.0) -> dict[str, Any] | None:
    """Lee el estado si existe y es reciente."""
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if time.time() - float(data.get("time", 0)) > max_age_s:
        return None
    return data
