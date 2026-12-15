"""Buzón de un solo elemento: el productor sobrescribe y el consumidor siempre recibe el
fotograma más reciente. Así nunca se acumula retraso."""

from __future__ import annotations

import threading
from typing import Generic, TypeVar

T = TypeVar("T")


class LatestSlot(Generic[T]):
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._item: T | None = None
        self._seq = 0
        self.dropped = 0

    def put(self, item: T) -> None:
        with self._cond:
            if self._item is not None:
                self.dropped += 1
            self._item = item
            self._seq += 1
            self._cond.notify_all()

    def get(self, timeout: float | None = None) -> T | None:
        """Extrae el elemento más reciente; espera hasta `timeout` si no hay ninguno."""
        with self._cond:
            if self._item is None:
                self._cond.wait(timeout)
            item, self._item = self._item, None
            return item

    def peek(self) -> T | None:
        """Devuelve el elemento sin extraerlo."""
        with self._cond:
            return self._item

    @property
    def seq(self) -> int:
        with self._cond:
            return self._seq
