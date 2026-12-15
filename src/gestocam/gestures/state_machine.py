"""Máquina de estados de confirmación: convierte el gesto de cada fotograma en eventos.

Un gesto se confirma cuando se mantiene al menos `hold_s` segundos y `min_frames`
fotogramas consecutivos. Se toleran `grace_frames` fotogramas sueltos sin detección (una
mano que parpadea) sin reiniciar la cuenta. Además, la mano debe estar casi quieta: si su
velocidad media (en tamaños de mano por segundo) supera `max_speed`, el disparo se aplaza
hasta que se detenga. Así no se confunde la gesticulación al hablar con un gesto sostenido.
Tras disparar, hay un enfriamiento global y el gesto debe soltarse antes de poder
dispararse otra vez.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from gestocam.config import GestureName
from gestocam.gestures.classifier import Match

SPEED_TAU_S = 0.25  # constante de tiempo de la media de velocidad


@dataclass(frozen=True, slots=True)
class GestureEvent:
    gesture: GestureName
    t: float


class GestureStateMachine:
    def __init__(
        self,
        hold_s: Mapping[GestureName, float],
        min_frames: int = 5,
        grace_frames: int = 2,
        cooldown_s: float = 2.0,
        default_hold_s: float = 0.8,
        max_speed: float = math.inf,
    ) -> None:
        self.max_speed = max_speed
        self.speed = 0.0
        self._prev: tuple[Match, float] | None = None
        self._hold = dict(hold_s)
        self._default_hold = default_hold_s
        self.min_frames, self.grace_frames, self.cooldown_s = min_frames, grace_frames, cooldown_s
        self.current: GestureName | None = None
        self._start = 0.0
        self._frames = 0
        self._missed = 0
        self._fired = False
        self._cooldown_until = float("-inf")
        self._last_t = 0.0

    def hold_for(self, gesture: GestureName) -> float:
        return self._hold.get(gesture, self._default_hold)

    def _reset(self, gesture: GestureName | None, t: float) -> None:
        self.current = gesture
        self._start = t
        self._frames = 1 if gesture is not None else 0
        self._missed = 0
        self._fired = False
        self.speed = 0.0
        self._prev = None

    def _track(self, match: Match | None, t: float) -> None:
        if match is None:
            return
        if self._prev is not None:
            prev, prev_t = self._prev
            dt = t - prev_t
            if dt > 0:
                v = float(np.linalg.norm(match.anchor - prev.anchor)) / max(match.scale, 1e-6) / dt
                a = 1.0 - math.exp(-dt / SPEED_TAU_S)
                self.speed += a * (v - self.speed)
        self._prev = (match, t)

    def update(
        self, gesture: GestureName | None, t: float, match: Match | None = None
    ) -> GestureEvent | None:
        self._last_t = t
        if gesture is not None and gesture == self.current:
            self._frames += 1
            self._missed = 0
            self._track(match, t)
        elif gesture is None and self.current is not None and self._missed < self.grace_frames:
            self._missed += 1
            return None
        else:
            self._reset(gesture, t)
            self._track(match, t)

        if (
            self.current is not None
            and not self._fired
            and self._frames >= self.min_frames
            and t - self._start >= self.hold_for(self.current)
            and t >= self._cooldown_until
            and self.speed <= self.max_speed
        ):
            self._fired = True
            self._cooldown_until = t + self.cooldown_s
            return GestureEvent(self.current, t)
        return None

    @property
    def progress(self) -> float:
        """Fracción del mantenimiento completada (0-1) para el gesto en curso."""
        if self.current is None or self._fired:
            return 0.0
        return min(1.0, (self._last_t - self._start) / max(self.hold_for(self.current), 1e-6))

    @property
    def in_cooldown(self) -> bool:
        return self._last_t < self._cooldown_until
