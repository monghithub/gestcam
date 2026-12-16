"""Estado global de presencia y orquestación de efectos.

    PRESENTE -> DESAPARECIENDO -> AUSENTE -> APARECIENDO -> PRESENTE

Las reacciones (confeti, corazones) se superponen sin cambiar la presencia.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from enum import Enum
from typing import Any

import numpy as np

from gestocam.background import Masks
from gestocam.config import EffectsConfig, GestureName
from gestocam.effects import REGISTRY, create_effect
from gestocam.effects.base import Direction, Effect, EffectContext
from gestocam.frame import Image
from gestocam.vision.types import Observation

log = logging.getLogger(__name__)


class Presence(Enum):
    PRESENTE = "presente"
    DESAPARECIENDO = "desapareciendo"
    AUSENTE = "ausente"
    APARECIENDO = "apareciendo"


class EffectManager:
    def __init__(
        self,
        cfg: EffectsConfig,
        size: tuple[int, int],
        seed: int | None = None,
        on_start: Callable[[str, Direction], None] | None = None,
    ) -> None:
        self._cfg = cfg
        self._on_start = on_start
        self.size = size
        self._rng = np.random.default_rng(seed)
        for name in [
            *cfg.vanish.values(),
            *cfg.reactions.values(),
            *([cfg.return_effect] if cfg.return_effect else []),
        ]:
            if name not in REGISTRY:
                create_effect(name)  # lanza ValueError con la lista de efectos disponibles
        for gesture, name in cfg.reactions.items():
            if REGISTRY[name].kind != "reaction":
                raise ValueError(f"{name!r} no es una reacción (gesto {gesture})")
        for gesture, name in cfg.vanish.items():
            if REGISTRY[name].kind != "vanish":
                raise ValueError(f"{name!r} no es un efecto de desaparición (gesto {gesture})")
        self.state = Presence.PRESENTE
        self.effect: Effect | None = None  # efecto de transición o el usado al desaparecer
        self.reactions: list[Effect] = []
        self.exit_gesture: GestureName | None = None
        self.absent_for = 0.0
        self._still: Image | None = None  # imagen congelada mientras se está ausente

    # --- gestos que interesan --------------------------------------------------------------
    @property
    def gestures(self) -> set[GestureName]:
        g: set[GestureName] = set(self._cfg.vanish) | set(self._cfg.reactions)
        if self._cfg.return_gesture:
            g.add(self._cfg.return_gesture)
        return g

    @property
    def needs_mask(self) -> bool:
        return self.state is not Presence.PRESENTE

    def _params(self, name: str) -> dict[str, Any]:
        return self._cfg.params.get(name, {})

    def _start(self, name: str, direction: Direction, anchor: tuple[float, float] | None) -> Effect:
        effect = create_effect(name, self._params(name))
        effect.start(EffectContext(direction, self.size, self._rng, anchor))
        if self._on_start is not None:
            self._on_start(name, direction)
        return effect

    # --- entradas --------------------------------------------------------------------------
    def on_gesture(self, gesture: GestureName, anchor: tuple[float, float] | None = None) -> bool:
        """Aplica un gesto confirmado. Devuelve True si ha provocado algo."""
        if self.state is Presence.PRESENTE:
            if gesture in self._cfg.vanish:
                self.vanish(self._cfg.vanish[gesture], anchor)
                self.exit_gesture = gesture
                return True
            if gesture in self._cfg.reactions:
                self.react(self._cfg.reactions[gesture], anchor)
                return True
        elif self.state is Presence.AUSENTE:
            wanted = self._cfg.return_gesture or self.exit_gesture
            # Si se desapareció con una tecla, vale cualquier gesto de desaparición.
            if gesture == wanted or (wanted is None and gesture in self._cfg.vanish):
                self.reappear(anchor)
                return True
        return False

    def trigger(self, effect: str, anchor: tuple[float, float] | None = None) -> bool:
        """Lanza un efecto sin gesto (tecla o consola). Uno de desaparición alterna:
        desaparece si estás y reaparece si no. Devuelve si ha provocado algo."""
        if effect not in REGISTRY:
            raise ValueError(f"Efecto desconocido {effect!r}")
        if REGISTRY[effect].kind == "reaction":
            self.react(effect, anchor)
            return True
        if self.state is Presence.PRESENTE:
            self.vanish(effect, anchor)
            self.exit_gesture = None
            return True
        if self.state is Presence.AUSENTE:
            self.reappear(anchor)
            return True
        return False  # en plena transición

    def request_return(self) -> bool:
        if self.state is Presence.AUSENTE:
            self.reappear()
            return True
        return False

    def vanish(self, effect: str, anchor: tuple[float, float] | None = None) -> None:
        self.effect = self._start(effect, Direction.OUT, anchor)
        self.state = Presence.DESAPARECIENDO
        log.info("Desapareciendo con %s", effect)

    def _absent_view(self) -> str:
        return getattr(self.effect.params, "absent_view", "live") if self.effect else "live"

    def reappear(self, anchor: tuple[float, float] | None = None) -> None:
        self._still = None
        name = self._cfg.return_effect or (self.effect.name if self.effect else "fade")
        self.effect = self._start(name, Direction.IN, anchor)
        self.state = Presence.APARECIENDO
        log.info("Reapareciendo con %s", name)

    def react(self, effect: str, anchor: tuple[float, float] | None = None) -> None:
        self.reactions.append(self._start(effect, Direction.OUT, anchor))

    # --- dibujo ----------------------------------------------------------------------------
    def render(
        self, dt: float, frame: Image, masks: Masks | None, obs: Observation | None
    ) -> Image:
        out = frame
        if self.state in (Presence.DESAPARECIENDO, Presence.APARECIENDO):
            assert self.effect is not None
            out = self.effect.update(dt, frame, masks, obs)
            if self.effect.is_finished():
                if self.state is Presence.DESAPARECIENDO:
                    self.state, self.absent_for = Presence.AUSENTE, 0.0
                    self._still = out.copy() if self._absent_view() == "freeze" else None
                    log.info("Ausente")
                else:
                    self.state, self.effect, self.exit_gesture = Presence.PRESENTE, None, None
                    log.info("Presente")
        elif self.state is Presence.AUSENTE:
            assert self.effect is not None
            view = self._absent_view()
            if view == "freeze" and self._still is not None:
                out = self._still
            elif view == "plate" and masks is not None:
                out = masks.plate
            else:
                out = self.effect.render_absent(frame, masks, obs)
            self.absent_for += dt
            if self._cfg.auto_return_s is not None and self.absent_for >= self._cfg.auto_return_s:
                self.reappear()
        for reaction in list(self.reactions):
            out = reaction.update(dt, out, masks, obs)
            if reaction.is_finished():
                self.reactions.remove(reaction)
        return out
