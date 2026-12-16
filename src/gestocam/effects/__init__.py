"""Registro de efectos. Para añadir uno: crea su módulo en este paquete y añade la clase
a `_EFFECTS` (ver docs/anadir-efecto.md)."""

from __future__ import annotations

from typing import Any

from gestocam.effects.base import Effect
from gestocam.effects.cloak import Cloak
from gestocam.effects.fade import Fade
from gestocam.effects.fireworks import Fireworks
from gestocam.effects.glitch import Glitch
from gestocam.effects.instant_transmission import InstantTransmission
from gestocam.effects.instant_transmission_flicker import InstantTransmissionFlicker
from gestocam.effects.kawarimi import Kawarimi
from gestocam.effects.lightning import Lightning
from gestocam.effects.reactions import Confetti, Hearts
from gestocam.effects.scanner import Scanner
from gestocam.effects.stardust import Stardust
from gestocam.effects.twinkle import Twinkle

# fmt: off
_EFFECTS: tuple[type[Effect], ...] = (
    Fade,
    InstantTransmission,
    Kawarimi,
    Stardust,
    Cloak,
    Confetti,
    Hearts,
    Scanner,
    Glitch,
    Lightning,
    Fireworks,
    Twinkle,
    InstantTransmissionFlicker,
)
# fmt: on

REGISTRY: dict[str, type[Effect]] = {cls.name: cls for cls in _EFFECTS}


def create_effect(name: str, params: dict[str, Any] | None = None) -> Effect:
    try:
        cls = REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(REGISTRY))
        raise ValueError(f"Efecto desconocido {name!r}. Disponibles: {known}") from None
    return cls(cls.Params.model_validate(params or {}))
