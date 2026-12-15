"""Registro de efectos. Para añadir uno: crea su módulo en este paquete y añade la clase
a `_EFFECTS` (ver docs/anadir-efecto.md)."""

from __future__ import annotations

from typing import Any

from gestocam.effects.base import Effect
from gestocam.effects.fade import Fade

_EFFECTS: tuple[type[Effect], ...] = (Fade,)

REGISTRY: dict[str, type[Effect]] = {cls.name: cls for cls in _EFFECTS}


def create_effect(name: str, params: dict[str, Any] | None = None) -> Effect:
    try:
        cls = REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(REGISTRY))
        raise ValueError(f"Efecto desconocido {name!r}. Disponibles: {known}") from None
    return cls(cls.Params.model_validate(params or {}))
