"""Acciones que se pueden lanzar sin gesto (teclas, botones de la consola, órdenes por stdin).

Una acción es una cadena:

- nombre de un efecto (`stardust`, `confetti`…): uno de desaparición te hace desaparecer, o
  reaparecer si ya no estás; una reacción se superpone;
- `sound:<nombre>`: reproduce un sonido;
- `screenshot`: guarda una captura (lo emitido y la webcam);
- `background`: captura el fondo vacío (cuenta atrás);
- `return`: reaparecer.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

ActionKind = Literal["effect", "sound", "screenshot", "background", "return"]

SPECIAL: dict[str, tuple[ActionKind, str]] = {
    "screenshot": ("screenshot", "Captura de pantalla"),
    "background": ("background", "Capturar el fondo"),
    "return": ("return", "Reaparecer"),
}


@dataclass(frozen=True, slots=True)
class Action:
    kind: ActionKind
    arg: str = ""

    @property
    def text(self) -> str:
        return {"effect": self.arg, "sound": f"sound:{self.arg}"}.get(self.kind, self.kind)


def parse_action(text: str) -> Action:
    """Convierte y valida una acción. Lanza ValueError si no existe."""
    from gestocam.audio.sounds import SOUNDS
    from gestocam.effects import REGISTRY

    text = text.strip()
    if text in SPECIAL:
        return Action(SPECIAL[text][0])
    if text.startswith("sound:"):
        name = text.removeprefix("sound:")
        if name not in SOUNDS:
            raise ValueError(f"Sonido desconocido {name!r}. Disponibles: {', '.join(SOUNDS)}")
        return Action("sound", name)
    if text in REGISTRY:
        return Action("effect", text)
    raise ValueError(
        f"Acción desconocida {text!r}: usa un efecto ({', '.join(REGISTRY)}), "
        "sound:<sonido>, screenshot, background o return"
    )


def validate_bindings(bindings: Mapping[str, str]) -> None:
    for key, action in bindings.items():
        if key not in KEY_CODES:
            raise ValueError(f"Tecla desconocida {key!r} en keys.bindings")
        try:
            parse_action(action)
        except ValueError as exc:
            raise ValueError(f"keys.bindings.{key}: {exc}") from None


def validate_sounds(effect_sounds: Mapping[str, str | None]) -> None:
    from gestocam.audio.sounds import SOUNDS
    from gestocam.effects import REGISTRY

    for effect, sound in effect_sounds.items():
        if effect not in REGISTRY:
            raise ValueError(f"audio.effect_sounds: efecto desconocido {effect!r}")
        if sound is not None and sound not in SOUNDS:
            raise ValueError(f"audio.effect_sounds.{effect}: sonido desconocido {sound!r}")


# --- Teclas -------------------------------------------------------------------------------
# Nombres de tecla (los de Linux sin el prefijo KEY_) y su código evdev. Cubre el teclado
# numérico, F1-F24 (los teclados de macros suelen usar F13-F24), letras, cifras y algunas
# de función, suficiente para un teclado dedicado.

_KEYPAD = {
    "KP7": 71, "KP8": 72, "KP9": 73, "KPMINUS": 74, "KP4": 75, "KP5": 76, "KP6": 77,
    "KPPLUS": 78, "KP1": 79, "KP2": 80, "KP3": 81, "KP0": 82, "KPDOT": 83, "KPENTER": 96,
    "KPSLASH": 98, "KPASTERISK": 55,
}  # fmt: skip
_FKEYS = {f"F{i}": c for i, c in enumerate((59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 87, 88), 1)}
_FKEYS |= {f"F{i}": 183 + i - 13 for i in range(13, 25)}
_LETTERS = {
    ch: code
    for row, start in (("QWERTYUIOP", 16), ("ASDFGHJKL", 30), ("ZXCVBNM", 44))
    for code, ch in enumerate(row, start)
}
_DIGITS = {str(d): (11 if d == 0 else 1 + d) for d in range(10)}
_OTHER = {
    "ESC": 1, "TAB": 15, "ENTER": 28, "SPACE": 57, "BACKSPACE": 14, "INSERT": 110,
    "DELETE": 111, "HOME": 102, "END": 107, "PAGEUP": 104, "PAGEDOWN": 109, "UP": 103,
    "DOWN": 108, "LEFT": 105, "RIGHT": 106, "PAUSE": 119, "SCROLLLOCK": 70, "SYSRQ": 99,
    "MUTE": 113, "VOLUMEDOWN": 114, "VOLUMEUP": 115, "PLAYPAUSE": 164, "NEXTSONG": 163,
    "PREVIOUSSONG": 165, "STOPCD": 166,
}  # fmt: skip

KEY_CODES: dict[str, int] = {**_KEYPAD, **_FKEYS, **_LETTERS, **_DIGITS, **_OTHER}
KEY_NAMES: dict[int, str] = {code: name for name, code in KEY_CODES.items()}

# Teclas de la ventana de vista previa de OpenCV (no distingue el teclado numérico: las
# cifras y los signos se toman como sus equivalentes del numérico).
PREVIEW_KEYS: dict[int, str] = {
    **{ord(str(d)): f"KP{d}" for d in range(10)},
    ord("+"): "KPPLUS",
    ord("-"): "KPMINUS",
    ord("*"): "KPASTERISK",
    ord("/"): "KPSLASH",
    ord("."): "KPDOT",
    13: "KPENTER",
}
