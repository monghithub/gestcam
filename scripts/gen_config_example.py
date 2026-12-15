#!/usr/bin/env python3
"""Genera config.example.yaml a partir de los modelos Pydantic (valores por defecto y
descripciones como comentarios). Uso: uv run scripts/gen_config_example.py"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from gestocam.config import AppConfig

HEADER = """\
# Configuración de GestoCam. Cópiala a ~/.config/gestocam/config.yaml y ajústala.
# Todos los campos son opcionales: los que falten toman el valor mostrado.
# Fichero generado por scripts/gen_config_example.py: no lo edites a mano.
"""


def _scalar(value: Any) -> str:
    if isinstance(value, Path):
        value = str(value)
    return (
        yaml.safe_dump(value, default_flow_style=True, allow_unicode=True)
        .strip()
        .removesuffix("\n...")
    )


def render(model: BaseModel, indent: int = 0) -> list[str]:
    lines: list[str] = []
    pad = "  " * indent
    for name, field in type(model).model_fields.items():
        value = getattr(model, name)
        if field.description:
            lines.append(f"{pad}# {field.description}")
        if isinstance(value, BaseModel):
            lines.append(f"{pad}{name}:")
            lines.extend(render(value, indent + 1))
        elif isinstance(value, dict) and not value:
            lines.append(f"{pad}{name}: {{}}")
        elif isinstance(value, dict):
            lines.append(f"{pad}{name}:")
            lines.extend(f"{pad}  {k}: {_scalar(v)}" for k, v in value.items())
        elif isinstance(value, list):
            lines.append(f"{pad}{name}: [{', '.join(map(str, value))}]")
        else:
            lines.append(f"{pad}{name}: {'null' if value is None else _scalar(value)}")
    return lines


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "config.example.yaml"
    out.write_text(HEADER + "\n" + "\n".join(render(AppConfig())) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
