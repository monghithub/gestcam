"""La guía docs/anadir-efecto.md debe seguir funcionando tal cual está escrita."""

import re
import types
from pathlib import Path

import pytest

from gestocam.config import EffectsConfig
from gestocam.effects import REGISTRY
from gestocam.effects.base import Direction
from gestocam.effects.manager import EffectManager

from .effect_helpers import person_visibility, run

DOC = Path(__file__).parent.parent / "docs" / "anadir-efecto.md"


def test_example_effect_in_guide_works(monkeypatch: pytest.MonkeyPatch) -> None:
    code = re.search(
        r"`src/gestocam/effects/pixelate.py`:\n\n```python\n(.*?)```", DOC.read_text(), re.S
    )
    assert code, "no se encuentra el ejemplo en la guía"
    mod = types.ModuleType("gestocam.effects.pixelate")
    exec(code.group(1), mod.__dict__)
    monkeypatch.setitem(REGISTRY, "pixelate", mod.Pixelate)
    out = run(mod.Pixelate(), Direction.OUT)
    back = run(mod.Pixelate(), Direction.IN)
    assert person_visibility(out[1]) > 0.6 and person_visibility(out[-1]) < 0.1
    assert person_visibility(back[-1]) > 0.6
    cfg = EffectsConfig(
        vanish={"v_sign": "pixelate"},
        reactions={},
        params={"pixelate": {"duration_s": 1.0, "max_block": 64}},
    )
    manager = EffectManager(cfg, (160, 90))
    manager.on_gesture("v_sign")
    assert manager.effect is not None and manager.effect.params.duration_s == 1.0
