import numpy as np
import pytest

from gestocam.config import EffectsConfig
from gestocam.effects import REGISTRY, create_effect
from gestocam.effects.base import (
    Direction,
    EffectParams,
    add_light,
    bell,
    blend,
    expand_roi,
    glow,
    hide_person,
    smoothstep,
)
from gestocam.effects.fade import Fade
from gestocam.effects.manager import EffectManager, Presence

from .effect_helpers import H, W, person_visibility, run, scene


def test_smoothstep_and_bell() -> None:
    assert smoothstep(0, 1, -1) == 0 and smoothstep(0, 1, 2) == 1
    assert smoothstep(0, 1, 0.5) == pytest.approx(0.5)
    assert smoothstep(1, 1, 1) == 1 and smoothstep(1, 1, 0.5) == 0
    assert bell(0.5, 0, 0.2, 0.8, 1) == 1 and bell(0.0, 0, 0.2, 0.8, 1) == 0
    assert bell(1.0, 0, 0.2, 0.8, 1) == 0


def test_blend_and_helpers() -> None:
    frame, plate, masks = scene()
    hidden = hide_person(frame, masks)
    assert person_visibility(hidden) == 0
    assert person_visibility(frame) == pytest.approx(1)
    half = hide_person(frame, masks, 0.5)
    assert person_visibility(half) == pytest.approx(0.5, abs=0.02)
    np.testing.assert_array_equal(blend(frame, plate, masks.person, (5, 5, 5, 5)), frame)
    light = np.full((H, W, 3), 300.0, dtype=np.float32)
    assert add_light(frame, light).min() == 255
    # Una capa parcial anclada en (0, 0) no se confunde con una capa completa.
    part = add_light(frame, np.full((10, 20, 3), 300.0, np.float32), offset=(0, 0))
    assert part[:10, :20].min() == 255
    np.testing.assert_array_equal(part[10:, 20:], frame[10:, 20:])
    assert expand_roi((10, 10, 20, 20), 15, (W, H)) == (0, 0, 35, 35)
    assert glow(np.ones((5, 5), np.float32), 1).max() > 1


def test_registry_and_params() -> None:
    assert "fade" in REGISTRY
    eff = create_effect("fade", {"duration_s": 1.5})
    assert eff.params.duration_s == 1.5
    with pytest.raises(ValueError, match="Disponibles"):
        create_effect("nope")
    with pytest.raises(ValueError):
        create_effect("fade", {"colour": 1})
    assert EffectParams().duration_s == 0.6


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_effect_runs_both_directions(name: str) -> None:
    cls = REGISTRY[name]
    for direction in Direction:
        frames = run(cls(), direction)
        assert frames and all(f.shape == (H, W, 3) and f.dtype == np.uint8 for f in frames)
        assert len(frames) <= int(cls().params.duration_s * 30) + 2
    if cls.kind == "vanish":
        frame, _, masks = scene()
        eff = cls()
        run(eff, Direction.OUT)
        assert eff.is_finished()
        absent = eff.render_absent(frame, masks, None)
        assert absent.shape == frame.shape


@pytest.mark.parametrize("name", sorted(n for n, c in REGISTRY.items() if c.kind == "vanish"))
def test_vanish_effects_hide_and_restore_person(name: str) -> None:
    # El tronco de Kawarimi es marrón y la medida de «persona» es el rojo: sin sustituto.
    params = {"substitute": "none"} if name == "kawarimi" else {}
    frame, _, masks = scene()
    eff = create_effect(name, params)
    run(eff, Direction.OUT)
    assert person_visibility(eff.render(0.0, frame, masks, None)) > 0.95, "u=0: intacta"
    out = run(create_effect(name, params), Direction.OUT)
    assert person_visibility(out[1]) > 0.3, "al empezar, la persona aún se ve"
    assert person_visibility(out[-1]) < 0.1, "al terminar, la persona ha desaparecido"
    back = run(create_effect(name, params), Direction.IN)
    assert person_visibility(back[0]) < 0.1
    assert person_visibility(back[-1]) > 0.6


def test_fade_without_masks_is_identity() -> None:
    frame, _, _ = scene()
    eff = Fade()
    assert eff.render(0.5, frame, None, None) is frame
    assert eff.render_absent(frame, None, None) is frame


def _manager(**kw) -> EffectManager:  # type: ignore[no-untyped-def]
    cfg = EffectsConfig(vanish={"v_sign": "fade", "palms_together": "fade"}, reactions={}, **kw)
    return EffectManager(cfg, (W, H), seed=0)


def _advance(m: EffectManager, seconds: float, dt: float = 1 / 30) -> np.ndarray:
    frame, _, masks = scene()
    out = frame
    for _ in range(int(seconds / dt)):
        out = m.render(dt, frame, masks, None)
    return out


def test_presence_cycle_with_same_gesture() -> None:
    m = _manager()
    assert m.state is Presence.PRESENTE and not m.needs_mask
    assert m.gestures == {"v_sign", "palms_together"}
    assert m.on_gesture("v_sign")
    assert m.state is Presence.DESAPARECIENDO and m.needs_mask
    assert not m.on_gesture("v_sign")  # ignorado durante la transición
    out = _advance(m, 1.0)
    assert m.state is Presence.AUSENTE
    assert person_visibility(out) < 0.05
    assert not m.on_gesture("palms_together")  # no es el gesto de regreso
    assert m.on_gesture("v_sign")
    assert m.state is Presence.APARECIENDO
    out = _advance(m, 1.0)
    assert m.state is Presence.PRESENTE
    assert person_visibility(out) > 0.95


def test_custom_return_gesture_and_auto_return() -> None:
    m = _manager(return_gesture="palms_together")
    assert "palms_together" in m.gestures
    m.on_gesture("v_sign")
    _advance(m, 1.0)
    assert not m.on_gesture("v_sign")
    assert m.on_gesture("palms_together")
    m2 = _manager(auto_return_s=0.5)
    m2.on_gesture("v_sign")
    _advance(m2, 0.7)
    assert m2.state is Presence.AUSENTE
    _advance(m2, 0.5)
    assert m2.state in (Presence.APARECIENDO, Presence.PRESENTE)


def test_unknown_gesture_and_effect() -> None:
    m = _manager()
    assert not m.on_gesture("thumbs_up")
    with pytest.raises(ValueError, match="Disponibles"):
        EffectManager(EffectsConfig(vanish={"v_sign": "nope"}, reactions={}), (W, H))
    with pytest.raises(ValueError, match="reacción"):
        EffectManager(EffectsConfig(vanish={}, reactions={"thumbs_up": "fade"}), (W, H))
