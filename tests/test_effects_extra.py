from pathlib import Path

import cv2
import numpy as np
import pytest

from gestocam.config import AppConfig, OutputConfig
from gestocam.demo import SyntheticScene, build_script, record_test
from gestocam.effects import create_effect
from gestocam.effects.base import Direction, EffectContext
from gestocam.effects.kawarimi import draw_log
from gestocam.effects.particles import ParticleSystem, splat

from .effect_helpers import H, W, run, scene


def test_splat_accumulates_and_clips() -> None:
    layer = np.zeros((10, 10, 3), np.float32)
    splat(layer, [5, 5, -3, 50], [5, 5, 2, 2], np.ones((4, 3)), soft=False)
    assert layer[5, 5, 0] == 2 and layer.sum() == 6  # repetidos se suman; fuera se ignoran
    layer[:] = 0
    splat(layer, [5], [5], [[1, 1, 1]])
    assert layer[5, 5, 0] == 1 and layer[5, 6, 0] == 0.5 and layer.sum() == pytest.approx(9)


def test_particle_system_physics() -> None:
    ps = ParticleSystem()
    n = 4
    ps.spawn(
        np.zeros((n, 2), np.float32),
        np.tile([10.0, 0.0], (n, 1)).astype(np.float32),
        life=np.array([1, 1, 1, 0.05], np.float32),
        size=np.ones(n, np.float32),
        color=np.zeros((n, 3), np.float32),
        delay=np.array([0, 0, 0.5, 0], np.float32),
        rng=np.random.default_rng(0),
    )
    assert len(ps) == 4
    ps.step(0.1, gravity=(0, 100), drag=0.0, sway=0.0)
    assert ps.pos[0, 0] == pytest.approx(1.0) and ps.pos[0, 1] == pytest.approx(1.0)
    assert ps.pos[2].tolist() == [0, 0]  # aún no ha nacido
    assert not ps.alive[3]  # ha muerto
    ps.step(0.1, sway=50.0)
    ps.prune()
    assert len(ps) == 3
    assert ((ps.life_fraction >= 0) & (ps.life_fraction <= 1)).all()


def test_draw_log_sprite() -> None:
    img, alpha = draw_log(60, 140, np.random.default_rng(0))
    assert img.shape == (140, 60, 3) and alpha.shape == (140, 60)
    assert alpha.max() == pytest.approx(1.0) and alpha[0, 0] == 0  # esquina transparente
    brown = img[alpha > 0.9].mean(axis=0)
    assert brown[2] > brown[0]  # más rojo que azul: madera


def test_kawarimi_substitute_and_absent() -> None:
    frame, _, masks = scene()
    eff = create_effect("kawarimi")
    run(eff, Direction.OUT)
    absent = eff.render_absent(frame, masks, None)
    assert not np.array_equal(absent, masks.plate)  # hay tronco
    eff2 = create_effect("kawarimi", {"substitute": "none"})
    run(eff2, Direction.OUT)
    np.testing.assert_allclose(eff2.render_absent(frame, masks, None), masks.plate, atol=1)
    assert eff2.render_absent(frame, None, None) is frame


def test_effects_without_masks_or_person() -> None:
    frame, _, masks = scene()
    empty = type(masks)(masks.person * 0, masks.tight * 0, masks.plate, None)
    for name in ("instant_transmission", "kawarimi", "stardust", "cloak"):
        eff = create_effect(name)
        eff.start(EffectContext(Direction.OUT, (W, H), np.random.default_rng(0)))
        assert eff.update(0.1, frame, None, None) is frame
        assert eff.update(0.1, frame, empty, None) is frame
    cloak = create_effect("cloak")
    assert cloak.render_absent(frame, empty, None) is frame


def test_reactions_draw_and_finish() -> None:
    frame, _, _ = scene()
    for name in ("confetti", "hearts"):
        eff = create_effect(name)
        eff.start(EffectContext(Direction.OUT, (W, H), np.random.default_rng(1), (80, 60)))
        outs = []
        while not eff.is_finished():
            outs.append(eff.update(1 / 30, frame, None, None))
        assert any(not np.array_equal(o, frame) for o in outs), name
        assert eff.kind == "reaction"


def test_synthetic_scene() -> None:
    sc = SyntheticScene((160, 90))
    img, mask = sc.frame(0.0)
    assert img.shape == (90, 160, 3) and mask.shape == (90, 160)
    assert 0.05 < mask.mean() < 0.6
    assert not np.array_equal(sc.frame(1.0)[1], mask)  # se mueve


def test_record_test_synthetic(tmp_path: Path) -> None:
    cfg = AppConfig(output=OutputConfig(width=192, height=108))
    cfg.effects.params = {
        n: {"duration_s": 0.2}
        for n in ("instant_transmission", "kawarimi", "stardust", "cloak", "confetti", "hearts")
    }
    assert [a for a, _ in build_script(cfg)][:4] == ["vanish", "absent", "return", "present"]
    out = tmp_path / "demo.mp4"
    report = record_test(cfg, out)
    assert out.exists() and report.frames > 100
    assert "stardust" in report.render_ms and "Coste de render" in report.summary()
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == report.frames
