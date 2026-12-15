import time
from pathlib import Path

import numpy as np
import pytest

from gestocam.background import (
    BackgroundModel,
    MaskBuilder,
    PlateCapture,
    apply_exposure,
    blur_fill,
    fit_cover,
    fit_exposure,
    load_image,
    mask_bbox,
    median_plate,
    save_image,
)
from gestocam.config import BackgroundConfig

RNG = np.random.default_rng(0)


def _scene(h: int = 90, w: int = 160) -> np.ndarray:
    return RNG.integers(20, 180, (h, w, 3), dtype=np.uint8)


def test_median_plate_removes_transient_object() -> None:
    bg = _scene()
    frames = []
    for i in range(7):
        f = bg.copy()
        f[10:40, i * 20 : i * 20 + 20] = 255  # objeto que se mueve
        frames.append(f)
    np.testing.assert_array_equal(median_plate(frames), bg)
    with pytest.raises(ValueError):
        median_plate([])


def test_exposure_fit_recovers_gain_and_bias() -> None:
    plate = _scene()
    gain = np.array([1.2, 0.9, 1.1], dtype=np.float32)
    bias = np.array([5, -10, 3], dtype=np.float32)
    frame = np.clip(plate * gain + bias, 0, 255).astype(np.uint8)
    person = np.zeros(plate.shape[:2], dtype=np.float32)
    person[20:70, 60:100] = 1.0
    frame[20:70, 60:100] = 0  # la persona no debe influir
    g, b = fit_exposure(plate, frame, person, step=1)
    np.testing.assert_allclose(g, gain, atol=0.03)
    np.testing.assert_allclose(b, bias, atol=3)
    adjusted = apply_exposure(plate, g, b)
    assert np.abs(adjusted.astype(int) - frame.astype(int))[person == 0].mean() < 2


def test_exposure_fit_without_enough_background() -> None:
    plate = _scene()
    g, b = fit_exposure(plate, plate, np.ones(plate.shape[:2], dtype=np.float32))
    assert g.tolist() == [1, 1, 1] and b.tolist() == [0, 0, 0]


def test_blur_fill_hides_person() -> None:
    frame = np.full((90, 160, 3), 100, dtype=np.uint8)
    frame[30:80, 60:100] = 250
    person = np.zeros((90, 160), dtype=np.float32)
    person[28:82, 58:102] = 1
    out = blur_fill(frame, person)
    assert out.shape == frame.shape
    assert out[55, 80].mean() < 150  # el blanco de la persona desaparece


def test_fit_cover() -> None:
    img = _scene(100, 100)
    out = fit_cover(img, 160, 90)
    assert out.shape == (90, 160, 3)
    assert fit_cover(out, 160, 90) is out


def test_mask_builder_dilates_feathers_and_smooths() -> None:
    cfg = BackgroundConfig(mask_dilate_px=3, mask_feather_px=2, mask_smoothing=0.5)
    mb = MaskBuilder(cfg)
    conf = np.zeros((45, 80), dtype=np.float32)
    conf[10:30, 30:50] = 1.0
    person, tight = mb.build(conf, (160, 90))
    assert person.shape == tight.shape == (90, 160)
    assert person[40, 80] > 0.95 and tight[40, 80] > 0.95
    assert (person > 0.5).sum() > (tight > 0.5).sum()  # dilatada
    person2, _ = mb.build(np.zeros_like(conf), (160, 90))
    assert 0.3 < person2[40, 80] < 0.7  # suavizado temporal
    person3, _ = mb.build(None, (160, 90))  # sin máscara nueva: reutiliza la anterior
    assert person3.shape == (90, 160)
    mb.reset()
    empty, _ = mb.build(None, (160, 90))
    assert empty.max() == 0


def test_mask_bbox() -> None:
    m = np.zeros((50, 50), dtype=np.float32)
    assert mask_bbox(m) is None
    m[10:20, 30:40] = 1
    assert mask_bbox(m, pad=0) == (30, 10, 40, 20)
    assert mask_bbox(m, pad=100) == (0, 0, 50, 50)


def test_plate_capture_countdown_and_median() -> None:
    cap = PlateCapture(n_frames=3, countdown_s=1.0, start_t=0.0)
    frame = _scene()
    cap.feed(frame, 0.5)  # aún en cuenta atrás
    assert cap.frames == [] and cap.remaining(0.5) == pytest.approx(0.5)
    for t in (1.0, 1.1, 1.2):
        cap.feed(frame, t, np.zeros(frame.shape[:2], dtype=np.float32))
    result = cap.wait(5)
    assert result is not None and cap.done
    np.testing.assert_array_equal(result, frame)


def test_background_model_modes(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    frame = _scene()
    person = np.zeros(frame.shape[:2], dtype=np.float32)
    # Sin plano: desenfoque
    bm = BackgroundModel(BackgroundConfig(saved_plate=tmp_path / "none.png"), (160, 90))
    assert not bm.has_plate
    assert bm.plate_for(frame, person).shape == frame.shape
    # Captura en marcha
    bm.start_capture(0.0, countdown_s=0.0)
    for i in range(30):
        person_in_shot = np.ones_like(person) if i == 0 else person
        bm.feed_capture(frame, 0.01 * i, person_in_shot)
    assert bm.capture is not None
    bm.capture.wait(5)
    bm.feed_capture(frame, 1.0)
    assert bm.has_plate and bm.capture is None
    assert "Había alguien en plano" in caplog.text
    np.testing.assert_allclose(bm.plate_for(frame, person), frame, atol=2)
    # Plano guardado
    saved = tmp_path / "bg.png"
    save_image(saved, frame)
    bm2 = BackgroundModel(BackgroundConfig(saved_plate=saved), (160, 90))
    assert bm2.has_plate
    # Imagen propia (sin compensación de exposición)
    bm3 = BackgroundModel(BackgroundConfig(mode="image", image=saved), (320, 180))
    assert bm3.plate_for(frame, person).shape == (180, 320, 3)
    with pytest.raises(ValueError):
        BackgroundModel(BackgroundConfig(mode="image"), (160, 90))
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.png")


def test_save_image_failure(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    with pytest.raises(OSError):
        save_image(blocker / "sub" / "bg.png", _scene())  # el padre es un fichero


def test_capture_is_not_blocking() -> None:
    cap = PlateCapture(n_frames=2, countdown_s=0.0, start_t=0.0)
    big = np.zeros((720, 1280, 3), dtype=np.uint8)
    t0 = time.perf_counter()
    cap.feed(big, 0.0)
    cap.feed(big, 0.1)
    assert time.perf_counter() - t0 < 0.5
    assert cap.wait(5) is not None
