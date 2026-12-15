from pathlib import Path

import pytest
from pydantic import ValidationError

from gestocam import config as config_mod
from gestocam.config import AppConfig, load_config


def test_defaults() -> None:
    cfg = AppConfig()
    assert (cfg.camera.width, cfg.camera.height, cfg.camera.fps) == (1280, 720, 30)
    assert cfg.output.device == "/dev/video10"
    assert cfg.output.pixel_format == "yu12"


def test_missing_default_file_gives_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config_mod, "DEFAULT_CONFIG_PATH", tmp_path / "nope.yaml")
    assert load_config() == AppConfig()


def test_load_partial_yaml(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("camera:\n  device: /dev/video2\noutput:\n  fps: 25\n")
    cfg = load_config(p)
    assert cfg.camera.device == "/dev/video2"
    assert cfg.output.fps == 25
    assert cfg.output.width == 1280


def test_empty_yaml_is_defaults(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("")
    assert load_config(p) == AppConfig()


@pytest.mark.parametrize(
    "text", ["camera:\n  colour: red\n", "output:\n  fps: 0\n", "output:\n  pixel_format: rgb\n"]
)
def test_invalid_values_rejected(tmp_path: Path, text: str) -> None:
    p = tmp_path / "c.yaml"
    p.write_text(text)
    with pytest.raises(ValidationError):
        load_config(p)


def test_non_mapping_rejected(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("- 1\n- 2\n")
    with pytest.raises(ValueError, match="mapa"):
        load_config(p)


def test_explicit_missing_path_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_example_config_is_valid() -> None:
    example = Path(__file__).parent.parent / "config.example.yaml"
    assert load_config(example) == AppConfig()


def test_example_config_is_up_to_date() -> None:
    import importlib.util

    root = Path(__file__).parent.parent
    spec = importlib.util.spec_from_file_location("gen", root / "scripts/gen_config_example.py")
    assert spec and spec.loader
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    expected = gen.HEADER + "\n" + "\n".join(gen.render(AppConfig())) + "\n"
    assert (root / "config.example.yaml").read_text(encoding="utf-8") == expected
