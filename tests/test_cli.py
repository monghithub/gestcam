from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from gestocam.cli import app

runner = CliRunner()


def _video(path: Path) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 60.0, (320, 180))
    for i in range(10):
        w.write(np.full((180, 320, 3), i * 20, dtype=np.uint8))
    w.release()
    return path


def test_run_dry_with_input_no_vision(tmp_path: Path) -> None:
    res = runner.invoke(
        app,
        ["run", "--input", str(_video(tmp_path / "v.avi")), "--dry-run", "--no-vision", "--stats"],
    )
    assert res.exit_code == 0, res.output


def test_run_with_vision(tmp_path: Path) -> None:
    from .test_vision import _models_available

    if not _models_available():
        return
    res = runner.invoke(
        app, ["run", "--input", str(_video(tmp_path / "v.avi")), "--dry-run", "--overlay"]
    )
    assert res.exit_code == 0, res.output


def test_missing_output_device_fails(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    res = runner.invoke(
        app,
        [
            "run",
            "--input",
            str(_video(tmp_path / "v.avi")),
            "--no-vision",
            "--device",
            str(tmp_path / "video77"),
        ],
    )
    assert res.exit_code == 1  # error claro, sin traza
    assert "install_ubuntu" in caplog.text


def test_analyze_reports_and_dumps(tmp_path: Path) -> None:
    from .test_vision import _models_available

    if not _models_available():
        return
    dump = tmp_path / "obs.jsonl"
    res = runner.invoke(app, ["analyze", str(_video(tmp_path / "v.avi")), "--dump", str(dump)])
    assert res.exit_code == 0, res.output
    assert "Eventos disparados: 0" in res.output
    assert len(dump.read_text().splitlines()) == 10
