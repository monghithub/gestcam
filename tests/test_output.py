import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from gestocam.output import (
    VIDIOC_QUERYCAP,
    VIDIOC_S_FMT,
    NullSink,
    V4L2LoopbackSink,
    bgr_to_yu12,
    bgr_to_yuyv,
    convert,
    fourcc_code,
    frame_size,
    pack_format,
)


def test_ioctl_numbers_match_kernel_headers() -> None:
    assert VIDIOC_S_FMT == 0xC0D05605
    assert VIDIOC_QUERYCAP == 0x80685600


def test_pack_format_layout() -> None:
    buf = pack_format(1280, 720, "yu12")
    assert len(buf) == 208
    assert struct.unpack_from("<I", buf, 0)[0] == 2  # V4L2_BUF_TYPE_VIDEO_OUTPUT
    w, h, fourcc, field, bpl, size = struct.unpack_from("<6I", buf, 8)
    assert (w, h, field, bpl, size) == (1280, 720, 1, 1280, 1280 * 720 * 3 // 2)
    assert fourcc == fourcc_code("yu12") == int.from_bytes(b"YU12", "little")


def test_frame_sizes() -> None:
    assert frame_size(640, 480, "yu12") == (640, 640 * 480 * 3 // 2)
    assert frame_size(640, 480, "yuyv") == (1280, 640 * 480 * 2)


def _random_img(h: int = 8, w: int = 16) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_yu12_shape_and_size() -> None:
    out = bgr_to_yu12(_random_img(48, 64))
    assert out.nbytes == frame_size(64, 48, "yu12")[1]
    assert out.flags["C_CONTIGUOUS"]


def test_yuyv_matches_i420() -> None:
    img = _random_img()
    out = bgr_to_yuyv(img)
    assert out.shape == (8, 32)
    i420 = bgr_to_yu12(img).reshape(-1)
    np.testing.assert_array_equal(out[:, 0::2].reshape(-1), i420[: 8 * 16])
    np.testing.assert_array_equal(out[0, 1::4], i420[128:136])  # primera fila de U
    np.testing.assert_array_equal(out[1, 1::4], i420[128:136])  # repetida en la fila 1


def test_yuyv_roundtrip_is_close() -> None:
    img = np.full((8, 16, 3), (40, 120, 200), dtype=np.uint8)  # color uniforme
    back = cv2.cvtColor(bgr_to_yuyv(img).reshape(8, 16, 2), cv2.COLOR_YUV2BGR_YUY2)
    assert np.abs(back.astype(int) - img.astype(int)).max() <= 4


def test_convert_dispatch() -> None:
    img = _random_img()
    assert convert(img, "yu12").nbytes == frame_size(16, 8, "yu12")[1]
    assert convert(img, "yuyv").nbytes == frame_size(16, 8, "yuyv")[1]


def test_null_sink_counts() -> None:
    sink = NullSink()
    sink.send(_random_img())
    sink.send(_random_img())
    sink.close()
    assert sink.sent == 2


def test_v4l2_sink_missing_device(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="install_ubuntu"):
        V4L2LoopbackSink(str(tmp_path / "video99"), 640, 480, "yu12")


def test_v4l2_sink_rejects_odd_size() -> None:
    with pytest.raises(ValueError, match="pares"):
        V4L2LoopbackSink("/dev/null", 641, 480, "yu12")


def test_v4l2_sink_reports_blocked_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    import struct

    from gestocam import output

    def fake_ioctl(fd: int, req: int, buf: bytearray) -> int:
        buf[:13] = b"v4l2 loopback"
        struct.pack_into("<II", buf, 84, 0x85200000, 0x05200000)  # sin CAPTURE ni OUTPUT
        return 0

    monkeypatch.setattr(output.fcntl, "ioctl", fake_ioctl)
    with pytest.raises(output.DeviceBusyError, match="modprobe"):
        V4L2LoopbackSink("/dev/null", 640, 480, "yu12")


def test_v4l2_sink_writes_blank_frame_on_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import struct

    from gestocam import output

    def fake_ioctl(fd: int, req: int, buf: bytearray) -> int:
        if req == output.VIDIOC_QUERYCAP:
            buf[:13] = b"v4l2 loopback"
            struct.pack_into("<II", buf, 84, 0x85200002, 0x05200002)
        return 0

    monkeypatch.setattr(output.fcntl, "ioctl", fake_ioctl)
    dev = tmp_path / "video10"
    dev.write_bytes(b"")
    sink = V4L2LoopbackSink(str(dev), 64, 48, "yu12")
    assert dev.stat().st_size == 64 * 48 * 3 // 2  # un fotograma negro nada más abrir
    sink.send(np.zeros((48, 64, 3), np.uint8))
    sink.close()
    assert dev.stat().st_size == 2 * 64 * 48 * 3 // 2


def test_v4l2_sink_rejects_non_v4l2_device(tmp_path: Path) -> None:
    f = tmp_path / "plain"
    f.write_bytes(b"")
    with pytest.raises(OSError):  # el ioctl falla en un fichero normal
        V4L2LoopbackSink(str(f), 640, 480, "yu12")
