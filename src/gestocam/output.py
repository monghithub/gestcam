"""Salida a la cámara virtual v4l2loopback.

Se habla con el dispositivo directamente con ioctl (VIDIOC_S_FMT) y write(), sin
pyvirtualcam: esa librería es GPL-2.0 y el proyecto solo admite licencias permisivas.
"""

from __future__ import annotations

import fcntl
import logging
import os
import struct
from pathlib import Path
from typing import Literal, Protocol

import cv2
import numpy as np

from gestocam.frame import Image

log = logging.getLogger(__name__)

PixelFormat = Literal["yu12", "yuyv"]

# --- Constantes V4L2 (linux/videodev2.h) -------------------------------------------------
V4L2_BUF_TYPE_VIDEO_OUTPUT = 2
V4L2_FIELD_NONE = 1
V4L2_COLORSPACE_SRGB = 8
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_VIDEO_OUTPUT = 0x00000002
V4L2_CAP_DEVICE_CAPS = 0x80000000
_FOURCC = {"yu12": b"YU12", "yuyv": b"YUYV"}

_IOC_WRITE, _IOC_READ = 1, 2


def _ioc(direction: int, nr: int, size: int) -> int:
    return (direction << 30) | (size << 16) | (ord("V") << 8) | nr


# struct v4l2_format = u32 type + union de 200 bytes alineada a 8 (en 64 bits): 208 bytes.
_FMT_SIZE = 208
_CAP_SIZE = 104
VIDIOC_QUERYCAP = _ioc(_IOC_READ, 0, _CAP_SIZE)
VIDIOC_S_FMT = _ioc(_IOC_READ | _IOC_WRITE, 5, _FMT_SIZE)
VIDIOC_STREAMON = _ioc(_IOC_WRITE, 18, 4)
_OUTPUT_TYPE = struct.pack("<i", V4L2_BUF_TYPE_VIDEO_OUTPUT)


def _query_caps(fd: int) -> tuple[str, int]:
    """(driver, capacidades efectivas del dispositivo)."""
    buf = bytearray(_CAP_SIZE)
    fcntl.ioctl(fd, VIDIOC_QUERYCAP, buf)
    driver = bytes(buf[:16]).split(b"\0")[0].decode(errors="replace")
    caps, device_caps = struct.unpack_from("<II", buf, 84)
    return driver, device_caps if caps & V4L2_CAP_DEVICE_CAPS else caps


def _streamon(fd: int) -> bool:
    """VIDIOC_STREAMON de salida. En v4l2loopback 0.12 es lo que registra a quien abre como
    emisor; sin ello, al cerrar tras escribir con write() el dispositivo queda sin anunciar
    salida ni captura hasta recargar el módulo."""
    try:
        fcntl.ioctl(fd, VIDIOC_STREAMON, _OUTPUT_TYPE)
    except OSError:
        return False
    return True


def other_users(device: str) -> list[int]:
    """PID de otros procesos (visibles para este usuario) que tienen abierto el dispositivo."""
    target = os.path.realpath(device)
    pids = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            if any(os.readlink(fd) == target for fd in (proc / "fd").iterdir()):
                pids.append(int(proc.name))
        except OSError:
            continue
    return pids


def unblock_loopback(device: str) -> bool:
    """Recupera un v4l2loopback 0.12 bloqueado (sin salida ni captura). Abrir y pedir
    STREAMON registra un emisor aunque la llamada falle, y al cerrar el driver vuelve a
    anunciar la salida. Devuelve True si el dispositivo ofrece salida al terminar."""
    fd = os.open(device, os.O_RDWR)
    try:
        _streamon(fd)
    finally:
        os.close(fd)
    fd = os.open(device, os.O_RDWR)
    try:
        return bool(_query_caps(fd)[1] & V4L2_CAP_VIDEO_OUTPUT)
    finally:
        os.close(fd)


def fourcc_code(fmt: PixelFormat) -> int:
    return int(struct.unpack("<I", _FOURCC[fmt])[0])


def frame_size(width: int, height: int, fmt: PixelFormat) -> tuple[int, int]:
    """(bytesperline, sizeimage) del formato."""
    if fmt == "yu12":
        return width, width * height * 3 // 2
    return width * 2, width * height * 2


def pack_format(width: int, height: int, fmt: PixelFormat) -> bytes:
    """Empaqueta struct v4l2_format con un v4l2_pix_format de salida."""
    bpl, size = frame_size(width, height, fmt)
    pix = struct.pack(
        "<12I",
        width,
        height,
        fourcc_code(fmt),
        V4L2_FIELD_NONE,
        bpl,
        size,
        V4L2_COLORSPACE_SRGB,
        0,
        0,
        0,
        0,
        0,
    )
    buf = struct.pack("<I4x", V4L2_BUF_TYPE_VIDEO_OUTPUT) + pix
    return buf.ljust(_FMT_SIZE, b"\0")


def bgr_to_yu12(img: Image) -> Image:
    """BGR -> I420 planar (Y, U, V). Requiere ancho y alto pares."""
    return np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420))


def bgr_to_yuyv(img: Image) -> Image:
    """BGR -> YUYV empaquetado (4:2:2): Y0 U Y1 V por cada par de píxeles.

    Se parte de la conversión I420 de OpenCV (BT.601, rango de vídeo 16-235, el que esperan
    los navegadores) y se repite cada fila de croma, para que ambos formatos den el mismo
    color."""
    h, w = img.shape[:2]
    i420 = cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420).reshape(-1)
    y = i420[: w * h].reshape(h, w)
    u = i420[w * h : w * h * 5 // 4].reshape(h // 2, w // 2)
    v = i420[w * h * 5 // 4 :].reshape(h // 2, w // 2)
    out = np.empty((h, w * 2), dtype=np.uint8)
    out[:, 0::2] = y
    out[:, 1::4] = np.repeat(u, 2, axis=0)
    out[:, 3::4] = np.repeat(v, 2, axis=0)
    return out


def convert(img: Image, fmt: PixelFormat) -> Image:
    return bgr_to_yu12(img) if fmt == "yu12" else bgr_to_yuyv(img)


class FrameSink(Protocol):
    def send(self, img: Image) -> None: ...

    def close(self) -> None: ...


class NullSink:
    """Destino vacío para --dry-run: convierte el fotograma (para medir el coste real)
    pero no lo publica."""

    def __init__(self, fmt: PixelFormat = "yu12") -> None:
        self._fmt: PixelFormat = fmt
        self.sent = 0

    def send(self, img: Image) -> None:
        convert(img, self._fmt)
        self.sent += 1

    def close(self) -> None:
        pass


class DeviceBusyError(RuntimeError):
    """El dispositivo v4l2loopback no ofrece la capacidad de salida."""


class V4L2LoopbackSink:
    """Publica fotogramas BGR en un dispositivo v4l2loopback."""

    def __init__(self, device: str, width: int, height: int, fmt: PixelFormat) -> None:
        if width % 2 or height % 2:
            raise ValueError("El ancho y el alto de salida deben ser pares")
        if not os.path.exists(device):
            raise FileNotFoundError(
                f"{device} no existe. ¿Está cargado v4l2loopback? Ejecuta scripts/install_ubuntu.sh"
            )
        self.width, self.height, self.fmt = width, height, fmt
        self._fd = os.open(device, os.O_RDWR)
        try:
            self._check_output(device)
            fcntl.ioctl(self._fd, VIDIOC_S_FMT, bytearray(pack_format(width, height, fmt)))
            self._expected = frame_size(width, height, fmt)[1]
            if not _streamon(self._fd):
                log.debug("STREAMON no disponible; se publica solo con write()")
            os.write(self._fd, bytes(self._blank()))  # imagen negra hasta el primer fotograma
        except Exception:
            os.close(self._fd)
            raise
        log.info("Cámara virtual %s lista: %dx%d %s", device, width, height, fmt.upper())

    def _check_output(self, device: str) -> None:
        driver, caps = _query_caps(self._fd)
        if caps & V4L2_CAP_VIDEO_OUTPUT:
            return
        if driver != "v4l2 loopback":
            raise RuntimeError(f"{device} ({driver}) no es un dispositivo de salida v4l2loopback")
        if caps & V4L2_CAP_VIDEO_CAPTURE:
            raise DeviceBusyError(
                f"{device} ya tiene otro emisor (¿otro gestocam abierto?). Ciérralo y reintenta."
            )
        others = other_users(device)
        if not others and unblock_loopback(device):
            log.warning("%s estaba bloqueado (fallo de v4l2loopback 0.12); recuperado", device)
            return
        raise DeviceBusyError(
            f"{device} no acepta emisores"
            + (f" y lo usan los procesos {others}" if others else "")
            + ". Cierra lo que lo use y, si sigue igual, recarga el módulo: "
            "sudo modprobe -r v4l2loopback && sudo modprobe v4l2loopback "
            "(ver docs/solucion-problemas.md)"
        )

    def _blank(self) -> Image:
        return convert(np.zeros((self.height, self.width, 3), np.uint8), self.fmt)

    def send(self, img: Image) -> None:
        if img.shape[1] != self.width or img.shape[0] != self.height:
            img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA)
        data = convert(img, self.fmt)
        if data.nbytes != self._expected:  # pragma: no cover - defensa
            raise RuntimeError(f"Tamaño de fotograma inesperado: {data.nbytes}")
        os.write(self._fd, data.data)

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
