"""Plano de fondo limpio y máscara de persona a resolución de salida.

- `MaskBuilder` convierte la confianza del segmentador (a resolución de inferencia) en una
  máscara de salida suavizada en el tiempo, dilatada y con borde difuminado.
- `BackgroundModel` da el fondo con el que se sustituye a la persona: un plano capturado
  (mediana de N fotogramas), una imagen del usuario o, sin ninguno de los dos, el propio
  fotograma con la persona borrada (inpainting) y desenfocado.
- La compensación de exposición ajusta ganancia y desplazamiento por canal del plano a la
  luz actual, medida en las zonas sin persona.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from gestocam.config import BackgroundConfig
from gestocam.frame import Image

log = logging.getLogger(__name__)

Mask = npt.NDArray[np.float32]


@dataclass(slots=True)
class Masks:
    """Máscaras y fondo listos para los efectos, todo a resolución de salida."""

    person: Mask  # (H, W) en [0, 1], dilatada y difuminada: zona a sustituir por el fondo
    tight: Mask  # (H, W) en [0, 1], sin dilatar: silueta para recortar a la persona
    plate: Image  # (H, W, 3) fondo con la persona ausente, ya compensado de exposición
    bbox: tuple[int, int, int, int] | None  # x0, y0, x1, y1 de la persona (None si no hay)


def mask_bbox(mask: Mask, threshold: float = 0.2, pad: int = 8) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask > threshold)
    if xs.size == 0:
        return None
    h, w = mask.shape
    x0, x1 = int(np.min(xs)), int(np.max(xs))
    y0, y1 = int(np.min(ys)), int(np.max(ys))
    return max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad + 1, w), min(y1 + pad + 1, h)


class MaskBuilder:
    def __init__(self, cfg: BackgroundConfig) -> None:
        self._cfg = cfg
        self._prev: Mask | None = None

    def reset(self) -> None:
        self._prev = None

    WORK_SCALE = 0.25  # la máscara del segmentador no tiene más detalle: se procesa a 1/4

    def build(self, confidence: Mask | None, size: tuple[int, int]) -> tuple[Mask, Mask]:
        """(dilatada, ajustada) a tamaño `size` = (ancho, alto)."""
        w, h = size
        s = self.WORK_SCALE
        ww, wh = max(8, round(w * s)), max(8, round(h * s))
        if confidence is None:
            confidence = (
                self._prev if self._prev is not None else np.zeros((wh, ww), dtype=np.float32)
            )
        conf = confidence
        if conf.shape != (wh, ww):
            conf = cv2.resize(conf, (ww, wh), interpolation=cv2.INTER_AREA)
        if self._prev is not None and self._prev.shape == conf.shape and self._cfg.mask_smoothing:
            k = self._cfg.mask_smoothing
            conf = cv2.addWeighted(self._prev, k, conf, 1 - k, 0)
        self._prev = conf
        # Rampa suave alrededor del umbral en lugar de un corte duro.
        th = self._cfg.mask_threshold
        tight = np.clip((conf - (th - 0.15)) / 0.3, 0.0, 1.0).astype(np.float32)
        person = tight
        dil = round(self._cfg.mask_dilate_px * s)
        if dil:
            d = dil * 2 + 1
            person = cv2.dilate(person, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
        fea = self._cfg.mask_feather_px * s
        if fea > 0:
            person = cv2.GaussianBlur(person, (0, 0), max(fea / 2, 0.5))
        up = cv2.INTER_LINEAR
        return cv2.resize(person, (w, h), interpolation=up), cv2.resize(
            tight, (w, h), interpolation=up
        )


def median_plate(frames: list[Image]) -> Image:
    """Mediana por píxel de varios fotogramas: elimina lo que se mueve o aparece poco."""
    if not frames:
        raise ValueError("No hay fotogramas para calcular el fondo")
    stack = np.stack(frames, axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


def fit_exposure(
    plate: Image, frame: Image, person: Mask, step: int = 8
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Ganancia y desplazamiento por canal tales que frame ≈ gain · plate + bias, medidos en
    los píxeles sin persona (muestreados cada `step`)."""
    sel = person[::step, ::step] < 0.05
    gain = np.ones(3, dtype=np.float32)
    bias = np.zeros(3, dtype=np.float32)
    if sel.sum() < 50:
        return gain, bias
    p = plate[::step, ::step][sel].astype(np.float32)
    f = frame[::step, ::step][sel].astype(np.float32)
    for c in range(3):
        x, y = p[:, c], f[:, c]
        var = float(x.var())
        g = float(((x - x.mean()) * (y - y.mean())).mean() / var) if var > 1.0 else 1.0
        g = float(np.clip(g, 0.25, 3.0))
        gain[c] = g
        bias[c] = float(np.clip(y.mean() - g * x.mean(), -120, 120))
    return gain, bias


def apply_exposure(
    plate: Image, gain: npt.NDArray[np.float32], bias: npt.NDArray[np.float32]
) -> Image:
    lut = np.clip(np.arange(256, dtype=np.float32)[:, None] * gain + bias, 0, 255)
    lut = lut.astype(np.uint8).T  # (3, 256)
    channels = [cv2.LUT(plate[:, :, c], lut[c]) for c in range(3)]
    return cv2.merge(channels)


LOCAL_WIDTH = 64  # resolución de trabajo del mapa de luz local


def local_gain(plate: Image, frame: Image, person: Mask) -> npt.NDArray[np.float32]:
    """Mapa de ganancia por canal, suave y a baja resolución (alto, ancho, 3), tal que
    frame ≈ plate · ganancia alrededor de la persona. Se mide en las zonas sin persona y se
    extiende hacia dentro de la silueta por convolución normalizada, así que la luz del hueco
    que deja la persona continúa la de su entorno en lugar de quedar como un recorte."""
    h, w = frame.shape[:2]
    sw, sh = LOCAL_WIDTH, max(2, round(LOCAL_WIDTH * h / w))
    area = cv2.INTER_AREA
    p = cv2.resize(plate, (sw, sh), interpolation=area).astype(np.float32) + 4.0
    f = cv2.resize(frame, (sw, sh), interpolation=area).astype(np.float32) + 4.0
    occ = cv2.resize(person, (sw, sh), interpolation=area)
    keep = (1.0 - np.clip(occ * 3.0, 0.0, 1.0)).astype(np.float32)
    ratio = np.clip(f / p, 0.1, 10.0)
    log_r = np.log(ratio) * keep[:, :, None]
    gain = np.ones((sh, sw, 3), np.float32)
    weight = np.zeros((sh, sw), np.float32)
    # dos escalas: detalle cerca de la silueta y relleno amplio para el interior
    for sigma in (sw / 24, sw / 6):
        num = cv2.GaussianBlur(log_r, (0, 0), sigma)
        den = cv2.GaussianBlur(keep, (0, 0), sigma)
        est = np.exp(num / np.maximum(den, 1e-4)[:, :, None])
        take = (weight < 0.05) & (den > 1e-3)
        gain[take] = est[take]
        weight = np.maximum(weight, np.where(take, den, 0.0)).astype(np.float32)
    return gain


def apply_gain(plate: Image, gain: npt.NDArray[np.float32], person: Mask | None = None) -> Image:
    """plate · ganancia (interpolada a tamaño completo). Solo se calcula en el recuadro de la
    persona, que es lo único que se ve del fondo; con enteros de 8 bits (ganancia en 1/64)."""
    h, w = plate.shape[:2]
    y0, y1, x0, x1 = 0, h, 0, w
    if person is not None:
        on = person[::8, ::8] > 0.002
        rows, cols = np.flatnonzero(on.any(axis=1)), np.flatnonzero(on.any(axis=0))
        if not len(rows):
            return plate
        y0, y1 = max(0, int(rows[0]) * 8 - 8), min(h, int(rows[-1]) * 8 + 16)
        x0, x1 = max(0, int(cols[0]) * 8 - 8), min(w, int(cols[-1]) * 8 + 16)
    g8 = np.clip(gain * 64.0, 0, 255).astype(np.uint8)
    g8 = cv2.resize(g8, (w, h), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1]
    out = plate.copy()
    out[y0:y1, x0:x1] = cv2.multiply(plate[y0:y1, x0:x1], g8, scale=1 / 64)
    return out


def blur_fill(frame: Image, person: Mask) -> Image:
    """Fondo sin plano previo: rellena la zona de la persona con el entorno por convolución
    normalizada (media ponderada de los píxeles sin persona) a baja resolución, y desenfoca.
    Oculta a la persona aunque el resultado sea un fondo borroso. ~2 ms a 720p."""
    h, w = frame.shape[:2]
    sw, sh = 128, max(2, round(128 * h / w))
    small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    keep = 1.0 - np.clip(cv2.resize(person, (sw, sh), interpolation=cv2.INTER_AREA) * 1.5, 0, 1)
    num = cv2.GaussianBlur(small * keep[:, :, None], (0, 0), 8)
    den = cv2.GaussianBlur(keep, (0, 0), 8)[:, :, None]
    filled = num / np.maximum(den, 1e-3)
    mixed = small * keep[:, :, None] + filled * (1.0 - keep[:, :, None])
    mixed = cv2.GaussianBlur(mixed, (0, 0), 2)
    return cv2.resize(
        np.clip(mixed, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR
    )


class PlateCapture:
    """Captura en curso: cuenta atrás y luego N fotogramas; la mediana se calcula en otro
    hilo para no detener la emisión de vídeo."""

    def __init__(self, n_frames: int, countdown_s: float, start_t: float) -> None:
        self.n_frames, self.start_at = n_frames, start_t + countdown_s
        self.frames: list[Image] = []
        self.person_fraction: list[float] = []
        self.result: Image | None = None
        self._thread: threading.Thread | None = None

    def remaining(self, t: float) -> float:
        return max(0.0, self.start_at - t)

    @property
    def collecting(self) -> bool:
        return self._thread is None

    def feed(self, frame: Image, t: float, person: Mask | None = None) -> None:
        if not self.collecting or t < self.start_at:
            return
        self.frames.append(frame.copy())
        if person is not None:
            self.person_fraction.append(float((person > 0.5).mean()))
        if len(self.frames) >= self.n_frames:
            self._thread = threading.Thread(target=self._compute, name="bg-median", daemon=True)
            self._thread.start()

    def _compute(self) -> None:
        self.result = median_plate(self.frames)
        self.frames = []

    def wait(self, timeout: float | None = None) -> Image | None:
        if self._thread is not None:
            self._thread.join(timeout)
        return self.result

    @property
    def done(self) -> bool:
        return self.result is not None


class BackgroundModel:
    def __init__(self, cfg: BackgroundConfig, size: tuple[int, int]) -> None:
        self._cfg = cfg
        self.size = size
        self._plate: Image | None = None
        self.source = "desenfocado (sin fondo capturado)"
        self._gain = np.ones(3, dtype=np.float32)
        self._bias = np.zeros(3, dtype=np.float32)
        self._local: npt.NDArray[np.float32] | None = None
        self.capture: PlateCapture | None = None
        if cfg.mode == "image":
            if cfg.image is None:
                raise ValueError("background.mode es 'image' pero falta background.image")
            self.set_plate(load_image(cfg.image), f"imagen {cfg.image}")
        elif cfg.mode == "plate" and cfg.saved_plate.expanduser().exists():
            self.set_plate(load_image(cfg.saved_plate), f"guardado en {cfg.saved_plate}")
            log.info("Fondo cargado de %s", cfg.saved_plate)

    @property
    def has_plate(self) -> bool:
        return self._plate is not None

    @property
    def plate(self) -> Image | None:
        """Fondo actual tal cual (sin ajuste de exposición), o None si no hay."""
        return self._plate

    def set_plate(self, plate: Image, source: str = "capturado (solo en memoria)") -> None:
        w, h = self.size
        self._plate = fit_cover(plate, w, h)
        self.source = source
        self._gain = np.ones(3, dtype=np.float32)
        self._bias = np.zeros(3, dtype=np.float32)
        self._local = None

    def start_capture(self, t: float, countdown_s: float | None = None) -> PlateCapture:
        cd = self._cfg.capture_countdown_s if countdown_s is None else countdown_s
        self.capture = PlateCapture(self._cfg.capture_frames, cd, t)
        log.info("Captura de fondo: sal de plano; empieza en %.0f s", cd)
        return self.capture

    def feed_capture(self, frame: Image, t: float, person: Mask | None = None) -> None:
        cap = self.capture
        if cap is None:
            return
        cap.feed(frame, t, person)
        if cap.done and cap.result is not None:
            if cap.person_fraction and max(cap.person_fraction) > 0.03:
                log.warning(
                    "Había alguien en plano durante la captura del fondo: puede "
                    "quedar un rastro. Repite la captura fuera de plano."
                )
            self.set_plate(cap.result)
            self.capture = None
            log.info("Fondo capturado (%d fotogramas)", self._cfg.capture_frames)

    def plate_for(self, frame: Image, person: Mask) -> Image:
        if self._plate is None:
            return blur_fill(frame, person)
        if self._cfg.exposure_compensation and self._cfg.mode == "plate":
            # 1) ajuste global (ganancia y desplazamiento por canal); 2) corrección local
            # suave que iguala la luz en el contorno de la silueta.
            gain, bias = fit_exposure(self._plate, frame, person)
            self._gain = 0.8 * self._gain + 0.2 * gain  # suavizado temporal
            self._bias = 0.8 * self._bias + 0.2 * bias
            plate = apply_exposure(self._plate, self._gain, self._bias)
            local = local_gain(plate, frame, person)
            if self._local is None or self._local.shape != local.shape:
                self._local = local
            else:
                self._local = 0.7 * self._local + 0.3 * local
            return apply_gain(plate, self._local, person)
        return self._plate


def fit_cover(img: Image, w: int, h: int) -> Image:
    """Escala y recorta para cubrir w x h sin deformar."""
    ih, iw = img.shape[:2]
    if (iw, ih) == (w, h):
        return img
    s = max(w / iw, h / ih)
    nw, nh = max(w, round(iw * s)), max(h, round(ih * s))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x0, y0 = (nw - w) // 2, (nh - h) // 2
    return np.ascontiguousarray(resized[y0 : y0 + h, x0 : x0 + w])


def load_image(path: Path) -> Image:
    img = cv2.imread(str(path.expanduser()), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"No se pudo leer la imagen {path}")
    return img


def save_image(path: Path, img: Image) -> None:
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise OSError(f"No se pudo guardar {path}")
