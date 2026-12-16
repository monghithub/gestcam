"""Sonidos generados por código (sin ficheros): mono, float32 en [-1, 1], 48 kHz.

Cada sonido es una función sin argumentos; el resultado se cachea. Para añadir uno basta
con escribir la función y registrarla en `SOUNDS` con su nombre visible.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import cache

import numpy as np
import numpy.typing as npt

RATE = 48000
Audio = npt.NDArray[np.float32]
_rng = np.random.default_rng(1234)  # semilla fija: el mismo sonido cada vez


def _t(seconds: float) -> npt.NDArray[np.float64]:
    return np.arange(int(seconds * RATE)) / RATE


def _env(n: int, attack: float, release: float) -> npt.NDArray[np.float64]:
    """Envolvente con ataque lineal y caída exponencial (segundos)."""
    t = np.arange(n) / RATE
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    return a * np.exp(-np.maximum(t - attack, 0) / max(release, 1e-4))


def _band(x: npt.NDArray[np.float64], lo: float, hi: float) -> npt.NDArray[np.float64]:
    """Filtro paso banda por FFT con bordes suaves."""
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    gain = 1 / (1 + (lo / np.maximum(f, 1)) ** 4) / (1 + (f / max(hi, 1)) ** 4)
    return np.fft.irfft(spec * gain, len(x))


def _noise(seconds: float) -> npt.NDArray[np.float64]:
    return _rng.standard_normal(int(seconds * RATE))


def _sweep(f0: float, f1: float, seconds: float, shape: str = "sine") -> npt.NDArray[np.float64]:
    t = _t(seconds)
    freq = f0 * (f1 / f0) ** (t / seconds)  # barrido exponencial
    phase = 2 * np.pi * np.cumsum(freq) / RATE
    if shape == "saw":
        return 2 * ((phase / (2 * np.pi)) % 1.0) - 1
    if shape == "square":
        return np.sign(np.sin(phase))
    return np.sin(phase)


def _tone(
    freq: float, seconds: float, partials: tuple[float, ...] = (1.0,)
) -> npt.NDArray[np.float64]:
    t = _t(seconds)
    return _mix(a * np.sin(2 * np.pi * freq * (i + 1) * t) for i, a in enumerate(partials))


def _bell(freq: float, seconds: float, decay: float) -> npt.NDArray[np.float64]:
    t = _t(seconds)
    ratios = (1.0, 2.76, 5.4, 8.93)  # parciales inarmónicos de campana
    amps = (1.0, 0.5, 0.25, 0.12)
    out = _mix(
        a * np.sin(2 * np.pi * freq * r * t) * np.exp(-t * r / decay)
        for r, a in zip(ratios, amps, strict=True)
    )
    return out * _env(len(t), 0.002, 10)


def _mix(parts: Iterable[npt.NDArray[np.float64]]) -> npt.NDArray[np.float64]:
    return np.sum(np.stack(list(parts)), axis=0)


def _place(total: float, *parts: tuple[float, npt.NDArray[np.float64]]) -> npt.NDArray[np.float64]:
    out = np.zeros(int(total * RATE))
    for start, x in parts:
        i = int(start * RATE)
        n = min(len(x), len(out) - i)
        if n > 0:
            out[i : i + n] += x[:n]
    return out


def _norm(x: npt.NDArray[np.float64], peak: float = 0.9) -> Audio:
    m = float(np.max(np.abs(x))) or 1.0
    fade = np.ones(len(x))
    k = min(len(x), int(0.005 * RATE))
    fade[-k:] = np.linspace(1, 0, k)  # sin clic al final
    return (x / m * peak * fade).astype(np.float32)


# --- Sonidos ------------------------------------------------------------------------------


def whoosh() -> Audio:
    n = _noise(0.7)
    low, high = _band(n, 300, 1200), _band(n, 1500, 6000)
    k = np.linspace(0, 1, len(n))
    x = (low * (1 - k) + high * k) * np.sin(np.pi * k) ** 2
    return _norm(x)


def teleport() -> Audio:
    """«Fiuuu»: barrido ascendente con vibrato y un chasquido final."""
    up = _sweep(300, 2400, 0.35) * _env(int(0.35 * RATE), 0.01, 0.3)
    zap = _band(_noise(0.08), 2000, 9000) * _env(int(0.08 * RATE), 0.001, 0.02)
    hum = _sweep(2400, 1800, 0.25, "saw") * 0.25 * _env(int(0.25 * RATE), 0.001, 0.08)
    return _norm(_place(0.65, (0, up), (0.33, zap), (0.34, hum)))


def poof() -> Audio:
    """Bocanada de humo: ruido grave que se abre y se apaga, con un golpe sordo."""
    n = _band(_noise(0.9), 80, 1500) * _env(int(0.9 * RATE), 0.02, 0.25)
    thump = _sweep(120, 45, 0.25) * _env(int(0.25 * RATE), 0.002, 0.08)
    return _norm(n + 1.5 * _place(0.9, (0, thump)))


def sparkle() -> Audio:
    """Lluvia de destellos agudos que ascienden."""
    parts = []
    for i in range(28):
        start = i * 0.05 + _rng.uniform(0, 0.03)
        freq = 2000 + 120 * i + _rng.uniform(-150, 150)
        parts.append(
            (start, _tone(freq, 0.25) * _env(int(0.25 * RATE), 0.002, 0.06) * _rng.uniform(0.4, 1))
        )
    return _norm(_place(1.8, *parts))


def shimmer() -> Audio:
    t = _t(1.2)
    x = _mix(
        np.sin(2 * np.pi * f * t) * (1 + 0.5 * np.sin(2 * np.pi * (5 + i) * t))
        for i, f in enumerate((1760, 2217, 2637, 3520))
    )
    return _norm(x * np.sin(np.pi * t / t[-1]) ** 2)


def fanfare() -> Audio:
    notes = ((0.0, 523.3, 0.16), (0.17, 659.3, 0.16), (0.34, 784.0, 0.16), (0.51, 1046.5, 0.6))
    brass = (1.0, 0.7, 0.5, 0.35, 0.25, 0.15)
    parts = [(s, _tone(f, d, brass) * _env(int(d * RATE), 0.02, d)) for s, f, d in notes]
    return _norm(_place(1.2, *parts))


def chime() -> Audio:
    return _norm(_place(1.6, (0, _bell(1318.5, 1.2, 0.8)), (0.18, _bell(1760, 1.4, 0.9))))


def ding() -> Audio:
    return _norm(_bell(1568, 1.5, 1.0))


def applause() -> Audio:
    claps = []
    for _ in range(260):
        start = _rng.uniform(0, 2.6) ** 1.1
        c = _band(_noise(0.03), _rng.uniform(800, 1500), _rng.uniform(3000, 6000))
        claps.append((start, c * _env(len(c), 0.001, 0.008) * _rng.uniform(0.3, 1)))
    x = _place(3.2, *claps)
    k = np.linspace(0, 1, len(x))
    return _norm(x * np.minimum(1, k * 8) * np.minimum(1, (1 - k) * 3))


def _tom(freq: float) -> npt.NDArray[np.float64]:
    return _sweep(freq * 1.5, freq, 0.3) * _env(int(0.3 * RATE), 0.002, 0.1)


def _cymbal(seconds: float, decay: float) -> npt.NDArray[np.float64]:
    return _band(_noise(seconds), 5000, 16000) * _env(int(seconds * RATE), 0.002, decay)


def rimshot() -> Audio:
    """Ba-dum-tss."""
    return _norm(
        _place(
            1.6,
            (0, _tom(180)),
            (0.18, _tom(120)),
            (0.42, 0.8 * _cymbal(1.1, 0.35)),
            (0.42, 0.5 * _tom(200)),
        )
    )


def airhorn() -> Audio:
    blasts = []
    for start, d in ((0, 0.25), (0.32, 0.25), (0.64, 0.8)):
        x = _mix(_sweep(f * 0.97, f, d, "saw") for f in (466, 554, 698))
        blasts.append((start, x * _env(len(x), 0.01, 5) * np.minimum(1, (d - _t(d)) * 20)))
    return _norm(_place(1.5, *blasts))


def drumroll() -> Audio:
    t = _t(1.8)
    roll = (
        _band(_noise(1.8), 1500, 7000)
        * (0.6 + 0.4 * np.sin(2 * np.pi * 24 * t) ** 2)
        * np.linspace(0.3, 1, len(t))
    )
    return _norm(_place(3.0, (0, roll), (1.8, 1.4 * _cymbal(1.2, 0.5)), (1.8, _tom(90))))


def zap() -> Audio:
    """Rayo: chisporroteo y descarga descendente."""
    crackle = (
        _band(_noise(0.6), 1500, 12000)
        * (_rng.random(int(0.6 * RATE)) > 0.7)
        * _env(int(0.6 * RATE), 0.001, 0.25)
    )
    down = _sweep(1800, 90, 0.5, "saw") * _env(int(0.5 * RATE), 0.001, 0.2)
    return _norm(crackle + 0.8 * _place(0.6, (0, down)))


def glitch() -> Audio:
    parts = []
    for i in range(14):
        d = _rng.uniform(0.02, 0.07)
        f = float(_rng.choice((220, 330, 440, 880, 1320, 1760)))
        parts.append((i * 0.045, _sweep(f, f * _rng.uniform(0.5, 2), d, "square") * 0.6))
    x = _place(0.75, *parts)
    return _norm(np.round(x * 6) / 6)  # cuantizado: suena «digital»


def boom() -> Audio:
    """Fuegos artificiales: silbido que sube, estallido y crepitar."""
    whistle = _sweep(900, 2600, 0.6) * 0.3 * _env(int(0.6 * RATE), 0.05, 2)
    bang = (_band(_noise(0.9), 40, 2000) + 2 * _sweep(90, 35, 0.9)) * _env(
        int(0.9 * RATE), 0.002, 0.2
    )
    crackles = [
        (0.75 + _rng.uniform(0, 0.9), _band(_noise(0.01), 3000, 12000) * 0.5) for _ in range(60)
    ]
    return _norm(_place(1.8, (0, whistle), (0.6, bang), *crackles))


def twinkle() -> Audio:
    """«Ting»: arpegio agudo de guiño de anime."""
    notes = (2093, 2637, 3136, 4186)
    return _norm(
        _place(
            0.9, *((i * 0.06, _bell(f, 0.6, 0.5) * (0.6 + 0.1 * i)) for i, f in enumerate(notes))
        )
    )


def scan() -> Audio:
    """Escáner: zumbido con pitidos regulares."""
    t = _t(1.6)
    hum = (0.3 * np.sin(2 * np.pi * 120 * t) + 0.2 * _sweep(800, 1200, 1.6, "saw")) * np.sin(
        np.pi * t / t[-1]
    )
    beeps = [(i * 0.2, _tone(2400, 0.04) * 0.5) for i in range(8)]
    return _norm(hum + _place(1.6, *beeps))


def boing() -> Audio:
    t = _t(0.7)
    freq = 220 * (1 + 0.6 * np.exp(-t * 6) * np.sin(2 * np.pi * 14 * t))
    x = np.sin(2 * np.pi * np.cumsum(freq) / RATE)
    return _norm(x * _env(len(t), 0.005, 0.3))


def laugh() -> Audio:
    """Risa sintética «ja-ja-ja»."""
    parts = []
    for i in range(6):
        d = 0.13
        f = 260 - i * 12
        x = _tone(f, d, (1, 0.6, 0.4, 0.3, 0.2)) + 0.3 * _band(_noise(d), 500, 3000)
        parts.append((i * 0.19, x * np.sin(np.pi * _t(d) / d) ** 2))
    return _norm(_place(1.3, *parts))


SOUNDS: dict[str, tuple[str, Callable[[], Audio]]] = {
    "whoosh": ("Ráfaga", whoosh),
    "teleport": ("Teletransporte", teleport),
    "poof": ("Puf de humo", poof),
    "sparkle": ("Destellos", sparkle),
    "shimmer": ("Brillo", shimmer),
    "fanfare": ("Fanfarria", fanfare),
    "chime": ("Campanillas", chime),
    "ding": ("Ding", ding),
    "applause": ("Aplausos", applause),
    "rimshot": ("Ba-dum-tss", rimshot),
    "airhorn": ("Bocina", airhorn),
    "drumroll": ("Redoble", drumroll),
    "zap": ("Rayo", zap),
    "glitch": ("Glitch", glitch),
    "boom": ("Fuegos artificiales", boom),
    "twinkle": ("Ting", twinkle),
    "scan": ("Escáner", scan),
    "boing": ("Boing", boing),
    "laugh": ("Risas", laugh),
}


@cache
def render(name: str) -> Audio:
    return SOUNDS[name][1]()
