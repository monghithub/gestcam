"""Sistema de partículas propio y vectorizado con NumPy (sin bucles por partícula en la
física). Lo usan el polvo de estrellas, el confeti y los corazones."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]


def splat(
    layer: F32, xs: npt.ArrayLike, ys: npt.ArrayLike, colors: npt.ArrayLike, soft: bool = True
) -> None:
    """Suma partículas puntuales a una capa de luz (H, W, 3). Con `soft`, cada partícula
    reparte su luz en una cruz de 5 píxeles (parece más redonda y no parpadea)."""
    h, w = layer.shape[:2]
    x = np.rint(np.asarray(xs, dtype=np.float32)).astype(np.int64)
    y = np.rint(np.asarray(ys, dtype=np.float32)).astype(np.int64)
    c = np.asarray(colors, dtype=np.float32).reshape(-1, 3)
    offsets = (
        ((0, 0, 1.0), (1, 0, 0.5), (-1, 0, 0.5), (0, 1, 0.5), (0, -1, 0.5))
        if soft
        else ((0, 0, 1.0),)
    )
    ys_parts, xs_parts, w_parts = [], [], []
    for dx, dy, wgt in offsets:
        xx, yy = x + dx, y + dy
        ok = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        ys_parts.append(yy[ok])
        xs_parts.append(xx[ok])
        w_parts.append(c[ok] * wgt)
    # Una sola llamada a np.add.at (suma bien las partículas que caen en el mismo píxel).
    np.add.at(layer, (np.concatenate(ys_parts), np.concatenate(xs_parts)), np.concatenate(w_parts))


class ParticleSystem:
    """Partículas con posición, velocidad, edad, vida, tamaño, giro y color."""

    def __init__(self) -> None:
        self.pos = np.zeros((0, 2), np.float32)
        self.vel = np.zeros((0, 2), np.float32)
        self.age = np.zeros(0, np.float32)
        self.life = np.zeros(0, np.float32)
        self.size = np.zeros(0, np.float32)
        self.angle = np.zeros(0, np.float32)
        self.spin = np.zeros(0, np.float32)
        self.phase = np.zeros(0, np.float32)
        self.color = np.zeros((0, 3), np.float32)

    def __len__(self) -> int:
        return int(self.age.shape[0])

    def spawn(
        self,
        pos: F32,
        vel: F32,
        life: F32,
        size: F32,
        color: F32,
        delay: F32 | None = None,
        spin: F32 | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Añade partículas. `delay` (s) retrasa su nacimiento (edad negativa)."""
        n = len(pos)
        rng = rng or np.random.default_rng()
        self.pos = np.concatenate([self.pos, np.asarray(pos, np.float32)])
        self.vel = np.concatenate([self.vel, np.asarray(vel, np.float32)])
        age = -np.asarray(delay, np.float32) if delay is not None else np.zeros(n, np.float32)
        self.age = np.concatenate([self.age, age])
        self.life = np.concatenate([self.life, np.asarray(life, np.float32)])
        self.size = np.concatenate([self.size, np.asarray(size, np.float32)])
        self.angle = np.concatenate([self.angle, rng.uniform(0, 2 * np.pi, n).astype(np.float32)])
        sp = spin if spin is not None else np.zeros(n, np.float32)
        self.spin = np.concatenate([self.spin, np.asarray(sp, np.float32)])
        self.phase = np.concatenate([self.phase, rng.uniform(0, 2 * np.pi, n).astype(np.float32)])
        self.color = np.concatenate([self.color, np.asarray(color, np.float32).reshape(-1, 3)])

    @property
    def born(self) -> npt.NDArray[np.bool_]:
        return self.age >= 0

    @property
    def alive(self) -> npt.NDArray[np.bool_]:
        return self.born & (self.age < self.life)

    @property
    def life_fraction(self) -> F32:
        return np.clip(self.age / np.maximum(self.life, 1e-6), 0, 1).astype(np.float32)

    def step(
        self,
        dt: float,
        gravity: tuple[float, float] = (0.0, 0.0),
        drag: float = 0.0,
        sway: float = 0.0,
        sway_freq: float = 2.0,
    ) -> None:
        """Integra un paso: gravedad, rozamiento y balanceo lateral (solo las nacidas)."""
        born = (self.age >= 0)[:, None]
        acc = np.asarray(gravity, np.float32)[None, :]
        if sway:
            side = sway * np.sin(self.age * sway_freq * 2 * np.pi + self.phase)
            acc = acc + np.stack([side, np.zeros_like(side)], axis=1)
        self.vel = np.where(born, (self.vel + acc * dt) * (1.0 - drag * dt), self.vel)
        self.pos = np.where(born, self.pos + self.vel * dt, self.pos)
        self.angle = np.where(born[:, 0], self.angle + self.spin * dt, self.angle)
        self.age = self.age + dt

    def prune(self) -> None:
        """Elimina las partículas que ya han muerto."""
        keep = self.age < self.life
        for name in ("pos", "vel", "age", "life", "size", "angle", "spin", "phase", "color"):
            setattr(self, name, getattr(self, name)[keep])
