"""Escáner: tu imagen se congela y una línea de luz la recorre de arriba abajo; por donde
pasa te deshaces en recuadritos que se apagan uno a uno. Al volver, la línea sube desde
abajo y los recuadritos te reconstruyen."""

from __future__ import annotations

import cv2
import numpy as np

from gestocam.background import Masks
from gestocam.effects.base import (
    ROI,
    Direction,
    Effect,
    EffectParams,
    add_light,
    expand_roi,
    hide_person,
    smoothstep,
)
from gestocam.frame import Image
from gestocam.vision.types import Observation


class ScannerParams(EffectParams):
    duration_s: float = 3.0
    color: tuple[int, int, int] = (255, 225, 80)  # BGR cian
    line_px: int = 3
    tint: float = 0.3  # tinte del color del escáner sobre la imagen congelada
    band_px: int = 110  # franja de recuadritos por encima de la línea
    block_px: int = 12  # lado de cada recuadrito


class Scanner(Effect):
    name = "scanner"
    Params = ScannerParams
    params: ScannerParams

    def on_start(self) -> None:
        self._frozen: tuple[Image, np.ndarray, ROI] | None = None
        self._tint_cache: Image | None = None
        self._rand: np.ndarray | None = None  # umbral aleatorio fijo por recuadrito

    def _snapshot(self, frame: Image, masks: Masks) -> tuple[Image, np.ndarray, ROI] | None:
        """Al desaparecer, la persona se congela en la primera imagen; al volver se usa la
        imagen en vivo (la persona ya se ha movido)."""
        if masks.bbox is None:
            return self._frozen
        if self.ctx.direction is Direction.IN:
            return frame, masks.tight, masks.bbox
        if self._frozen is None:
            self._frozen = (frame.copy(), masks.tight.copy(), masks.bbox)
            self._tint_cache = None
        return self._frozen

    def _block_rand(self, gh: int, gw: int) -> np.ndarray:
        if self._rand is None or self._rand.shape[0] < gh or self._rand.shape[1] < gw:
            self._rand = self.ctx.rng.random((gh, gw)).astype(np.float32)
        return self._rand

    def _tinted(self, img: Image, roi: ROI, u: float) -> Image:
        """Recorte de la persona con el tinte del escáner y líneas de barrido. Al
        desaparecer (imagen congelada) se calcula una sola vez."""
        tint = self.params.tint * smoothstep(0.0, 0.08, u)  # entra enseguida, no en u = 0
        x0, y0, x1, y1 = roi
        crop = img[y0:y1, x0:x1]
        full = tint >= self.params.tint
        if full and self.ctx.direction is Direction.OUT and self._tint_cache is not None:
            return self._tint_cache
        if tint <= 0:
            return crop
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        color = np.asarray(self.params.color, np.float32) / 255
        colored = cv2.merge([cv2.convertScaleAbs(gray, alpha=float(c)) for c in color])
        out = cv2.addWeighted(crop, 1 - tint, colored, tint, 0)
        out[::3] = cv2.convertScaleAbs(
            out[::3], alpha=1 - 0.18 * tint / max(self.params.tint, 1e-6)
        )
        if full and self.ctx.direction is Direction.OUT:
            self._tint_cache = out
        return out

    def render(
        self, u: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        if masks is None:
            return frame
        snap = self._snapshot(frame, masks)
        if snap is None:
            return frame
        img, tight, box = snap
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = expand_roi(box, 6, (w, h))
        # franja de recuadritos proporcional a la persona; la línea baja hasta y1 + franja
        # para que al final (u = 1) se haya apagado el último recuadrito
        band = max(4, min(self.params.band_px, round(0.3 * (y1 - y0))))
        line_y = y0 + u * (y1 - y0 + band)  # u = 0: línea arriba, todo visible
        out = hide_person(frame, masks)  # la persona en vivo nunca se ve durante el escaneo

        # Persona (congelada) entera por debajo de la línea; por encima, una franja de
        # recuadritos que se van apagando al azar (antes cuanto más lejos de la línea).
        # Arriba de la franja ya solo queda el fondo.
        cell = max(2, self.params.block_px)
        sy0 = max(y0, int(line_y) - band)
        sy0 = y0 + ((sy0 - y0) // cell) * cell  # franja alineada con la rejilla
        if sy0 < y1:
            person = self._tinted(img, (x0, y0, x1, y1), u)[sy0 - y0 :]
            ph, pw = person.shape[:2]
            a = np.ascontiguousarray(tight[sy0:y1, x0:x1], dtype=np.float32)
            nb = int(np.clip(round(line_y) - sy0, 0, ph))  # filas de la franja
            if nb > 0:
                gh, gw = -(-nb // cell), -(-pw // cell)
                bh, bw = gh * cell, gw * cell
                rand = self._block_rand(h // cell + 2, w // cell + 2)
                r = rand[(sy0 // cell) : (sy0 // cell) + gh, (x0 // cell) : (x0 // cell) + gw]
                # distancia (0 en la línea, 1 en lo alto de la franja) de cada fila de bloques
                centers = sy0 + (np.arange(gh, dtype=np.float32) + 0.5) * cell
                dist = np.clip((line_y - centers) / band, 0.0, 1.0)[:, None]
                vis = (r > dist).astype(np.float32)
                # recuadritos: color medio del bloque, con borde oscuro y brillo al apagarse
                tile = np.zeros((bh, bw, 3), np.uint8)
                tile[:nb, :pw] = person[:nb]
                blocks = cv2.resize(tile, (gw, gh), interpolation=cv2.INTER_AREA)
                apad = np.zeros((bh, bw), np.float32)
                apad[:nb, :pw] = a[:nb]
                ablk = cv2.resize(apad, (gw, gh), interpolation=cv2.INTER_AREA)
                ablk = np.where(ablk > 0.35, 1.0, 0.0).astype(np.float32) * vis
                glow = np.clip(1.0 - (r - dist) * 4.0, 0.0, 1.0) * vis  # a punto de apagarse
                color = np.asarray(self.params.color, np.float32)
                lit = blocks.astype(np.float32) + glow[:, :, None] * color * 0.6
                big = cv2.resize(
                    np.clip(lit, 0, 255).astype(np.uint8),
                    (bw, bh),
                    interpolation=cv2.INTER_NEAREST,
                )[:nb, :pw]
                abig = cv2.resize(ablk, (bw, bh), interpolation=cv2.INTER_NEAREST)[:nb, :pw]
                grid = np.ones((cell,), np.float32)
                grid[-1] = 0.35  # separación entre recuadritos
                gy = np.tile(grid, gh)[:nb, None]
                gx = np.tile(grid, gw)[None, :pw]
                person = person.copy()
                person[:nb] = big
                a = a.copy()
                a[:nb] = abig * np.minimum(gy, gx)
            out[sy0:y1, x0:x1] = cv2.blendLinear(
                np.ascontiguousarray(person),
                np.ascontiguousarray(out[sy0:y1, x0:x1]),
                np.ascontiguousarray(a),
                np.float32(1.0) - a,
            )

        # Línea de luz con halo, algo más ancha que la persona.
        if 0.0 < u < 1.0:
            mx = (x1 - x0) // 6
            lx0, lx1 = max(0, x0 - mx), min(w, x1 + mx)
            ly = round(line_y)
            pad = 24
            ly0, ly1 = max(0, ly - pad), min(h, ly + pad + 1)
            if ly1 <= ly0 or lx1 <= lx0:
                return out
            light = np.zeros((ly1 - ly0, lx1 - lx0, 3), np.float32)
            core = max(1, self.params.line_px)
            yy = np.arange(ly0, ly1, dtype=np.float32)[:, None] - line_y
            xx = np.linspace(-1, 1, lx1 - lx0, dtype=np.float32)[None, :]
            fade_x = np.clip(1.4 - np.abs(xx) * 1.2, 0, 1)
            glow = np.exp(-((yy / core) ** 2)) * 1.6 + np.exp(-((yy / (core * 5)) ** 2)) * 0.5
            light += (glow * fade_x)[:, :, None] * np.asarray(self.params.color, np.float32)
            out = add_light(out, light, offset=(lx0, ly0))
        return out
