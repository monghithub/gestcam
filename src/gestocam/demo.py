"""--record-test: vídeo de demostración de cada efecto, sin cámara ni gestos.

Sin vídeo de entrada se usa una escena sintética (habitación y persona dibujadas por
código, con máscara y fondo exactos). Con --input se usa el vídeo con la segmentación
real de MediaPipe. Los efectos se disparan según un guion fijo."""

from __future__ import annotations

import logging
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from gestocam.background import BackgroundModel, MaskBuilder, Masks, mask_bbox
from gestocam.config import AppConfig
from gestocam.effects import REGISTRY
from gestocam.effects.manager import EffectManager, Presence
from gestocam.frame import Image
from gestocam.vision.types import FloatArray

log = logging.getLogger(__name__)


class SyntheticScene:
    """Habitación con estantería y ventana, y una persona que se balancea un poco."""

    def __init__(self, size: tuple[int, int], seed: int = 7) -> None:
        self.size = size
        w, h = size
        rng = np.random.default_rng(seed)
        ys = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        wall = np.array([150, 160, 170], np.float32) * (0.75 + 0.25 * (1 - ys))
        room = np.broadcast_to(wall, (h, w, 3)).copy()
        room += rng.normal(0, 3, room.shape).astype(np.float32)
        bg = np.clip(room, 0, 255).astype(np.uint8)
        cv2.rectangle(
            bg, (int(w * 0.06), int(h * 0.12)), (int(w * 0.3), int(h * 0.55)), (235, 225, 205), -1
        )  # ventana
        cv2.rectangle(
            bg,
            (int(w * 0.06), int(h * 0.12)),
            (int(w * 0.3), int(h * 0.55)),
            (90, 100, 110),
            max(2, h // 120),
        )
        sx0, sx1 = int(w * 0.68), int(w * 0.95)
        cv2.rectangle(bg, (sx0, int(h * 0.1)), (sx1, int(h * 0.9)), (40, 60, 85), -1)
        for k in range(4):
            y = int(h * (0.16 + 0.19 * k))
            x = sx0 + 6
            while x < sx1 - 12:
                bw = int(rng.integers(8, 20)) * h // 720 + 4
                col = tuple(int(c) for c in rng.integers(40, 220, 3))
                cv2.rectangle(bg, (x, y), (x + bw, y + int(h * 0.14)), col, -1)
                x += bw + 2
        cv2.rectangle(bg, (0, int(h * 0.88)), (w, h), (70, 85, 100), -1)  # mesa
        self.background = bg

    def frame(self, t: float) -> tuple[Image, FloatArray]:
        w, h = self.size
        s = 2  # dibujo a doble resolución para bordes suaves
        mask = np.zeros((h * s, w * s), np.uint8)
        cx = w * s * (0.5 + 0.02 * math.sin(t * 1.3))
        cy = h * s * (0.36 + 0.005 * math.sin(t * 2.1))
        r = h * s * 0.13
        cv2.ellipse(mask, (int(cx), int(cy)), (int(r * 0.82), int(r)), 0, 0, 360, 255, -1)
        cv2.rectangle(
            mask,
            (int(cx - r * 0.3), int(cy + r * 0.8)),
            (int(cx + r * 0.3), int(cy + r * 1.4)),
            255,
            -1,
        )
        body = np.array(
            [
                [cx - r * 2.0, h * s],
                [cx - r * 1.7, cy + r * 1.6],
                [cx - r * 0.6, cy + r * 1.25],
                [cx + r * 0.6, cy + r * 1.25],
                [cx + r * 1.7, cy + r * 1.6],
                [cx + r * 2.0, h * s],
            ],
            np.int32,
        )
        cv2.fillPoly(mask, [body], 255)
        m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        img = self.background.astype(np.float32)
        person = np.empty_like(img)
        yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        person[:] = np.where(yy < (cy + r * 1.1) / (h * s), 1, 0)[:, :, None] * [
            110,
            150,
            205,
        ] + np.where(yy >= (cy + r * 1.1) / (h * s), 1, 0)[:, :, None] * [150, 70, 40]
        img = img * (1 - m[:, :, None]) + person * m[:, :, None]
        return np.clip(img, 0, 255).astype(np.uint8), m


@dataclass
class DemoReport:
    frames: int = 0
    seconds: float = 0.0
    render_ms: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))

    def summary(self) -> str:
        lines = [
            f"{self.frames} fotogramas ({self.seconds:.1f} s de vídeo)",
            "Coste de render por efecto (ms, media / p95):",
        ]
        for name, v in self.render_ms.items():
            a = np.array(v)
            lines.append(f"  {name:22s} {a.mean():6.1f} / {np.percentile(a, 95):6.1f}")
        return "\n".join(lines)


def build_script(cfg: AppConfig) -> list[tuple[str, str]]:
    """Guion: (acción, efecto). Cada efecto de desaparición: salir, quedarse fuera, volver."""
    script: list[tuple[str, str]] = []
    for name in dict.fromkeys(cfg.effects.vanish.values()):
        script += [("vanish", name), ("absent", name), ("return", name), ("present", name)]
    for name in dict.fromkeys(cfg.effects.reactions.values()):
        script.append(("react", name))
    return script


def record_test(
    cfg: AppConfig, out_path: Path, input_video: Path | None = None, fps: float = 30.0
) -> DemoReport:
    size = (cfg.output.width, cfg.output.height)
    manager = EffectManager(cfg.effects, size, seed=0)
    builder = MaskBuilder(cfg.background)
    background = BackgroundModel(cfg.background, size)
    scene = None
    cap = None
    inference = None
    if input_video is None:
        scene = SyntheticScene(size)
        background.set_plate(scene.background)
    else:
        from gestocam.vision.inference import VisionInference

        cap = cv2.VideoCapture(str(input_video))
        if not cap.isOpened():
            raise FileNotFoundError(input_video)
        inference = VisionInference(cfg.vision, cfg.performance)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter.fourcc(*"mp4v"), fps, size)
    report = DemoReport()
    dt = 1.0 / fps
    t = 0.0

    def next_frame() -> tuple[Image, FloatArray | None]:
        if scene is not None:
            return scene.frame(t)
        assert cap is not None and inference is not None
        ok, img = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, img = cap.read()
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        obs = inference.run(img, t, want_mask=True)
        return img, obs.person_mask

    def step(label: str) -> Presence:
        nonlocal t
        img, conf = next_frame()
        person, tight = builder.build(conf, size)
        masks = Masks(
            person, tight, background.plate_for(img, person), mask_bbox(person, 0.01, pad=2)
        )
        t0 = time.perf_counter()
        out = manager.render(dt, img, masks, None)
        report.render_ms[label].append((time.perf_counter() - t0) * 1000)
        out = out.copy()
        cv2.putText(
            out,
            label,
            (16, size[1] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            size[1] / 900,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(out)
        report.frames += 1
        t += dt
        return manager.state

    try:
        for _ in range(int(fps * 0.8)):
            step("presente")
        for action, name in build_script(cfg):
            duration = REGISTRY[name](
                REGISTRY[name].Params.model_validate(cfg.effects.params.get(name, {}))
            ).params.duration_s
            if action == "vanish":
                manager.vanish(name)
                while step(name) is Presence.DESAPARECIENDO:
                    pass
            elif action == "absent":
                for _ in range(int(fps * 0.8)):
                    step(f"{name} (ausente)")
            elif action == "return":
                manager.reappear()
                while step(f"{name} (vuelta)") is Presence.APARECIENDO:
                    pass
            elif action == "present":
                for _ in range(int(fps * 0.6)):
                    step("presente")
            elif action == "react":
                manager.react(name, (size[0] / 2, size[1] * 0.6))
                for _ in range(int(fps * (duration + 0.2))):
                    step(name)
    finally:
        writer.release()
        if cap is not None:
            cap.release()
        if inference is not None:
            inference.close()
    report.seconds = report.frames / fps
    return report
