"""Procesador principal: inferencia -> gestos -> efectos -> imagen de salida."""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable
from typing import Protocol

import cv2
import numpy as np

from gestocam.actions import Action
from gestocam.audio.player import SoundPlayer
from gestocam.background import BackgroundModel, MaskBuilder, Masks, mask_bbox
from gestocam.config import FACE_GESTURES, AppConfig, GestureName, GesturesConfig
from gestocam.effects.manager import EffectManager, Presence
from gestocam.frame import Frame, Image
from gestocam.gestures.classifier import Classification, GestureClassifier, Match
from gestocam.gestures.state_machine import GestureEvent, GestureStateMachine
from gestocam.live_status import StatusWriter
from gestocam.overlay import draw_overlay
from gestocam.vision.types import FloatArray, Observation

log = logging.getLogger(__name__)


class Inference(Protocol):
    def run(
        self,
        img: Image,
        t: float,
        timings: dict[str, float] | None = None,
        want_mask: bool = False,
    ) -> Observation: ...

    def segment_last(self, timings: dict[str, float] | None = None) -> FloatArray | None: ...

    def report(self, process_s: float, dt: float) -> None: ...

    def close(self) -> None: ...


def watched_gestures(cfg: AppConfig) -> set[GestureName]:
    """Gestos que se evalúan: activados y con algo asignado (efecto o regreso)."""
    eff = cfg.effects
    assigned: set[GestureName] = set(eff.vanish) | set(eff.reactions)
    if eff.return_gesture:
        assigned.add(eff.return_gesture)
    return {g for g in cfg.gestures.enabled if g in assigned}


def needs_expressions(cfg: AppConfig) -> bool:
    """¿Hace falta FaceLandmarker? Solo si se vigila algún gesto de cara."""
    return bool(watched_gestures(cfg) & FACE_GESTURES)


class GestureEngine:
    """Clasificador por fotograma + máquina de estados de confirmación."""

    def __init__(self, cfg: GesturesConfig) -> None:
        self.classifier = GestureClassifier(cfg)
        self.state = GestureStateMachine(
            cfg.hold_s,
            cfg.min_frames,
            cfg.grace_frames,
            cfg.cooldown_s,
            max_speed=cfg.max_speed,
        )

    def update(self, obs: Observation) -> tuple[Classification, GestureEvent | None]:
        cls = self.classifier.classify(obs)
        return cls, self.state.update(cls.gesture, obs.t, cls.match)


def anchor_px(
    match: Match | None, aspect: float, size: tuple[int, int]
) -> tuple[float, float] | None:
    if match is None:
        return None
    return float(match.anchor[0]) / aspect * size[0], float(match.anchor[1]) * size[1]


class VisionProcessor:
    def __init__(
        self,
        cfg: AppConfig,
        inference: Inference,
        overlay: bool = False,
        on_event: Callable[[GestureEvent], None] | None = None,
        status: StatusWriter | None = None,
        sounds: SoundPlayer | None = None,
    ) -> None:
        self._cfg = cfg
        self._inference = inference
        self.size = (cfg.output.width, cfg.output.height)
        self.sounds = sounds
        self.effects = EffectManager(
            cfg.effects,
            self.size,
            on_start=self._effect_started if sounds else None,
        )
        self._actions: deque[Action] = deque()
        # Solo se evalúan los gestos que tienen algo asignado.
        enabled = [g for g in cfg.gestures.enabled if g in self.effects.gestures]
        self.engine = GestureEngine(cfg.gestures.model_copy(update={"enabled": enabled}))
        self.background = BackgroundModel(cfg.background, self.size)
        self.masks = MaskBuilder(cfg.background)
        self._overlay = overlay
        self._on_event = on_event
        self._status = status
        self.events: list[GestureEvent] = []
        self._last_t: float | None = None
        self._capture_requested = False
        self._bg_view_request: float | None = None
        self._bg_view_until = -1.0

    def _effect_started(self, name: str, _direction: object) -> None:
        if self.sounds is not None:
            self.sounds.play_for_effect(name)

    def request_background_capture(self) -> None:
        self._capture_requested = True

    def request_action(self, action: Action) -> None:
        """Encola una acción sin gesto (tecla o consola); se aplica en el próximo
        fotograma, desde el hilo de procesado. Se puede llamar desde cualquier hilo."""
        self._actions.append(action)

    def _apply_actions(self) -> None:
        while self._actions:
            action = self._actions.popleft()
            before = self.effects.state
            acted = False
            if action.kind == "effect":
                acted = self.effects.trigger(action.arg)
            elif action.kind == "return":
                acted = self.effects.request_return()
            elif action.kind == "background":
                self.request_background_capture()
                acted = True
            elif action.kind == "sound" and self.sounds is not None:
                acted = self.sounds.play(action.arg)
            log.info("Acción %s%s", action.text, "" if acted else " (sin efecto)")
            if self._status is not None:
                if action.kind in ("effect", "return"):
                    desc = self._describe_action(acted, before)
                else:
                    desc = "hecho" if acted else None
                self._status.event(action.text, desc, source="action")

    def toggle_background_view(self, seconds: float = 4.0) -> None:
        """Muestra (o deja de mostrar) en la vista previa el fondo que se usaría al
        desaparecer. Nunca se publica en la cámara virtual."""
        self._bg_view_request = seconds

    def process(self, frame: Frame) -> Image:
        t_start = time.perf_counter()
        t = frame.t_capture
        dt = 0.0 if self._last_t is None else min(max(t - self._last_t, 0.0), 0.2)
        self._last_t = t
        if self._actions:
            self._apply_actions()
        if self._capture_requested:
            self.background.start_capture(t)
            self._capture_requested = False
        capturing = self.background.capture is not None
        if self._bg_view_request is not None:
            showing = t < self._bg_view_until
            self._bg_view_until = -1.0 if showing else t + self._bg_view_request
            self._bg_view_request = None
            if not showing:
                log.info("Fondo de desaparición: %s", self.background.source)
        bg_view = t < self._bg_view_until
        # Sin fondo guardado, el desenfocado se calcula a partir de la máscara de persona.
        bg_needs_mask = bg_view and not self.background.has_plate

        want_mask = (
            self.effects.needs_mask
            or self.engine.state.current is not None
            or capturing
            or bg_needs_mask
        )
        obs = self._inference.run(frame.image, t, frame.timings, want_mask=want_mask)
        t0 = time.perf_counter()
        cls, event = self.engine.update(obs)
        frame.timings["gestures"] = time.perf_counter() - t0
        if event is not None:
            log.info("Gesto confirmado: %s", event.gesture)
            self.events.append(event)
            before = self.effects.state
            acted = self.effects.on_gesture(
                event.gesture, anchor_px(cls.match, obs.aspect, self.size)
            )
            if self._status is not None:
                self._status.event(event.gesture, self._describe_action(acted, before))
            if self._on_event is not None:
                self._on_event(event)

        img = frame.image
        if (img.shape[1], img.shape[0]) != self.size:
            img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)

        t1 = time.perf_counter()
        masks: Masks | None = None
        person = None
        if self.effects.needs_mask or capturing or bg_needs_mask:
            conf = obs.person_mask
            if conf is None:
                conf = self._inference.segment_last(frame.timings)
            person, tight = self.masks.build(conf, self.size)
            if self.effects.needs_mask:
                plate = self.background.plate_for(img, person)
                masks = Masks(person, tight, plate, mask_bbox(person, 0.01, pad=2))
        else:
            self.masks.reset()
        if capturing:
            self.background.feed_capture(img, t, person)

        out = self.effects.render(dt, img, masks, obs)
        frame.timings["effects"] = time.perf_counter() - t1

        cap = self.background.capture
        if cap is not None and cap.remaining(t) > 0:
            out = out.copy()
            cv2.putText(
                out,
                f"Sal de plano: {cap.remaining(t):.0f}",
                (16, out.shape[0] - 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        if self._cfg.output.mirror:
            out = cv2.flip(out, 1)
        frame.preview = None
        if self._overlay:  # solo en la vista previa: la cámara virtual sale limpia
            view = out.copy()
            frame.preview = view
            draw_overlay(
                view,
                obs,
                cls,
                self.engine.state,
                self._cfg.output.mirror,
                self._cfg.gestures.thresholds.forehead_offset,
            )
            if self.effects.state is not Presence.PRESENTE:
                cv2.putText(
                    view,
                    self.effects.state.value,
                    (16, 112),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 170, 255),
                    2,
                    cv2.LINE_AA,
                )
        if bg_view:
            frame.preview = self._background_view(img, person)
        self._inference.report(time.perf_counter() - t_start, dt)
        if self._status is not None:
            self._publish_status(obs, cls)
        return out

    def _describe_action(self, acted: bool, before: Presence) -> str | None:
        if not acted:
            return None
        if self.effects.state is not before:
            name = self.effects.effect.name if self.effects.effect else "?"
            verb = "desaparece" if self.effects.state is Presence.DESAPARECIENDO else "reaparece"
            return f"{verb} ({name})"
        return f"reacción ({self.effects.reactions[-1].name})" if self.effects.reactions else None

    def _publish_status(self, obs: Observation, cls: Classification) -> None:
        assert self._status is not None
        state = self.engine.state
        self._status.frame(
            presence=self.effects.state.value,
            effect=self.effects.effect.name if self.effects.effect else None,
            gesture=state.current,
            progress=round(state.progress, 2),
            cooldown=state.in_cooldown,
            speed=round(state.speed, 2),
            matches=list(cls.matches),
            hands=[h.handedness for h in obs.hands],
            face=obs.face is not None,
            background=self.background.source,
            capturing_background=self.background.capture is not None,
            watched=list(self.engine.classifier.order),
            expression=None
            if obs.expression is None
            else {
                "blink_left": round(obs.expression.blink_left, 2),
                "blink_right": round(obs.expression.blink_right, 2),
                "jaw_open": round(obs.expression.jaw_open, 2),
                "brow_up": round(obs.expression.brow_up, 2),
            },
        )

    def _background_view(self, img: Image, person: np.ndarray | None) -> Image:
        plate = self.background.plate
        if plate is not None:
            view = plate.copy()
        else:  # fondo desenfocado: se reconstruye ocultando a la persona
            empty = np.zeros(img.shape[:2], np.float32)
            view = self.background.plate_for(img, person if person is not None else empty)
        if self._cfg.output.mirror:
            view = cv2.flip(view, 1)
        for i, text in enumerate(
            (f"Fondo: {self.background.source}", "Solo en la vista previa ('f' para cerrar)")
        ):
            org = (16, 36 + 30 * i)
            cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(
                view, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
            )
        return view

    def close(self) -> None:
        self._inference.close()
