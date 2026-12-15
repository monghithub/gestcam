"""Capa de depuración (--overlay): landmarks, frente y gesto en curso."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2

from gestocam.frame import Image
from gestocam.gestures.geometry import CONNECTIONS
from gestocam.vision.types import Observation

if TYPE_CHECKING:
    from gestocam.gestures.classifier import Classification
    from gestocam.gestures.state_machine import GestureStateMachine

_GREEN, _CYAN, _AMBER, _WHITE = (80, 220, 80), (230, 200, 40), (0, 170, 255), (255, 255, 255)


def draw_overlay(
    img: Image,
    obs: Observation,
    cls: Classification,
    state: GestureStateMachine,
    mirror: bool = False,
    forehead_offset: float = 0.7,
) -> None:
    h, w = img.shape[:2]

    def px(x: float, y: float) -> tuple[int, int]:
        return round((1 - x if mirror else x) * w), round(y * h)

    for hand in obs.hands:
        pts = [px(float(p[0]), float(p[1])) for p in hand.landmarks]
        for a, b in CONNECTIONS:
            cv2.line(img, pts[a], pts[b], _GREEN, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, p, 3, _WHITE, -1, cv2.LINE_AA)
    if obs.face is not None:
        k = obs.face.keypoints
        eyes = (k[0] + k[1]) / 2
        fh = eyes + forehead_offset * (eyes - k[3])
        cv2.circle(img, px(float(fh[0]), float(fh[1])), 6, _CYAN, 2, cv2.LINE_AA)

    label: str = state.current or "-"
    if state.in_cooldown:
        label += " (enfriamiento)"
    cv2.putText(
        img, f"gesto: {label}", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, _WHITE, 2, cv2.LINE_AA
    )
    if cls.matches:
        cv2.putText(
            img,
            "coincide: " + ", ".join(cls.matches),
            (16, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            _WHITE,
            1,
            cv2.LINE_AA,
        )
    bar = int(200 * state.progress)
    cv2.rectangle(img, (16, 72), (216, 84), _WHITE, 1)
    if bar:
        cv2.rectangle(img, (16, 72), (16 + bar, 84), _AMBER, -1)
