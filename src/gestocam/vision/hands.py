"""Detección de manos (MediaPipe HandLandmarker, modo vídeo)."""

from __future__ import annotations

from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from gestocam.vision.types import Hand


class HandTracker:
    def __init__(
        self,
        model: Path,
        num_hands: int = 2,
        min_detection: float = 0.5,
        min_presence: float = 0.5,
        min_tracking: float = 0.5,
    ) -> None:
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection,
            min_hand_presence_confidence=min_presence,
            min_tracking_confidence=min_tracking,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, image: mp.Image, timestamp_ms: int) -> list[Hand]:
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        hands = []
        for lms, handed in zip(result.hand_landmarks, result.handedness, strict=False):
            pts = np.array([(p.x, p.y, p.z) for p in lms], dtype=np.float32)
            cat = handed[0] if handed else None
            hands.append(
                Hand(
                    pts,
                    (cat.category_name or "Unknown") if cat else "Unknown",
                    float(cat.score or 0.0) if cat else 0.0,
                )
            )
        return hands

    def close(self) -> None:
        self._landmarker.close()
