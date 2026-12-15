"""Máscara de persona (MediaPipe ImageSegmenter, modelo selfie)."""

from __future__ import annotations

from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from gestocam.vision.types import FloatArray


class PersonSegmenter:
    def __init__(self, model: Path) -> None:
        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)

    def segment(self, image: mp.Image, timestamp_ms: int) -> FloatArray:
        """Confianza de persona por píxel, (H, W) float32 en [0, 1], al tamaño de entrada."""
        result = self._segmenter.segment_for_video(image, timestamp_ms)
        mask = result.confidence_masks[0].numpy_view()
        return np.ascontiguousarray(mask.reshape(mask.shape[:2]), dtype=np.float32)

    def close(self) -> None:
        self._segmenter.close()
