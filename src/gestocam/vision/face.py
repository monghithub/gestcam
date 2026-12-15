"""Detección de cara (MediaPipe FaceDetector, BlazeFace de corto alcance)."""

from __future__ import annotations

from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from gestocam.vision.types import Face


class FaceTracker:
    def __init__(self, model: Path, min_detection: float = 0.5) -> None:
        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            min_detection_confidence=min_detection,
        )
        self._detector = vision.FaceDetector.create_from_options(options)

    def detect(self, image: mp.Image, timestamp_ms: int) -> Face | None:
        """Devuelve la cara de mayor tamaño (la persona en primer plano)."""
        result = self._detector.detect_for_video(image, timestamp_ms)
        best = None
        for det in result.detections:
            bb = det.bounding_box
            if bb is None or len(det.keypoints) < 6:
                continue
            if best is None or bb.width * bb.height > best[0].width * best[0].height:
                best = (bb, det)
        if best is None:
            return None
        bb, det = best
        w, h = image.width, image.height
        kps = np.array([(k.x, k.y) for k in det.keypoints[:6]], dtype=np.float32)
        score = det.categories[0].score if det.categories else 1.0
        return Face(
            (bb.origin_x / w, bb.origin_y / h, bb.width / w, bb.height / h),
            kps,
            float(score or 0.0),
        )

    def close(self) -> None:
        self._detector.close()
