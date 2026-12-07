"""MediaPipe Face Landmarker blendshape observations for server-side liveness.

The task model supplies eyeBlinkLeft/eyeBlinkRight scores in [0, 1]. This module
stores no images and makes no authentication decision; app.py owns session state.
"""
from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

import cv2
import mediapipe as mp
import numpy as np

import config


@dataclass(frozen=True)
class BlinkObservation:
    face_count: int
    left_score: float | None = None
    right_score: float | None = None


class BlinkDetector:
    def __init__(self):
        self.landmarker = None
        self._lock = Lock()  # A task instance is never entered concurrently.

    @property
    def loaded(self) -> bool:
        return self.landmarker is not None

    def load(self) -> None:
        if not config.FACE_LANDMARKER_MODEL_PATH.is_file():
            raise RuntimeError(f"Face Landmarker model not found: {config.FACE_LANDMARKER_MODEL_PATH}")
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(config.FACE_LANDMARKER_MODEL_PATH)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=2,
            min_face_detection_confidence=0.6,
            min_face_presence_confidence=0.6,
            output_face_blendshapes=True,
        )
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None

    def inspect(self, image_bytes: bytes) -> BlinkObservation:
        if self.landmarker is None:
            raise RuntimeError("Face Landmarker is unavailable")
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid image")
        rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        media_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with self._lock:
            result = self.landmarker.detect(media_image)
        face_count = len(result.face_landmarks)
        if face_count != 1:
            return BlinkObservation(face_count=face_count)
        if not result.face_blendshapes or len(result.face_blendshapes) != 1:
            raise RuntimeError("Face Landmarker returned no blendshapes")
        scores = {category.category_name: float(category.score) for category in result.face_blendshapes[0]}
        try:
            return BlinkObservation(1, scores["eyeBlinkLeft"], scores["eyeBlinkRight"])
        except KeyError as exc:
            raise RuntimeError("Face Landmarker model lacks eye blink blendshapes") from exc
