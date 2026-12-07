"""All image decoding, face quality checks, embeddings, and matching live here.

SAFE TO EDIT: thresholds belong in config.py, not this file.
INTERNAL—usually don't edit: model loading/inference and vector validation.
"""
from __future__ import annotations

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface.app.common import Face
from threading import RLock
from time import perf_counter
import config


class FaceError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class FaceEngine:
    def __init__(self):
        self.app: FaceAnalysis | None = None
        self.detector_app: FaceAnalysis | None = None
        self._identity_lock = RLock()
        self._detector_lock = RLock()

    @property
    def loaded(self) -> bool:
        return self.app is not None and self.detector_app is not None

    def load(self) -> None:
        """Load once at application startup from the project-local model directory."""
        model_dir = config.MODEL_ROOT / config.MODEL_NAME
        if not model_dir.is_dir():
            raise RuntimeError(f"Local model directory not found: {model_dir}")
        # InsightFace appends "models/<name>" to root. MODEL_ROOT itself points to
        # D:/camera_env/models, so pass its parent to reach the existing local files.
        common = {"name": config.MODEL_NAME, "root": str(config.MODEL_ROOT.parent), "providers": ["CPUExecutionProvider"]}
        self.app = FaceAnalysis(**common, allowed_modules=["detection", "recognition"])
        self.app.prepare(ctx_id=-1, det_size=(config.FACE_DETECTION_SIZE, config.FACE_DETECTION_SIZE))
        # Status and MiniFASNet crops use a separate detector session/lock so
        # they never queue behind the identity recognizer.
        self.detector_app = FaceAnalysis(**common, allowed_modules=["detection"])
        self.detector_app.prepare(ctx_id=-1, det_size=(config.FACE_DETECTION_SIZE, config.FACE_DETECTION_SIZE))

    def extract_embedding(self, image_bytes: bytes) -> np.ndarray:
        return self.extract_embedding_with_timings(image_bytes)[0]

    def extract_embedding_with_timings(self, image_bytes: bytes) -> tuple[np.ndarray, float, float]:
        if not self.app:
            raise RuntimeError("Face model is not loaded")
        encoded = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            raise FaceError("INVALID_IMAGE", "The uploaded frame is not a valid image")
        detection_started = perf_counter()
        with self._identity_lock:
            boxes, keypoints = self.app.det_model.detect(image, max_num=0, metric="default")
        detection_ms = (perf_counter() - detection_started) * 1000.0
        if len(boxes) == 0:
            raise FaceError("NO_FACE", "No face found. Look toward the camera.")
        if len(boxes) > 1:
            raise FaceError("MULTIPLE_FACES", "Only one person may be visible.")
        x1, y1, x2, y2, score = boxes[0]
        if float(score) < config.MIN_DETECTION_SCORE:
            raise FaceError("LOW_QUALITY", "Face detection confidence is too low.")
        if min(x2 - x1, y2 - y1) < config.MIN_FACE_SIZE:
            raise FaceError("FACE_TOO_SMALL", "Move closer to the camera.")
        # Blur is measured only inside the detected face, avoiding background influence.
        h, w = image.shape[:2]
        ix1, iy1, ix2, iy2 = map(int, (x1, y1, x2, y2))
        crop = image[max(0, iy1):min(h, iy2), max(0, ix1):min(w, ix2)]
        if crop.size == 0 or cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < config.BLUR_THRESHOLD:
            raise FaceError("LOW_QUALITY", "The frame is blurry. Hold still and try again.")
        face = Face(bbox=np.asarray([x1, y1, x2, y2]), kps=keypoints[0] if keypoints is not None else None, det_score=float(score))
        recognition = self.app.models.get("recognition")
        if recognition is None:
            raise RuntimeError("Buffalo recognition model is unavailable")
        recognition_started = perf_counter()
        with self._identity_lock:
            recognition.get(image, face)
        recognition_ms = (perf_counter() - recognition_started) * 1000.0
        vector = np.asarray(face.normed_embedding, dtype=np.float32)
        if vector.shape != (512,) or not np.isfinite(vector).all():
            raise RuntimeError("Model returned an invalid embedding")
        # Re-normalize defensively so dot products remain cosine similarities.
        norm = float(np.linalg.norm(vector))
        if norm <= 0:
            raise RuntimeError("Model returned a zero embedding")
        return vector / norm, detection_ms, recognition_ms

    def prepare_login_frame(self, image_bytes: bytes) -> tuple[np.ndarray, Face]:
        """Decode and validate exactly one face before parallel login inference."""
        if not self.detector_app:
            raise RuntimeError("Face model is not loaded")
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise FaceError("INVALID_IMAGE", "The uploaded frame is not a valid image")
        with self._detector_lock:
            boxes, keypoints = self.detector_app.det_model.detect(image, max_num=0, metric="default")
        if len(boxes) == 0:
            raise FaceError("NO_FACE", "No face found. Look toward the camera.")
        if len(boxes) > 1:
            raise FaceError("MULTIPLE_FACES", "Only one person may be visible.")
        x1, y1, x2, y2, score = boxes[0]
        if float(score) < config.MIN_DETECTION_SCORE:
            raise FaceError("LOW_QUALITY", "Face detection confidence is too low.")
        if min(x2 - x1, y2 - y1) < config.MIN_FACE_SIZE:
            raise FaceError("FACE_TOO_SMALL", "Move closer to the camera.")
        h, w = image.shape[:2]
        crop = image[max(0, int(y1)):min(h, int(y2)), max(0, int(x1)):min(w, int(x2))]
        if crop.size == 0 or cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < config.BLUR_THRESHOLD:
            raise FaceError("LOW_QUALITY", "The frame is blurry. Hold still and try again.")
        kps = keypoints[0] if keypoints is not None else None
        return image, Face(bbox=np.asarray([x1, y1, x2, y2]), kps=kps, det_score=float(score))

    def extract_prepared_embedding(self, image: np.ndarray, face: Face) -> np.ndarray:
        """Run Buffalo recognition for a face already detected in this frame."""
        if not self.app:
            raise RuntimeError("Face model is not loaded")
        recognition = self.app.models.get("recognition")
        if recognition is None:
            raise RuntimeError("Buffalo recognition model is unavailable")
        with self._identity_lock:
            recognition.get(image, face)
        vector = np.asarray(face.normed_embedding, dtype=np.float32)
        if vector.shape != (512,) or not np.isfinite(vector).all():
            raise RuntimeError("Model returned an invalid embedding")
        norm = float(np.linalg.norm(vector))
        if norm <= 0:
            raise RuntimeError("Model returned a zero embedding")
        return vector / norm

    def inspect_frame(self, image_bytes: bytes) -> dict:
        """Run only Buffalo's detector—no recognition embedding is calculated."""
        if not self.detector_app:
            raise RuntimeError("Face model is not loaded")
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise FaceError("INVALID_IMAGE", "The webcam frame is invalid.")
        with self._detector_lock:
            boxes, _ = self.detector_app.det_model.detect(image, max_num=0, metric="default")
        count = len(boxes)
        if count == 0:
            return {"face_count": 0, "status": "NO_FACE"}
        if count > 1:
            return {"face_count": count, "status": "MULTIPLE_FACES"}
        x1, y1, x2, y2, score = boxes[0]
        if float(score) < config.MIN_DETECTION_SCORE or min(x2 - x1, y2 - y1) < config.MIN_FACE_SIZE:
            return {"face_count": 1, "status": "LOW_QUALITY"}
        return {"face_count": 1, "status": "READY"}

    @staticmethod
    def compare(live: np.ndarray, stored: list[np.ndarray]) -> dict:
        scores = [float(np.dot(live, item)) for item in stored]
        passing = sum(score >= config.FACE_MATCH_THRESHOLD for score in scores)
        # One enrollment can still authenticate; otherwise apply the configured policy.
        required = min(config.MIN_MATCHING_EMBEDDINGS, len(scores))
        return {"matched": bool(scores) and passing >= required, "best_score": max(scores, default=-1.0), "scores": scores}
