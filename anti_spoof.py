"""MiniFASNetV2 passive anti-spoof inference for in-memory webcam frames."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import cv2
import numpy as np
import onnxruntime as ort


@dataclass(frozen=True)
class AntiSpoofResult:
    is_real: bool
    real_score: float
    spoof_score: float
    probabilities: tuple[float, float, float]


@dataclass(frozen=True)
class AntiSpoofSample:
    status: str
    prediction: AntiSpoofResult | None = None
    reason: str | None = None


@dataclass(frozen=True)
class AntiSpoofSummary:
    decision: str
    sample_count: int
    valid_sample_count: int
    median_real_score: float | None
    average_real_score: float | None
    pass_ratio: float | None
    inference_ms: float = 0.0
    samples: tuple[AntiSpoofSample, ...] = ()

    @property
    def is_real(self) -> bool:
        return self.decision == "REAL"

    @property
    def is_inconclusive(self) -> bool:
        return self.decision == "INCONCLUSIVE"


class AntiSpoofDetector:
    """Load one 2.7_80x80 MiniFASNetV2 session and classify face crops."""

    REAL_CLASS = 1
    CROP_SCALE = 2.7

    def __init__(self, model_path: Path, threshold: float, min_pass_ratio: float):
        self.model_path = model_path
        self.threshold = threshold
        self.min_pass_ratio = min_pass_ratio
        self.session: ort.InferenceSession | None = None
        self.input_name = ""
        self.output_name = ""
        self._lock = RLock()

    @property
    def loaded(self) -> bool:
        return self.session is not None

    def load(self) -> None:
        if not self.model_path.is_file():
            raise RuntimeError(f"Anti-spoof model not found: {self.model_path}")
        session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or inputs[0].shape[1:] != [3, 80, 80] or inputs[0].type != "tensor(float)":
            raise RuntimeError(f"Unsupported anti-spoof input: {[(item.name, item.shape, item.type) for item in inputs]}")
        if len(outputs) != 1 or outputs[0].shape[1:] != [3] or outputs[0].type != "tensor(float)":
            raise RuntimeError(f"Unsupported anti-spoof output: {[(item.name, item.shape, item.type) for item in outputs]}")
        self.session = session
        self.input_name, self.output_name = inputs[0].name, outputs[0].name

    @staticmethod
    def _expanded_crop(image: np.ndarray, bbox: np.ndarray, scale: float) -> np.ndarray:
        height, width = image.shape[:2]
        x1, y1, x2, y2 = map(float, bbox)
        box_w, box_h = max(1.0, x2 - x1), max(1.0, y2 - y1)
        scale = min(scale, (width - 1) / box_w, (height - 1) / box_h)
        crop_w, crop_h = box_w * scale, box_h * scale
        center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        left, top = center_x - crop_w / 2.0, center_y - crop_h / 2.0
        right, bottom = center_x + crop_w / 2.0, center_y + crop_h / 2.0
        if left < 0:
            right -= left
            left = 0
        if top < 0:
            bottom -= top
            top = 0
        if right > width - 1:
            left -= right - width + 1
            right = width - 1
        if bottom > height - 1:
            top -= bottom - height + 1
            bottom = height - 1
        crop = image[max(0, int(top)):min(height, int(bottom) + 1), max(0, int(left)):min(width, int(right) + 1)]
        if crop.size == 0:
            raise ValueError("Anti-spoof face crop is empty")
        return crop

    def _preprocess(self, image_bgr: np.ndarray, bbox_xyxy: np.ndarray) -> np.ndarray:
        crop = self._expanded_crop(image_bgr, bbox_xyxy, self.CROP_SCALE)
        resized = cv2.resize(crop, (80, 80), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(resized.transpose(2, 0, 1), dtype=np.float32)

    @staticmethod
    def _result_from_logits(logits: np.ndarray, threshold: float) -> AntiSpoofResult:
        shifted = logits.astype(np.float64) - np.max(logits)
        probabilities = np.exp(shifted) / np.exp(shifted).sum()
        real_score = float(probabilities[AntiSpoofDetector.REAL_CLASS])
        spoof_score = float(max(probabilities[0], probabilities[2]))
        is_real = int(np.argmax(probabilities)) == AntiSpoofDetector.REAL_CLASS and real_score >= threshold
        return AntiSpoofResult(is_real=is_real, real_score=real_score, spoof_score=spoof_score, probabilities=tuple(float(item) for item in probabilities))

    def predict_batch(self, samples: list[tuple[np.ndarray, np.ndarray]]) -> tuple[list[AntiSpoofSample], float]:
        """Preprocess samples and run one dynamic-batch ONNX inference."""
        if not self.session:
            raise RuntimeError("Anti-spoof model is not loaded")
        # Official MiniFASNet inference uses OpenCV BGR pixels, float32 NCHW,
        # and deliberately does not divide by 255 or apply mean/std normalization.
        outcomes: list[AntiSpoofSample | None] = [None] * len(samples)
        tensors, valid_indices = [], []
        for index, (image, bbox) in enumerate(samples):
            try:
                tensors.append(self._preprocess(image, bbox))
                valid_indices.append(index)
            except (ValueError, cv2.error):
                outcomes[index] = AntiSpoofSample("ERROR", reason="preprocessing_failure")
        if not tensors:
            return [item for item in outcomes if item is not None], 0.0
        tensor = np.stack(tensors)
        from time import perf_counter
        started = perf_counter()
        try:
            with self._lock:
                logits = np.asarray(self.session.run([self.output_name], {self.input_name: tensor})[0])
        except Exception:
            inference_ms = (perf_counter() - started) * 1000.0
            for index in valid_indices:
                outcomes[index] = AntiSpoofSample("ERROR", reason="onnx_exception")
            return [item for item in outcomes if item is not None], inference_ms
        inference_ms = (perf_counter() - started) * 1000.0
        if logits.shape != (len(tensors), 3) or not np.isfinite(logits).all():
            for index in valid_indices:
                outcomes[index] = AntiSpoofSample("ERROR", reason="invalid_prediction")
        else:
            for index, row in zip(valid_indices, logits):
                outcomes[index] = AntiSpoofSample("VALID", prediction=self._result_from_logits(row, self.threshold))
        return [item for item in outcomes if item is not None], inference_ms

    def predict(self, image_bgr: np.ndarray, bbox_xyxy: np.ndarray) -> AntiSpoofResult:
        sample = self.predict_batch([(image_bgr, bbox_xyxy)])[0][0]
        if sample.status != "VALID" or sample.prediction is None:
            raise RuntimeError(sample.reason or "Anti-spoof prediction failed")
        return sample.prediction

    def confirm(self, observations: list[AntiSpoofSample], minimum_valid_samples: int) -> AntiSpoofSummary:
        """Aggregate only valid predictions; technical failures are inconclusive."""
        valid = [item.prediction for item in observations if item.status == "VALID" and item.prediction is not None]
        if len(valid) < minimum_valid_samples:
            return AntiSpoofSummary("INCONCLUSIVE", len(observations), len(valid), None, None, None, samples=tuple(observations))
        scores = np.asarray([item.real_score for item in valid], dtype=np.float64)
        passed = sum(item.is_real and item.real_score >= self.threshold for item in valid)
        ratio = passed / len(valid)
        median, average = float(np.median(scores)), float(np.mean(scores))
        confirmed = ratio >= self.min_pass_ratio and median >= self.threshold
        return AntiSpoofSummary("REAL" if confirmed else "SPOOF", len(observations), len(valid), median, average, ratio, samples=tuple(observations))
