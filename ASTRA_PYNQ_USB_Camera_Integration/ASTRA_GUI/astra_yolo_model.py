"""Pretrained YOLO11n ASL alphabet detector for ASTRA (NO TRAINING).

The camera BGR frame is used at full resolution. This module never changes
PYNQ bitstream, its 32x32 streaming protocol, or MediaPipe tracking code.

Model source: https://huggingface.co/ajdanoff/asl-unified-letters-yolo11n-mp
License declared by model publisher: MIT. Model accuracy on ASTRA is unknown.
"""
from __future__ import annotations

import os
from pathlib import Path
import time
from typing import NamedTuple

MODEL_FILENAME = "asl_unified_letters_yolo11n_mp_best.pt"
MODEL_REPO = "ajdanoff/asl-unified-letters-yolo11n-mp"
EXPECTED_LETTERS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


class Detection(NamedTuple):
    letter: str
    confidence: float
    xyxy: tuple[int, int, int, int]


class AstraYolo:
    def __init__(self, weights: str | Path | None = None, conf: float = 0.12):
        from ultralytics import YOLO
        import torch

        if weights is None:
            weights = os.getenv("ASTRA_MODEL_PATH", "") or Path(__file__).resolve().with_name(MODEL_FILENAME)
        self.weights = Path(weights).expanduser().resolve()
        if not self.weights.is_file():
            raise FileNotFoundError(
                f"ASL model weights missing: {self.weights}. "
                "Run python download_asl_model.py first."
            )
        self.model = YOLO(str(self.weights))
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.conf = float(conf)
        if not 0 < self.conf < 1:
            raise ValueError("conf must be between 0 and 1")
        names = self.model.names
        available = set(str(v).upper() for v in (names.values() if isinstance(names, dict) else names))
        if available != EXPECTED_LETTERS:
            raise ValueError(f"Unexpected classes in pretrained model: {sorted(available)}")
        self.last_inference_ms = None

    def detect(self, frame_bgr) -> list[Detection]:
        """Predict A-Z with bounding boxes. Returns [] when nothing detected.

        Confidence is YOLO's detection confidence, not calibrated probability.
        The J/Z classes are still predictions from single frames, not motion recognition.
        """
        t0 = time.perf_counter()
        result = self.model.predict(
            source=frame_bgr,
            imgsz=512,
            conf=self.conf,
            iou=0.45,
            device=self.device,
            max_det=5,
            verbose=False,
        )[0]
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        detected = []
        for b in boxes:
            class_id = int(b.cls[0].item())
            confidence = float(b.conf[0].item())
            label = str(self.model.names[class_id]).upper()
            xyxy = tuple(int(v) for v in b.xyxy[0].detach().cpu().tolist())
            if label in EXPECTED_LETTERS:
                detected.append(Detection(label, confidence, xyxy))
        return sorted(detected, key=lambda d: d.confidence, reverse=True)

    def predict(self, frame_bgr):
        """ASTRA GUI contract: predict(BGR frame) -> (letter, conf) or None."""
        boxes = self.detect(frame_bgr)
        return (boxes[0].letter, boxes[0].confidence) if boxes else None
