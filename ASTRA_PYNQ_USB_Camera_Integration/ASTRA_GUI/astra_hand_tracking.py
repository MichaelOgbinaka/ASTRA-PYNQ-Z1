"""ASTRA's MediaPipe Tasks hand tracker (Windows laptop, not PYNQ).

This finds up to two hands and draws 21 landmarks for each. It does NOT
classify ASL letters. Input frames are full-resolution BGR uint8 arrays.
"""
from __future__ import annotations

from pathlib import Path
import time
import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def draw_hand_landmarks(frame_bgr, landmark_groups, handedness=None):
    """Draw detected skeletons, boxes, and labels on an independent BGR image."""
    annotated = frame_bgr.copy()
    h, w = annotated.shape[:2]
    boxes = []
    for index, hand in enumerate(landmark_groups[:2]):
        if len(hand) != 21:
            continue
        points = [
            (int(np.clip(lm.x * (w - 1), 0, w - 1)),
             int(np.clip(lm.y * (h - 1), 0, h - 1)))
            for lm in hand
        ]
        xs, ys = zip(*points)
        pad = max(8, int(min(w, h) * .035))
        x1, y1 = max(0, min(xs) - pad), max(0, min(ys) - pad)
        x2, y2 = min(w - 1, max(xs) + pad), min(h - 1, max(ys) + pad)
        boxes.append((x1, y1, x2, y2))
        for p, q in HAND_CONNECTIONS:
            cv2.line(annotated, points[p], points[q], (60, 225, 220), 2, cv2.LINE_AA)
        for pt in points:
            cv2.circle(annotated, pt, 4, (40, 115, 250), -1, cv2.LINE_AA)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (80, 235, 165), 2)
        hand_label = f"HAND {index + 1}"
        if handedness is not None and index < len(handedness):
            if handedness[index]:
                hand_label = str(handedness[index][0].category_name).upper()
        cv2.putText(annotated, hand_label, (x1, max(18, y1 - 9)),
                    cv2.FONT_HERSHEY_SIMPLEX, .68, (80, 235, 165), 2, cv2.LINE_AA)
    return annotated, boxes


class HandTracker:
    """MediaPipe HandLandmarker, VIDEO mode, 2 hands, monotonic timestamps."""

    def __init__(self, model_path=MODEL_PATH, auto_download=False):
        try:
            import mediapipe as mp
        except Exception as exc:
            raise RuntimeError(
                "MediaPipe is unavailable. Run REPAIR_HAND_TRACKING.bat. "
                f"Technical detail: {exc}"
            ) from exc
        path = Path(model_path)
        if not path.is_file() or path.stat().st_size < 1_000_000:
            if auto_download and path == MODEL_PATH:
                try:
                    from download_hand_model import main as download_model
                    if download_model() != 0:
                        raise RuntimeError("Download did not complete")
                except Exception as exc:
                    raise RuntimeError(
                        "Hand model missing or incomplete. Run REPAIR_HAND_TRACKING.bat "
                        f"to download hand_landmarker.task. Detail: {exc}"
                    ) from exc
        if not path.is_file() or path.stat().st_size < 1_000_000:
            raise RuntimeError(f"Hand model missing: {path}. Run REPAIR_HAND_TRACKING.bat")
        self.mp = mp
        try:
            opts = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.40,
                min_hand_presence_confidence=0.40,
                min_tracking_confidence=0.40,
            )
            self.detector = mp.tasks.vision.HandLandmarker.create_from_options(opts)
        except Exception as exc:
            raise RuntimeError(f"MediaPipe could not load {path.name}: {exc}") from exc
        self.last_timestamp_ms = -1
        self.frames_processed = 0

    def process(self, frame_bgr):
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("Expected a BGR webcam frame with shape (H, W, 3)")
        # This is the real camera image, not the 32x32 FPGA output.
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_frame = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        now_ms = int(time.monotonic() * 1000)
        timestamp_ms = max(now_ms, self.last_timestamp_ms + 1)
        self.last_timestamp_ms = timestamp_ms
        result = self.detector.detect_for_video(mp_frame, timestamp_ms)
        annotated, boxes = draw_hand_landmarks(
            frame_bgr, result.hand_landmarks, getattr(result, "handedness", None)
        )
        self.frames_processed += 1
        return annotated, len(boxes), boxes

    def close(self):
        self.detector.close()
