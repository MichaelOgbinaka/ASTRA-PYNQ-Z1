"""Temporal voting for a single stable displayed sign; no new model/training.

Model confidences are uncalibrated detection scores, not probabilities of correctness.
A change in letter must be sustained before we replace the last stable letter.
"""
from __future__ import annotations
from collections import Counter, deque
from dataclasses import dataclass
import math
import time


@dataclass(frozen=True)
class DisplayDecision:
    letter: str | None
    confidence: float | None
    state: str
    raw_letter: str | None
    raw_confidence: float | None


class PredictionStabilizer:
    def __init__(self, window_seconds=1.35, min_votes=4, min_support=0.60,
                 change_hold_seconds=1.05, blank_after_seconds=1.2):
        self.window_seconds = float(window_seconds)
        self.min_votes = int(min_votes)
        self.min_support = float(min_support)
        self.change_hold_seconds = float(change_hold_seconds)
        self.blank_after_seconds = float(blank_after_seconds)
        self.history = deque()
        self.stable = None
        self.stable_conf = None
        self.pending = None
        self.pending_at = None
        self.last_valid_at = None
        self.last_raw = None

    def reset(self):
        self.history.clear()
        self.stable = self.stable_conf = self.pending = self.pending_at = None
        self.last_valid_at = self.last_raw = None

    def update(self, prediction, *, now=None, hands_visible=True):
        t = time.monotonic() if now is None else float(now)
        if hands_visible is False:
            # If no hand is detected, old classifications must not persist forever.
            self.history.clear()
            self.pending = self.pending_at = None
            if self.last_valid_at is None or t - self.last_valid_at > self.blank_after_seconds:
                self.stable = self.stable_conf = None
            return DisplayDecision(self.stable, self.stable_conf,
                                   "SEARCHING FOR HAND" if self.stable is None else "HOLDING", None, None)
        raw_label, raw_conf = None, None
        if prediction is not None:
            label, conf = prediction
            label = str(label).upper().strip()
            conf = float(conf)
            if len(label) != 1 or not ("A" <= label <= "Z") or not math.isfinite(conf) or not 0 <= conf <= 1:
                raise ValueError("Prediction must be one letter A-Z with a confidence between 0 and 1")
            raw_label, raw_conf = label, conf
            self.history.append((t, label, conf))
            self.last_valid_at = t
            self.last_raw = (raw_label, raw_conf)
        while self.history and t - self.history[0][0] > self.window_seconds:
            self.history.popleft()
        if self.last_valid_at is not None and t - self.last_valid_at > self.blank_after_seconds:
            self.reset()
            return DisplayDecision(None, None, "NO DETECTION", None, None)
        counts = Counter(label for _, label, _ in self.history)
        candidate = None
        if counts:
            common_letter, votes = max(counts.items(), key=lambda kv: (kv[1], kv[0] == self.stable))
            if votes >= self.min_votes and votes / len(self.history) >= self.min_support:
                candidate = common_letter
        if candidate is not None:
            confidences = [conf for _, label, conf in self.history if label == candidate]
            avg_conf = sum(confidences) / len(confidences)
            if self.stable is None:
                self.stable, self.stable_conf = candidate, avg_conf
                self.pending = self.pending_at = None
            elif candidate == self.stable:
                self.stable_conf = avg_conf
                self.pending = self.pending_at = None
            elif self.pending != candidate:
                self.pending = candidate
                self.pending_at = t
            elif t - self.pending_at >= self.change_hold_seconds:
                self.stable, self.stable_conf = candidate, avg_conf
                self.pending = self.pending_at = None
        elif self.pending is not None:
            self.pending = self.pending_at = None
        state = "STABLE" if self.stable is not None else "HOLD SIGN STEADY"
        if self.pending is not None:
            state = "VERIFYING CHANGE"
        elif self.stable is not None and self.stable_conf < 0.45:
            state = "LOW CONFIDENCE"
        return DisplayDecision(self.stable, self.stable_conf, state, raw_label, raw_conf)
