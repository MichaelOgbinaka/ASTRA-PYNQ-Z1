"""ASTRA MobileNetV2 classifies MediaPipe hand crops from PYNQ USB video.

Only for the updated ASTRA GUI, which calls predict(frame_bgr, boxes=hand_boxes).
Prediction is a best guess, NOT a calibrated probability. J/Z require motion.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MODEL_FILE = Path(__file__).resolve().with_name('astra_mobilenetv2_best.pt')
ALPHABET = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')


def square_hand_crop(frame_bgr, box, padding=0.25):
    """Create a padded square ROI from MediaPipe xyxy rectangle."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(x) for x in box]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    side = max(bw, bh) * (1 + padding * 2)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = max(0, int(round(cx - side / 2)))
    right = min(w, int(round(cx + side / 2)))
    top = max(0, int(round(cy - side / 2)))
    bottom = min(h, int(round(cy + side / 2)))
    if right - left < 12 or bottom - top < 12:
        return None
    crop = frame_bgr[top:bottom, left:right]
    # Center in square using edge-color; leaves hand proportions unchanged.
    ch, cw = crop.shape[:2]
    max_dim = max(ch, cw)
    pad_x = max_dim - cw
    pad_y = max_dim - ch
    crop = cv2.copyMakeBorder(crop, pad_y // 2, pad_y - pad_y // 2,
                              pad_x // 2, pad_x - pad_x // 2,
                              cv2.BORDER_REPLICATE)
    return crop


class AstraPredictor:
    def __init__(self, path=None):
        import torch
        from torch import nn
        from torchvision.models import mobilenet_v2
        from torchvision import transforms

        self.torch = torch
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        path = Path(path or os.environ.get('ASTRA_MODEL_PATH') or MODEL_FILE)
        if not path.is_file():
            raise FileNotFoundError(f'ASTRA trained model not found: {path}')
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        self.labels = list(checkpoint['class_names'])
        if self.labels != ALPHABET:
            raise ValueError('Model labels must be A-Z, in order')
        size = int(checkpoint['image_size'])
        self.model = mobilenet_v2(weights=None)
        self.model.classifier[1] = nn.Linear(self.model.classifier[1].in_features, 26)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device).eval()
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=checkpoint['normalization_mean'],
                                 std=checkpoint['normalization_std']),
        ])

    def predict(self, frame_bgr, boxes=None):
        # Never guess from face/background when no hand is found.
        if not boxes:
            return None
        crops = []
        for box in boxes[:2]:
            hand_bgr = square_hand_crop(frame_bgr, box)
            if hand_bgr is None:
                continue
            rgb = cv2.cvtColor(hand_bgr, cv2.COLOR_BGR2RGB)
            crops.append(self.transform(Image.fromarray(rgb)))
        if not crops:
            return None
        batch = self.torch.stack(crops).to(self.device)
        with self.torch.inference_mode():
            probs = self.model(batch).softmax(dim=1)
        confidence, index = probs.max(dim=1)
        best_hand = int(confidence.argmax().item())
        return self.labels[int(index[best_hand].item())], float(confidence[best_hand].item())


def create_predictor():
    return AstraPredictor()
