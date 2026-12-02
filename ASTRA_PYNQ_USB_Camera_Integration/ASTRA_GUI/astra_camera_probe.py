"""Identify which OpenCV camera index belongs to an external USB webcam.

Close ASTRA and video conferencing apps before running.
"""
import argparse
import os
import cv2


def find_cameras(max_index=5):
    backends = [("DirectShow", cv2.CAP_DSHOW), ("MediaFoundation", cv2.CAP_MSMF)] if os.name == "nt" else [("Auto", cv2.CAP_ANY)]
    discovered = []
    for index in range(max_index + 1):
        for backend_name, backend in backends:
            cap = cv2.VideoCapture(index, backend)
            try:
                if not cap.isOpened():
                    continue
                ok, frame = cap.read()
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    result = (index, backend_name, w, h)
                    print(f"CAMERA {index}  backend={backend_name}  live image={w}x{h}")
                    discovered.append(result)
                    break
            finally:
                cap.release()
    if not discovered:
        print("No OpenCV camera was found. Check USB cable, Windows privacy settings, and other camera apps.")
    print("Use the matching CAMERA number in the ASTRA GUI, then press Start.")
    return discovered


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-index", type=int, default=5)
    args = parser.parse_args()
    find_cameras(args.max_index)
