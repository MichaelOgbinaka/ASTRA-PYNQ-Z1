"""Download Google's public MediaPipe Hand Landmarker task model for ASTRA.

Reference: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker/python
"""
from pathlib import Path
from urllib.request import Request, urlopen
import os
import sys

URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
DEST = Path(__file__).resolve().parent / "hand_landmarker.task"


def main():
    if DEST.is_file() and DEST.stat().st_size > 1_000_000:
        print("Already downloaded:", DEST)
        return 0
    temp = DEST.with_suffix(".task.part")
    print("Downloading official MediaPipe hand tracking model...")
    print(URL)
    try:
        request = Request(URL, headers={"User-Agent": "ASTRA-Research/1.0"})
        with urlopen(request, timeout=25) as response, temp.open("wb") as out:
            while True:
                chunk = response.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if temp.stat().st_size < 1_000_000:
            raise RuntimeError("Model download incomplete or wrong file type")
        os.replace(temp, DEST)
        print(f"Saved {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")
        return 0
    except Exception as exc:
        temp.unlink(missing_ok=True)
        print("MODEL DOWNLOAD FAILED:", exc)
        print("Open the URL above in your browser, download the file, and place it")
        print("beside astra_gui.py with the exact name hand_landmarker.task")
        return 1


if __name__ == "__main__":
    sys.exit(main())
