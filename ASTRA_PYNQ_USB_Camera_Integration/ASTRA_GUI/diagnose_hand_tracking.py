"""Independent ASTRA tracker diagnostic; no GUI or PYNQ board required.

python diagnose_hand_tracking.py --check  checks dependency & model
python diagnose_hand_tracking.py          tests webcam: shows skeleton and errors
python diagnose_hand_tracking.py --image image.png  saves a hand-annotated image
"""
import argparse
import sys
from pathlib import Path
import cv2
from astra_hand_tracking import HandTracker, MODEL_PATH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Verify MediaPipe and model loading")
    parser.add_argument("--image", type=Path, help="Test a saved BGR/RGB image")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    print("ASTRA Hand Tracking Diagnostic")
    print("Python:", sys.version.split()[0])
    print("Model path:", MODEL_PATH)
    print("Model exists:", MODEL_PATH.is_file())
    if MODEL_PATH.is_file():
        print("Model bytes:", MODEL_PATH.stat().st_size)
    try:
        import mediapipe as mp
        print("MediaPipe version:", mp.__version__)
        print("MediaPipe Tasks available:", hasattr(mp, "tasks"))
        tracker = HandTracker(auto_download=False)
    except Exception as exc:
        print("FAILED TO INITIALIZE TRACKER:", exc)
        print("Repair: double-click REPAIR_HAND_TRACKING.bat")
        return 1
    print("PASS: Model loaded with MediaPipe VIDEO mode")
    try:
        if args.check:
            return 0
        if args.image:
            frame = cv2.imread(str(args.image))
            if frame is None:
                print("Cannot read image", args.image)
                return 2
            annotated, count, boxes = tracker.process(frame)
            output = Path("astra_hand_debug.png")
            cv2.imwrite(str(output), annotated)
            print(f"Detected {count} hand(s); boxes: {boxes}; wrote {output.resolve()}")
            return 0
        camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        if not camera.isOpened():
            print("Camera cannot open. Close ASTRA GUI / video calling apps first.")
            return 2
        print("Webcam started. Show a hand with fingers in frame; press Q to exit or S to save.")
        try:
            count_frames = 0
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Camera read failed")
                    return 2
                annotated, count, boxes = tracker.process(frame)
                count_frames += 1
                if count_frames % 30 == 1:
                    print(f"Processed {count_frames} frames | hands={count} | boxes={boxes}")
                cv2.putText(annotated, f"HANDS: {count}/2", (10, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, .9, (20, 220, 240), 2)
                cv2.imshow("ASTRA TRACKING DIAGNOSTIC - Q quit / S save", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('s'):
                    cv2.imwrite("astra_hand_debug.png", annotated)
                    print("Saved astra_hand_debug.png")
                if key == ord('q'):
                    return 0
        finally:
            camera.release()
            cv2.destroyAllWindows()
    except Exception as exc:
        print("TRACKING FAILED:", repr(exc))
        return 3
    finally:
        tracker.close()


if __name__ == "__main__":
    sys.exit(main())
