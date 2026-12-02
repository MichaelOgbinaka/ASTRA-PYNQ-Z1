"""ASTRA live GUI: laptop camera or USB camera connected to the PYNQ-Z1.

Pretrained ASL predictions are loaded when their .pt weights are present.
This program does not modify the existing FPGA overlay or the board receiver.
"""

from __future__ import annotations

import importlib
import ipaddress
import os
import queue
import socket
import threading
import time
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image

from astra_transport import FRAME_BYTES, HEIGHT, WIDTH, pack_frame, receive_exact, unpack_frame
from astra_pynq_camera_transport import receive_pynq_camera_frame
from astra_hand_tracking import HandTracker
from astra_prediction_stability import PredictionStabilizer

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BG = "#09131F"
PANEL = "#101F30"
PANEL_2 = "#16283B"
BORDER = "#25394D"
INK = "#F2F8FD"
MUTED = "#9AAEC0"
ACCENT = "#4DD9C5"
ACCENT_HOVER = "#2FB7A5"
WARN = "#F5BC65"
ERROR = "#FA7687"


def _load_optional_predictor():
    """User-supplied plugin: astra_predictor.create_predictor()."""
    try:
        module = importlib.import_module("astra_predictor")
    except ModuleNotFoundError as exc:
        if exc.name == "astra_predictor":
            return None, "Not connected"
        return None, f"Model dependency missing: {exc.name}"
    try:
        predictor = module.create_predictor()
        if not callable(getattr(predictor, "predict", None)):
            raise TypeError("predictor must have a .predict(frame_bgr) method")
        return predictor, "Ready"
    except Exception as exc:
        return None, f"Model loading failed: {exc}"


class StreamWorker(threading.Thread):
    """Capture and TCP exchange off the GUI thread."""

    def __init__(self, events: queue.Queue, frames: queue.Queue,
                 use_board: bool, board_ip: str, port: int,
                 camera_index: int = 0, track_hands: bool = True,
                 source_mode: str = "Webcam only"):
        super().__init__(daemon=True)
        self.events = events
        self.frames = frames
        self.use_board = use_board
        self.board_ip = board_ip
        self.port = port
        self.camera_index = camera_index
        self.source_mode = source_mode
        self.board_camera = (source_mode == "PYNQ USB camera")
        self.stop_requested = threading.Event()
        self.tracking_enabled = threading.Event()
        if track_hands:
            self.tracking_enabled.set()
        self.connection = None

    def emit(self, kind: str, **payload):
        if kind == "frame":
            # Only video frames can be dropped. Tracking errors must NEVER vanish.
            try:
                self.frames.put_nowait(payload)
            except queue.Full:
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass
                self.frames.put_nowait(payload)
        else:
            self.events.put_nowait((kind, payload))
            if kind in ("tracking", "error"):
                print(f"ASTRA {kind.upper()}: {payload.get('status', payload.get('message', ''))}", flush=True)

    def set_tracking_enabled(self, enabled: bool):
        if enabled:
            self.tracking_enabled.set()
        else:
            self.tracking_enabled.clear()

    def stop(self):
        self.stop_requested.set()
        if self.connection is not None:
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self.connection.close()
            except OSError:
                pass

    def run(self):
        camera = None
        sock = None
        tracker = None
        try:
            if not self.board_camera:
                # Windows webcam modes: use the selected *Windows* camera index.
                backends = ([cv2.CAP_DSHOW, cv2.CAP_MSMF] if os.name == "nt" else [cv2.CAP_ANY])
                for backend in backends:
                    candidate = cv2.VideoCapture(self.camera_index, backend)
                    if candidate.isOpened():
                        ok, first_frame = candidate.read()
                        if ok and first_frame is not None:
                            camera = candidate
                            break
                    candidate.release()
                if camera is None:
                    raise RuntimeError(
                        f"Camera {self.camera_index} could not open/read a frame. "
                        "Close other apps and run FIND_CAMERAS.bat."
                    )
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                actual_w = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_h = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
                self.emit("status", message=f"Windows camera {self.camera_index} ready - {actual_w} x {actual_h}", camera=True)
            else:
                self.emit("status", message="Using PYNQ-Z1 USB camera (not a Windows webcam)")

            # Load both ML models BEFORE opening the PYNQ TCP connection.
            # Previously model loading could consume the receiver's 10s timeout.
            predictor, model_status = _load_optional_predictor()
            self.emit("model", status=model_status, loaded=predictor is not None)
            tracking_init_attempted = False
            tracking_error = None
            tracking_state = "STARTING" if self.tracking_enabled.is_set() else "OFF"
            if self.tracking_enabled.is_set():
                tracking_init_attempted = True
                self.emit("tracking", status="Loading MediaPipe model...", loaded=False, phase="loading")
                try:
                    tracker = HandTracker(auto_download=True)
                    tracking_state = "ACTIVE"
                    self.emit("tracking", status="Ready (show your hand)", loaded=True, phase="ready")
                except Exception as exc:
                    tracking_error = str(exc)
                    tracking_state = "ERROR"
                    self.emit("tracking", status=tracking_error, loaded=False, phase="error")

            if self.board_camera:
                self.emit("status", message=f"Connecting to PYNQ USB video {self.board_ip}:5002...")
                sock = socket.create_connection((self.board_ip, 5002), timeout=5)
                sock.settimeout(10)
                self.connection = sock
                self.emit("status", message="Connected to PYNQ USB camera server - waiting for first frame")
            elif self.use_board:
                self.emit("status", message=f"Connecting to {self.board_ip}:{self.port}...")
                sock = socket.create_connection((self.board_ip, self.port), timeout=5)
                sock.settimeout(6)
                self.connection = sock
                self.emit("status", message="PYNQ-Z1 connected - FPGA stream 32x32", board=True)

            capture_fps = None
            board_roundtrip_ms = None
            board_fps = None
            last_frame_end = time.perf_counter()
            last_predict_at = 0.0
            last_prediction = None
            last_confidence = None
            raw_prediction = None
            raw_confidence = None
            prediction_state = "HOLD SIGN STEADY"
            stability = PredictionStabilizer()
            frames = 0

            while not self.stop_requested.is_set():
                if self.board_camera:
                    sock.sendall(b'F')  # request one fresh frame; no backlog
                    original, processed = receive_pynq_camera_frame(sock)
                    if frames == 0:
                        self.emit("status", message=f"PYNQ USB camera ready - {original.shape[1]} x {original.shape[0]}", camera=True)
                    # There is no Windows camera in this mode. A separate low-res
                    # FPGA preview is sent only when board server uses --fpga.
                else:
                    ok, original = camera.read()
                    if not ok:
                        raise RuntimeError("Windows camera stopped delivering frames")
                    processed = None
                annotated = original
                hand_count = 0
                hand_boxes = []
                if not self.tracking_enabled.is_set():
                    if tracker is not None:
                        tracker.close()
                        tracker = None
                    tracking_init_attempted = False
                    tracking_error = None
                    tracking_state = "OFF"
                else:
                    if tracker is None and not tracking_init_attempted:
                        tracking_init_attempted = True
                        tracking_state = "LOADING"
                        self.emit("tracking", status="Loading MediaPipe model...", loaded=False, phase="loading")
                        try:
                            tracker = HandTracker(auto_download=True)
                            tracking_error = None
                            tracking_state = "ACTIVE"
                            self.emit("tracking", status="Ready (show your hand)", loaded=True, phase="ready")
                        except Exception as exc:
                            tracking_error = str(exc)
                            tracking_state = "ERROR"
                            self.emit("tracking", status=tracking_error, loaded=False, phase="error")
                    if tracker is not None:
                        try:
                            annotated, hand_count, hand_boxes = tracker.process(original)
                        except Exception as exc:
                            tracking_error = f"Detection error: {exc}"
                            tracking_state = "ERROR"
                            self.emit("tracking", status=tracking_error, loaded=False, phase="error")
                            tracker.close()
                            tracker = None
                            tracking_init_attempted = True
                    if tracking_state == "ERROR":
                        cv2.rectangle(annotated, (0, 0), (original.shape[1], 54), (30, 30, 155), -1)
                        cv2.putText(annotated, "HAND TRACKING ERROR - SEE STATUS / REPAIR SCRIPT",
                                    (8, 30), cv2.FONT_HERSHEY_SIMPLEX, .53,
                                    (255, 255, 255), 2, cv2.LINE_AA)
                    elif tracking_state == "ACTIVE" and hand_count == 0:
                        cv2.putText(annotated, "Searching for hands...", (8, 32),
                                    cv2.FONT_HERSHEY_SIMPLEX, .65, (20, 220, 250), 2, cv2.LINE_AA)
                if sock is not None and not self.board_camera:
                    start_board = time.perf_counter()
                    sock.sendall(pack_frame(original))
                    response = receive_exact(sock, FRAME_BYTES)
                    processed = unpack_frame(response)
                    elapsed_ms = (time.perf_counter() - start_board) * 1000.0
                    board_roundtrip_ms = (elapsed_ms if board_roundtrip_ms is None else
                                          board_roundtrip_ms * .8 + elapsed_ms * .2)
                    instantaneous_board_fps = 1000.0 / max(elapsed_ms, 0.0001)
                    board_fps = (instantaneous_board_fps if board_fps is None else
                                 board_fps * .8 + instantaneous_board_fps * .2)

                # Classifier sees the full-resolution camera image, not the 32x32 FPGA preview.
                # A separate stability filter prevents label flicker while showing raw guesses.
                now = time.perf_counter()
                if predictor is not None and now - last_predict_at >= .12:
                    last_predict_at = now
                    try:
                        hands_visible = not (self.tracking_enabled.is_set() and
                                             tracker is not None and hand_count == 0)
                        prediction = (predictor.predict(original, boxes=hand_boxes)
                                      if hands_visible and hand_boxes else None)
                        decision = stability.update(prediction, now=now,
                                                    hands_visible=hands_visible)
                        last_prediction, last_confidence = decision.letter, decision.confidence
                        raw_prediction, raw_confidence = decision.raw_letter, decision.raw_confidence
                        prediction_state = decision.state
                    except Exception as exc:
                        predictor = None
                        stability.reset()
                        last_prediction = last_confidence = None
                        raw_prediction = raw_confidence = None
                        prediction_state = "MODEL ERROR"
                        self.emit("model", status=f"Inference stopped: {exc}", loaded=False)

                frame_end = time.perf_counter()
                instantaneous_fps = 1.0 / max(frame_end - last_frame_end, 1e-9)
                capture_fps = (instantaneous_fps if capture_fps is None else
                               .8 * capture_fps + .2 * instantaneous_fps)
                last_frame_end = frame_end
                frames += 1
                self.emit("frame", original=original, annotated=annotated,
                          hand_count=hand_count, tracking_state=tracking_state,
                          processed=processed,
                          fps=capture_fps, roundtrip_ms=board_roundtrip_ms,
                          board_fps=board_fps, resolution=f"{original.shape[1]} × {original.shape[0]}",
                          prediction=last_prediction, confidence=last_confidence,
                          raw_prediction=raw_prediction, raw_confidence=raw_confidence,
                          prediction_state=prediction_state, frames=frames)

        except (ConnectionError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
            if not self.stop_requested.is_set():
                self.emit("error", message=str(exc))
        except Exception as exc:
            if not self.stop_requested.is_set():
                self.emit("error", message=f"Unexpected error: {exc}")
        finally:
            if tracker is not None:
                try:
                    tracker.close()
                except Exception:
                    pass
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            self.connection = None
            if camera is not None:
                camera.release()
            self.emit("stopped")


class AstraGUI(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("ASTRA • Real-Time ASL Recognition")
        self.geometry("1280x820")
        self.minsize(1100, 740)
        self.configure(fg_color=BG)
        self.events = queue.Queue()  # status/errors; never drop these events
        self.frames = queue.Queue(maxsize=1)  # newest frame only
        self.worker = None
        self._last_tracker_phase = None
        # When a mode is changed during playback, stop the old stream and
        # start a fresh worker after it releases the camera and TCP socket.
        self._restart_after_mode_change = False
        self.last_full_frame = None
        self._live_image = None
        self._fpga_image = None
        self._build_ui()
        self.after(40, self._process_events)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _label(self, parent, text: str, size=12, color=MUTED, weight="normal", **kw):
        return ctk.CTkLabel(parent, text=text,
                            font=ctk.CTkFont(family="Segoe UI", size=size, weight=weight),
                            text_color=color, **kw)

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=30, pady=(24, 15))
        header.grid_columnconfigure(0, weight=1)
        brand = ctk.CTkFrame(header, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="w")
        self._label(brand, "ASTRA", 31, ACCENT, "bold").pack(anchor="w")
        self._label(brand, "REAL-TIME SIGN RECOGNITION  /  PYNQ-Z1", 11, MUTED, "bold").pack(anchor="w")
        self.status_badge = ctk.CTkLabel(header, text="●  SYSTEM IDLE", width=172, height=35,
            fg_color=PANEL, corner_radius=12, text_color=MUTED,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"))
        self.status_badge.grid(row=0, column=1, sticky="e")

        control = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=16, border_width=1, border_color=BORDER)
        control.grid(row=1, column=0, sticky="ew", padx=30, pady=(0, 14))
        self._label(control, "INPUT", 11, MUTED, "bold").pack(side="left", padx=(18, 10), pady=15)
        self.mode = ctk.CTkSegmentedButton(control, values=["Webcam only", "Webcam + PYNQ", "PYNQ USB camera"],
            selected_color=ACCENT, selected_hover_color=ACCENT_HOVER,
            unselected_color=PANEL_2, unselected_hover_color=BORDER,
            text_color=INK, corner_radius=9, font=ctk.CTkFont(size=12, weight="bold"),
            command=self._mode_changed)
        self.mode.set("Webcam only")
        self.mode.pack(side="left", padx=(0, 10))
        self._label(control, "CAMERA", 10, MUTED, "bold").pack(side="left", padx=(0, 4))
        self.camera_choice = ctk.CTkOptionMenu(
            control, values=[str(i) for i in range(6)], width=63, height=35,
            command=self._camera_changed,
            fg_color=BG, button_color=PANEL_2,
            button_hover_color=BORDER, text_color=INK)
        self.camera_choice.set("0")
        self.camera_choice.pack(side="left", padx=(0, 12))
        self._label(control, "BOARD IP", 11, MUTED, "bold").pack(side="left", padx=(0, 7))
        self.board_ip = ctk.CTkEntry(control, width=135, height=35, corner_radius=8,
             fg_color=BG, border_color=BORDER, text_color=INK)
        self.board_ip.insert(0, "192.168.137.99")
        self.board_ip.pack(side="left")
        self.track_hands = ctk.CTkSwitch(control, text="Track hands", width=115,
            progress_color=ACCENT, button_color=INK, text_color=INK,
            font=ctk.CTkFont(size=11, weight="bold"), command=self._tracking_changed)
        self.track_hands.select()
        self.track_hands.pack(side="left", padx=(15, 0))
        self.stop_button = ctk.CTkButton(control, text="Stop", width=80, height=37,
            fg_color=PANEL_2, hover_color=BORDER, text_color=INK,
            command=self._stop_stream, state="disabled")
        self.stop_button.pack(side="right", padx=(7, 17))
        self.start_button = ctk.CTkButton(control, text="▶  Start", width=115, height=37,
            fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color=BG,
            font=ctk.CTkFont(size=13, weight="bold"), command=self._start_stream)
        self.start_button.pack(side="right", padx=(6, 0))

        workspace = ctk.CTkFrame(self, fg_color="transparent")
        workspace.grid(row=2, column=0, sticky="nsew", padx=30)
        workspace.grid_columnconfigure(0, weight=3)
        workspace.grid_columnconfigure(1, weight=2)
        workspace.grid_rowconfigure(0, weight=1)

        video_card = ctk.CTkFrame(workspace, fg_color=PANEL, corner_radius=17, border_width=1, border_color=BORDER)
        video_card.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        video_card.grid_columnconfigure(0, weight=1)
        video_card.grid_rowconfigure(1, weight=1)
        vheading = ctk.CTkFrame(video_card, fg_color="transparent")
        vheading.grid(row=0, column=0, sticky="ew", padx=17, pady=(13, 9))
        self._label(vheading, "LIVE VIDEO", 12, INK, "bold").pack(side="left")
        self.video_status = self._label(vheading, "CAMERA OFF", 11, MUTED, "bold")
        self.video_status.pack(side="right")
        self.hand_badge = self._label(vheading, "HANDS: —", 11, MUTED, "bold")
        self.hand_badge.pack(side="right", padx=(0, 14))
        self.tracker_badge = self._label(vheading, "TRACKER: NOT STARTED", 11, WARN, "bold")
        self.tracker_badge.pack(side="right", padx=(0, 14))
        self.video_label = ctk.CTkLabel(video_card, text="\n\n\nCAMERA PREVIEW\n\nPress Start to begin",
            fg_color="#060D16", corner_radius=12, text_color=MUTED,
            font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"))
        self.video_label.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 10))
        vfoot = ctk.CTkFrame(video_card, fg_color="transparent")
        vfoot.grid(row=2, column=0, sticky="ew", padx=17, pady=(0, 13))
        self.source_caption = self._label(vfoot, "Full-resolution Windows webcam feed", 11, MUTED)
        self.source_caption.pack(side="left")
        self.snapshot_button = ctk.CTkButton(vfoot, text="Save frame", width=104, height=28,
            corner_radius=8, fg_color=PANEL_2, text_color=INK, hover_color=BORDER,
            state="disabled", command=self._save_frame)
        self.snapshot_button.pack(side="right")

        sidebar = ctk.CTkFrame(workspace, fg_color="transparent")
        sidebar.grid(row=0, column=1, sticky="nsew")
        sidebar.grid_columnconfigure(0, weight=1)
        sidebar.grid_rowconfigure(2, weight=1)

        prediction = ctk.CTkFrame(sidebar, fg_color=PANEL, corner_radius=17, border_width=1, border_color=BORDER)
        prediction.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        self._label(prediction, "RECOGNIZED SIGN", 12, MUTED, "bold").pack(anchor="w", padx=19, pady=(16, 2))
        self.predicted_letter = self._label(prediction, "—", 70, INK, "bold")
        self.predicted_letter.pack(anchor="w", padx=19, pady=(0, 0))
        self.confidence_value = self._label(prediction, "Confidence  —", 13, MUTED)
        self.confidence_value.pack(anchor="w", padx=19)
        self.prediction_state_value = self._label(prediction, "HOLD SIGN STEADY", 11, WARN, "bold")
        self.prediction_state_value.pack(anchor="w", padx=19, pady=(5, 0))
        self.raw_prediction_value = self._label(prediction, "Current model guess: —", 11, MUTED)
        self.raw_prediction_value.pack(anchor="w", padx=19, pady=(3, 0))
        self.confidence_progress = ctk.CTkProgressBar(prediction, height=8, progress_color=ACCENT,
            fg_color=BORDER, corner_radius=5)
        self.confidence_progress.pack(fill="x", padx=19, pady=(10, 10))
        self.confidence_progress.set(0)
        self.model_status = self._label(prediction, "MODEL NOT LOADED", 11, WARN, "bold")
        self.model_status.pack(anchor="w", padx=19, pady=(0, 18))

        board_card = ctk.CTkFrame(sidebar, fg_color=PANEL, corner_radius=17, border_width=1, border_color=BORDER)
        board_card.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        row = ctk.CTkFrame(board_card, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(13, 7))
        self._label(row, "FPGA PROCESSED PREVIEW", 12, INK, "bold").pack(side="left")
        self.fpga_tag = self._label(row, "OFFLINE", 10, MUTED, "bold")
        self.fpga_tag.pack(side="right")
        self.fpga_label = ctk.CTkLabel(board_card, text="FPGA preview appears when enabled on the board",
            fg_color="#060D16", corner_radius=8, text_color=MUTED,
            font=ctk.CTkFont(size=12))
        self.fpga_label.pack(fill="x", padx=12, pady=(0, 6))
        self._label(board_card, "32 × 32 FPGA test frame • not model input", 11, MUTED).pack(
            anchor="w", padx=15, pady=(0, 11))

        status_card = ctk.CTkFrame(sidebar, fg_color=PANEL, corner_radius=17, border_width=1, border_color=BORDER)
        status_card.grid(row=2, column=0, sticky="nsew")
        self._label(status_card, "PIPELINE STATUS", 12, INK, "bold").pack(anchor="w", padx=18, pady=(15, 9))
        self.camera_flag = self._label(status_card, "●  Camera             Not started", 12, MUTED)
        self.camera_flag.pack(anchor="w", padx=18, pady=3)
        self.fpga_flag = self._label(status_card, "●  PYNQ-Z1 FPGA    Not connected", 12, MUTED)
        self.fpga_flag.pack(anchor="w", padx=18, pady=3)
        self.hand_flag = self._label(status_card, "●  Hand tracking     Not started", 12, MUTED)
        self.hand_flag.pack(anchor="w", padx=18, pady=3)
        self.ml_flag = self._label(status_card, "●  Recognition       Not connected", 12, MUTED)
        self.ml_flag.pack(anchor="w", padx=18, pady=3)
        self.event_label = self._label(status_card, "Ready to start.", 11, MUTED, wraplength=310, justify="left")
        self.event_label.pack(anchor="w", padx=18, pady=(15, 16))

        metrics = ctk.CTkFrame(self, fg_color="transparent")
        metrics.grid(row=3, column=0, sticky="ew", padx=30, pady=(14, 20))
        for i in range(4):
            metrics.grid_columnconfigure(i, weight=1, uniform="metric")
        self.metric_vals = {}
        for i, (key, title) in enumerate([
            ("fps", "VIDEO / LOOP FPS"),
            ("board_fps", "FPGA ROUNDTRIP FPS"),
            ("latency", "FPGA ROUNDTRIP LATENCY"),
            ("resolution", "CAMERA RESOLUTION"),
        ]):
            tile = ctk.CTkFrame(metrics, fg_color=PANEL, corner_radius=13,
                border_width=1, border_color=BORDER)
            tile.grid(row=0, column=i, sticky="ew", padx=(0, 10) if i < 3 else (0, 0))
            self._label(tile, title, 10, MUTED, "bold").pack(anchor="w", padx=17, pady=(12, 3))
            val = self._label(tile, "—", 23, INK, "bold")
            val.pack(anchor="w", padx=17, pady=(0, 12))
            self.metric_vals[key] = val
        self._mode_changed(self.mode.get())

    def _mode_changed(self, value):
        # Keep the segmented control clickable while video is running.
        # A worker's connection mode is fixed at creation, so safely restart
        # the worker when the selection changes instead of silently ignoring it.
        running = self.worker is not None and self.worker.is_alive()
        self.board_ip.configure(
            state="normal" if value != "Webcam only" and not running else "disabled"
        )
        self.camera_choice.configure(state="disabled" if value == "PYNQ USB camera" else "normal")
        self.source_caption.configure(text=("Full-resolution USB camera connected to PYNQ-Z1"
            if value == "PYNQ USB camera" else "Full-resolution Windows webcam feed"))
        if running:
            self._restart_after_mode_change = True
            self._log(f"Switching to {value}; restarting camera stream...")
            self.worker.stop()

    def _camera_changed(self, value):
        running = self.worker is not None and self.worker.is_alive()
        if running:
            self._restart_after_mode_change = True
            self._log(f"Selecting camera {value}; restarting the video stream...")
            self.worker.stop()
        else:
            self._log(f"Camera {value} selected. Press Start. If unsure run FIND_CAMERAS.bat.")

    def _tracking_changed(self):
        enabled = bool(self.track_hands.get())
        if self.worker is not None and self.worker.is_alive():
            self.worker.set_tracking_enabled(enabled)
        if not enabled:
            self.hand_flag.configure(text="●  Hand tracking     Disabled", text_color=MUTED)
            self.hand_badge.configure(text="HANDS: —", text_color=MUTED)
            self.tracker_badge.configure(text="TRACKER: OFF", text_color=MUTED)
        else:
            self.hand_flag.configure(text="●  Hand tracking     Starting...", text_color=WARN)
            self.tracker_badge.configure(text="TRACKER: LOADING", text_color=WARN)

    def _log(self, message):
        t = datetime.now().strftime("%H:%M:%S")
        self.event_label.configure(text=f"{t}  {message}")

    def _start_stream(self):
        if self.worker is not None and self.worker.is_alive():
            return
        source_mode = self.mode.get()
        use_board = source_mode == "Webcam + PYNQ"
        board_camera = source_mode == "PYNQ USB camera"
        camera_index = int(self.camera_choice.get())
        ip = self.board_ip.get().strip()
        if use_board or board_camera:
            try:
                ipaddress.ip_address(ip)
            except ValueError:
                messagebox.showerror("Invalid IP", "Enter a valid PYNQ-Z1 IPv4 address.")
                return
        while not self.events.empty():
            try:
                self.events.get_nowait()
            except queue.Empty:
                break
        while not self.frames.empty():
            try:
                self.frames.get_nowait()
            except queue.Empty:
                break
        self.last_full_frame = None
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        # Do not disable the mode selector: it can safely switch modes live.
        self.board_ip.configure(state="disabled")
        self.status_badge.configure(text="●  STARTING", text_color=WARN)
        self.tracker_badge.configure(text="TRACKER: LOADING" if self.track_hands.get() else "TRACKER: OFF", text_color=WARN if self.track_hands.get() else MUTED)
        self._log("Connecting to PYNQ USB camera..." if board_camera else "Opening Windows webcam...")
        self._last_tracker_phase = None
        self.worker = StreamWorker(self.events, self.frames, use_board=use_board, board_ip=ip,
                                   port=5001, camera_index=camera_index,
                                   track_hands=bool(self.track_hands.get()), source_mode=source_mode)
        self.worker.start()

    def _stop_stream(self):
        # A manual Stop always cancels a pending automatic mode restart.
        self._restart_after_mode_change = False
        if self.worker is not None:
            self.worker.stop()
        self._log("Stopping stream …")
        self.stop_button.configure(state="disabled")

    def _on_stopped(self):
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.mode.configure(state="normal")
        self._mode_changed(self.mode.get())
        self.status_badge.configure(text="●  SYSTEM IDLE", text_color=MUTED)
        self.video_status.configure(text="CAMERA OFF")
        self.camera_flag.configure(text="●  Camera             Not started", text_color=MUTED)
        self.fpga_flag.configure(text="●  PYNQ-Z1 FPGA    Not connected", text_color=MUTED)
        self.fpga_tag.configure(text="OFFLINE", text_color=MUTED)
        self.hand_flag.configure(text="●  Hand tracking     Not started", text_color=MUTED)
        self.hand_badge.configure(text="HANDS: —", text_color=MUTED)
        self.tracker_badge.configure(text="TRACKER: OFF", text_color=MUTED)
        self.snapshot_button.configure(state="disabled")
        self.last_full_frame = None
        self.worker = None
        if self._restart_after_mode_change:
            self._restart_after_mode_change = False
            self._log(f"Starting {self.mode.get()}...")
            # Delay until the previous worker has released the webcam/socket.
            self.after(100, self._start_stream)

    def _process_events(self):
        # Always run only on the Tk/UI thread.
        for _ in range(20):
            try:
                kind, item = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                self._log(item["message"])
                if item.get("camera"):
                    self.camera_flag.configure(text="●  Camera             Connected", text_color=ACCENT)
                if item.get("board"):
                    self.fpga_flag.configure(text="●  PYNQ-Z1 FPGA    Connected", text_color=ACCENT)
            elif kind == "tracking":
                loaded = item["loaded"]
                status = item["status"]
                self.hand_flag.configure(text="●  Hand tracking     " + status,
                                         text_color=ACCENT if loaded else WARN)
                phase = item.get("phase", "ready" if loaded else "error")
                self._last_tracker_phase = phase
                if phase == "error":
                    self.tracker_badge.configure(text="TRACKER: ERROR", text_color=ERROR)
                    self.hand_badge.configure(text="HANDS: ERROR", text_color=ERROR)
                    self.video_status.configure(text="TRACKING SETUP FAILED", text_color=ERROR)
                    self._log(status)
                    messagebox.showwarning("ASTRA Hand Tracking Error",
                        status + "\n\nRun REPAIR_HAND_TRACKING.bat in the extracted ASTRA folder, "
                        "then restart the GUI. See DIAGNOSE_HANDS.bat for a direct webcam test.")
                elif phase == "loading":
                    self.tracker_badge.configure(text="TRACKER: LOADING", text_color=WARN)
                    self._log(status)
                else:
                    self.tracker_badge.configure(text="TRACKER: READY", text_color=ACCENT)
            elif kind == "model":
                loaded = item["loaded"]
                self.model_status.configure(text="MODEL READY" if loaded else item["status"].upper(),
                                            text_color=ACCENT if loaded else WARN)
                self.ml_flag.configure(text="●  Recognition       " + item["status"],
                                       text_color=ACCENT if loaded else MUTED)
            elif kind == "error":
                self.status_badge.configure(text="●  STREAM ERROR", text_color=ERROR)
                self._log(item["message"])
                messagebox.showerror("ASTRA Stream Error", item["message"] +
                    "\n\nCheck PYNQ camera server on TCP 5002 or FPGA receiver on TCP 5001 for selected mode.")
            elif kind == "stopped":
                self._on_stopped()
        try:
            latest_frame = self.frames.get_nowait()
        except queue.Empty:
            pass
        else:
            self._render_frame(latest_frame)
        self.after(40, self._process_events)

    def _render_frame(self, item):
        frame = item.get("annotated", item["original"])
        self.last_full_frame = item["original"].copy()
        tracker_state = item.get("tracking_state", "OFF")
        if not self.track_hands.get() or tracker_state == "OFF":
            self.hand_badge.configure(text="HANDS: —", text_color=MUTED)
        elif tracker_state == "ERROR":
            self.hand_badge.configure(text="HANDS: ERROR", text_color=ERROR)
        elif tracker_state == "LOADING":
            self.hand_badge.configure(text="HANDS: LOADING", text_color=WARN)
        else:
            hand_count = item.get("hand_count", 0)
            self.hand_badge.configure(text=f"HANDS: {hand_count}/2",
                                      text_color=ACCENT if hand_count else WARN)
        h, w = frame.shape[:2]
        # Fit full resolution into preview while preserving aspect ratio.
        target_w = max(self.video_label.winfo_width() - 18, 400)
        target_h = max(self.video_label.winfo_height() - 18, 300)
        scale = min(target_w / w, target_h / h)
        sz = (max(1, int(w * scale)), max(1, int(h * scale)))
        resized = cv2.resize(frame, sz, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        pil = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        self._live_image = ctk.CTkImage(light_image=pil, dark_image=pil, size=sz)
        self.video_label.configure(image=self._live_image, text="")
        self.video_status.configure(text="LIVE", text_color=ACCENT)
        self.status_badge.configure(text="●  LIVE", text_color=ACCENT)
        self.snapshot_button.configure(state="normal")

        processed = item["processed"]
        if processed is not None:
            self.fpga_flag.configure(text="*  PYNQ-Z1 FPGA    Processed frame received", text_color=ACCENT)
        elif self.mode.get() == "PYNQ USB camera":
            self.fpga_flag.configure(text="*  PYNQ-Z1 video   Streaming (FPGA off)", text_color=WARN)
            self.fpga_tag.configure(text="FPGA OFF", text_color=MUTED)
        if processed is not None:
            target_w = max(self.fpga_label.winfo_width() - 26, 250)
            sz = (target_w, 140)
            enlarged = cv2.resize(processed, sz, interpolation=cv2.INTER_NEAREST)
            pil2 = Image.fromarray(cv2.cvtColor(enlarged, cv2.COLOR_BGR2RGB))
            self._fpga_image = ctk.CTkImage(light_image=pil2, dark_image=pil2, size=sz)
            self.fpga_label.configure(image=self._fpga_image, text="")
            self.fpga_tag.configure(text="CONNECTED", text_color=ACCENT)
        self.metric_vals["fps"].configure(text=f"{item['fps']:.1f}")
        self.metric_vals["board_fps"].configure(
            text=f"{item['board_fps']:.1f}" if item["board_fps"] is not None else "—")
        self.metric_vals["latency"].configure(
            text=f"{item['roundtrip_ms']:.1f} ms" if item["roundtrip_ms"] is not None else "—")
        self.metric_vals["resolution"].configure(text=item["resolution"])
        state = item.get("prediction_state", "HOLD SIGN STEADY")
        self.prediction_state_value.configure(text=state,
            text_color=ACCENT if state == "STABLE" else WARN)
        raw = item.get("raw_prediction")
        raw_conf = item.get("raw_confidence")
        self.raw_prediction_value.configure(text=(
            f"Current model guess: {raw} ({raw_conf * 100:.1f}%)"
            if raw is not None and raw_conf is not None else "Current model guess: —"))
        if item["prediction"] is not None:
            self.predicted_letter.configure(text=item["prediction"])
            self.confidence_value.configure(
                text=f"Mean detection score  {item['confidence'] * 100:.1f}%")
            self.confidence_progress.set(item["confidence"])
        else:
            self.predicted_letter.configure(text="—")
            self.confidence_value.configure(text="Mean detection score  —")
            self.confidence_progress.set(0)

    def _save_frame(self):
        if self.last_full_frame is None:
            return
        fname = f"ASTRA_{datetime.now():%Y%m%d_%H%M%S}.png"
        path = filedialog.asksaveasfilename(title="Save ASTRA webcam frame",
            initialfile=fname, defaultextension=".png", filetypes=[("PNG image", "*.png")])
        if path:
            if cv2.imwrite(path, self.last_full_frame):
                self._log(f"Saved {Path(path).name}")
            else:
                messagebox.showerror("Save failed", "Could not save frame to that location.")

    def _on_close(self):
        if self.worker is not None:
            self.worker.stop()
        self.destroy()


if __name__ == "__main__":
    app = AstraGUI()
    app.mainloop()
