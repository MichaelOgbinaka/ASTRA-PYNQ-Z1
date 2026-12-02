# ASTRA — PYNQ USB Camera to Windows GUI

**This fixes the camera-location mismatch.** The external camera is physically connected to the PYNQ-Z1 as `/dev/video0`. Windows' Camera 0–5 selector only lists webcams plugged into Windows. Use the NEW **PYNQ USB camera** input mode for the external camera.

## What the program does

```
External USB camera (/dev/video0)
   -> PYNQ-Z1 USB host / Linux V4L2 (640x480 MJPEG)
   -> TCP Ethernet 192.168.137.99:5002
   -> Windows ASTRA GUI
   -> MediaPipe hand landmarks + pretrained YOLO letter predictions
```

Optional after the camera test: PYNQ also copies every incoming image to a **32×32 FPGA AXI DMA image-processing path** and returns that second, low-resolution preview. The full-resolution stream goes to the classifier; the 32×32 preview is not the classification input. The optional FPGA operation has to be tested on the board—it is not yet verified on live PYNQ camera video.

## 1) PYNQ-Z1 — do this first

1. Stop any notebook/Jupyter cell currently using `/dev/video0`. Do not run the old `astra_board_stream.py` while testing this new camera mode.
2. Upload **`PYNQ_BOARD/astra_pynq_usb_camera_server.py`** into `/home/xilinx/jupyter_notebooks/ASTRA` on the PYNQ-Z1. In this folder you should already have `astra_preprocess.bit` and `.hwh` for the later FPGA test.
3. From **PYNQ Terminal**, run:

```bash
cd /home/xilinx/jupyter_notebooks/ASTRA
python3 -u astra_pynq_usb_camera_server.py
```

This uses `v4l2-ctl` and your already-detected `/dev/video0` camera, **640x480 MJPG**. It prints:

```
ASTRA PYNQ USB CAMERA READY - waiting on TCP 5002
```

Keep that terminal open.

If your working camera capture used OpenCV instead of direct v4l2-ctl, try this alternate reader:

```bash
python3 -u astra_pynq_usb_camera_server.py --backend opencv
```

Only one instance should listen on port 5002.

## 2) Windows laptop — start the updated GUI

1. Extract this ZIP into a new folder on the laptop; do not overwrite your previously working GUI.
2. Copy your previously working `hand_landmarker.task` and `asl_unified_letters_yolo11n_mp_best.pt` to **`ASTRA_GUI`**, next to `astra_gui.py`.
3. In **PowerShell**, enter the extracted `ASTRA_GUI` directory and run (or use `RUN_GUI.bat`):

```powershell
python astra_gui.py
```

If packages are missing, run `INSTALL_GUI.bat`; the YOLO model dependencies can be installed using `INSTALL_ASL_MODEL.bat` if needed.

4. In ASTRA, set **INPUT = PYNQ USB camera**, **BOARD IP = 192.168.137.99**, **Track hands = ON**, then click **Start**.

Note: The Windows **CAMERA** index is disabled in `PYNQ USB camera` mode because the external camera is connected to the board, not the laptop.

To test Ethernet from Windows (AFTER starting the board server):

```powershell
Test-NetConnection 192.168.137.99 -Port 5002
```

Expect `TcpTestSucceeded : True`. Port **5002** is this new board-camera server. Port **5001** remains reserved for the original laptop-camera-to-FPGA receiver, which is a different protocol.

## 3) Optional — enable real FPGA processing after the video works

On the PYNQ terminal, stop the new server with Ctrl+C. Ensure the original server on port 5001 is stopped; starting a new overlay can reset its DMA. Make sure the PYNQ folder contains `astra_preprocess.bit` and `astra_preprocess.hwh` with matching names. Start:

```bash
python3 -u astra_pynq_usb_camera_server.py --fpga
```

The GUI still selects **PYNQ USB camera** and uses port **5002**. If FPGA processing succeeds, its small processed output appears in **FPGA PROCESSED PREVIEW** while the full-resolution video remains the model input.

If FPGA DMA times out, stop the server, restart it without `--fpga`, and send the **exact board terminal error**. Do **not** change 32×32 to 40×40 or rebuild a working bitstream yet.

## Troubleshooting

- **Camera works in Jupyter but server stalls:** close the notebook capture and release its camera handle, then retry; use `--backend opencv` if V4L2 streaming has trouble.
- **Connection refused on Windows:** PYNQ terminal needs to show `READY` on port 5002. `ss -lntp | grep ':5002'` should show a LISTEN socket.
- **Black / no preview:** send the board terminal output printed *after the laptop connects*; the V4L2 capture may have failed, even when its device is detected.
- **Model not loaded:** copy `.pt` weights and install `ultralytics` from your prior working model environment. No model training required.
- **Hand landmarks missing:** copy `hand_landmarker.task` from the previously working GUI, or run the included MediaPipe setup helper.
- **Frame rate lower than 30:** 30 FPS is the camera's advertised 640x480 MJPEG capability. Actual end-to-end GUI FPS includes Ethernet, MediaPipe, and YOLO processing and may be lower.
- **AFPGA output empty:** expected while running the board server without `--fpga`.

## Engineering note

This build deliberately distinguishes *camera capture by the PYNQ Processing System* from *FPGA image-processing hardware*. In the optional `--fpga` mode, the FPGA operates on a separate 32x32 thumbnail. We must measure the hardware path before claiming improved recognition accuracy. The pretrained YOLO model previously achieved 60.4% on 520 SignAlphaSet images; temporal smoothing does not fix its underlying errors, and single images cannot validate motion-dependent J/Z.

## Tests

Run offline protocol tests with `python test_protocol.py` from the ZIP root. They test packet framing, JPEG decoding, optional 32x32 FPGA-preview decoding, and that the GUI uses network input without opening a Windows camera. **Live board hardware has not been tested in this environment.**

Model attribution: ajdanoff/asl-unified-letters-yolo11n-mp (Hugging Face, author-published MIT license). MediaPipe Hand Landmarker (Google AI Edge). Cite third-party resources in the project README and final report.
