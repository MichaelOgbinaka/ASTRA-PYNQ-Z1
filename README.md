# ASTRA: Real-Time ASL Letter Recognition on PYNQ-Z1

**ELEC 5511 | Hardware–Software Interface | Fall 2026**  
**Author:** Michael Ogbinaka  
**Primary domain:** Assistive technology / embedded vision

## What ASTRA does

ASTRA is a prototype for recognizing letters from the American Sign Language alphabet. An external USB camera connects to a Digilent PYNQ-Z1. The board captures live video and sends it over Ethernet to a Windows application. The application tracks hands, predicts a letter, and displays the model's confidence and performance information.

ASTRA currently recognizes one letter at a time. It is **not** a full sign-language translator. Dynamic letters such as J and Z remain challenging.

## Hardware–software design

**Current camera and AI path:**

```
USB camera --> PYNQ-Z1 Linux/ARM (V4L2 + MJPEG)
                       |
                  Ethernet TCP/5002
                       |
               Windows ASTRA GUI
              (MediaPipe + ML model)
                       |
                Letter + confidence
```

**FPGA experiment:** A separate custom programmable-logic image-processing block communicates with the PYNQ processing system using AXI DMA. The small 32x32 image test is distinct from the full-resolution camera/AI path; it does not mean neural-network inference runs inside FPGA fabric.

## Start the system

1. Attach the USB webcam to the PYNQ-Z1 and connect PYNQ Ethernet to the laptop. Use the correct board power supply and jumper setting.
2. On the PYNQ-Z1, open a terminal in the directory containing `astra_pynq_usb_camera_server.py`:

   ```bash
   python3 -u astra_pynq_usb_camera_server.py
   ```

3. On Windows, install dependencies documented in the GUI's requirements files and start the version of `astra_gui.py` tested with your setup:

   ```powershell
   python astra_gui.py
   ```

4. Select **PYNQ USB camera**, enter the board's current Ethernet address (check with `ip -4 addr show eth0`), enable hand tracking, and click **Start**. The camera server listens on port **5002**.
5. For the separate FPGA experiment, use the project's tested AXI DMA overlay and board-side test scripts. Do not assume the optional `--fpga` switch is validated for every board/image version.

## Models and results

| Evaluation | Images | Result |
| --- | ---: | ---: |
| Pretrained ASL YOLO11n, SignAlphaSet cross-dataset | 520 (20 per letter) | 314 correct, **60.4%** |
| Fine-tuned MobileNetV2 | Nominal 2,600-image test set | **About 62%**, user-reported; verify test log |

The two evaluations use different preprocessing and test conditions. They are not a controlled head-to-head benchmark. The dataset has 26 classes with 1,000 images per letter. A prior 32x32 FPGA round-trip test reported about 30 FPS, but that is **not** the end-to-end AI recognition rate.

## Repository layout

Recommended folders to include when publishing the actual, tested project:

- `pynq/` — Board USB camera server, PYNQ notebooks, overlay startup instructions.
- `fpga/` — Your authored HDL/Tcl/XDC, project setup, generated `.bit` and `.hwh` if applicable.
- `gui/` — Actual Windows GUI source, hand tracker, predictor, requirements, model download instructions.
- `results/` — Evaluation CSV, aggregate metrics, timing tests, screenshots, and plots.
- `paper/` — IEEE paper `.tex` and final PDF.
- `presentation/` — Final `.pptx`, voice-over video link if used.

Do not commit the 1.6 GB SignAlphaSet archive or the Python virtual environment. Keep third-party pretrained models and datasets properly credited and redistribute them only when their licenses permit.

## References and credits

- Digilent PYNQ-Z1: https://digilent.com/reference/programmable-logic/pynq-z1/reference-manual
- Google MediaPipe Hand Landmarker: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python
- Ultralytics YOLO11: https://docs.ultralytics.com/models/yolo11/
- YOLO ASL pretrained weights: https://huggingface.co/ajdanoff/asl-unified-letters-yolo11n-mp
- MobileNetV2: Sandler et al., CVPR 2018.
- SignAlphaSet: https://data.mendeley.com/datasets/8fmvr9m98w/3

**Disclosure:** The project used AI assistance for parts of drafting and software debugging. Third-party models, datasets, libraries, and any reused lab starter materials must be credited in the final submission; they are not claimed as independently developed.
