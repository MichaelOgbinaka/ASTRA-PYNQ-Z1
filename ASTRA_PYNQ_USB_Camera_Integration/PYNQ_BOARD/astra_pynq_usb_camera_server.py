"""ASTRA: PYNQ-Z1 USB camera -> Ethernet -> Windows GUI.

The webcam is connected to /dev/video0 ON THE PYNQ BOARD.
The Windows laptop does not open a camera for this source mode.

Default: stream full-resolution JPEG from the PYNQ Processing System only.
Optional --fpga: also pass a 32x32 copy through the existing AXI DMA overlay.
             The FPGA preview is separate; YOLO sees original JPEG video.

Protocol: AS01 (4 bytes), JPEG length (u32 big endian), FPGA preview
length (u32 big endian), JPEG payload, optional 4096-byte RGB32 preview.

Requires board-side Python 3.10, v4l2-ctl, OpenCV, NumPy and (for --fpga)
PYNQ Overlay/allocate. Uses TCP port 5002, not the older port 5001.
"""
import argparse
import os
import select
import socket
import struct
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

MAGIC = b'AS01'
HEADER = struct.Struct('!4sII')
PREVIEW_W = 32
PREVIEW_H = 32
PREVIEW_BYTES = PREVIEW_W * PREVIEW_H * 4
MAX_JPEG_BYTES = 2_000_000


class V4L2JPEGCamera:
    """Retrieve original camera MJPEG without a CPU encode on the PYNQ."""
    def __init__(self, device='/dev/video0', width=640, height=480):
        self.device = device
        self.width = width
        self.height = height
        self.proc = None
        self.buffer = bytearray()

    def open(self):
        command = [
            'v4l2-ctl', '-d', self.device,
            f'--set-fmt-video=width={self.width},height={self.height},pixelformat=MJPG',
            '--stream-mmap=3', '--stream-to=-'
        ]
        print('Starting camera:', ' '.join(command), flush=True)
        self.proc = subprocess.Popen(command, stdout=subprocess.PIPE,
                                     stderr=None, bufsize=0)
        if self.proc.stdout is None:
            raise RuntimeError('Could not open v4l2 capture output')

    def read(self):
        # /dev/video0 produces concatenated JPEG frames. Detect SOI/EOI.
        # Read from a pipe with os.read to avoid waiting for a full 64-KB chunk.
        while True:
            begin = self.buffer.find(b'\xff\xd8')
            if begin > 0:
                del self.buffer[:begin]
            if begin >= 0:
                end = self.buffer.find(b'\xff\xd9', 2)
                if end >= 0:
                    jpg = bytes(self.buffer[:end + 2])
                    del self.buffer[:end + 2]
                    if len(jpg) >= 200:
                        return jpg
            if len(self.buffer) > MAX_JPEG_BYTES:
                raise RuntimeError('MJPEG frame exceeds 2 MB; lower camera resolution')
            if self.proc.poll() is not None:
                raise RuntimeError('v4l2-ctl stopped; check camera busy, supported MJPEG format')
            r, _, _ = select.select([self.proc.stdout], [], [], 4.0)
            if not r:
                raise TimeoutError('No MJPEG camera frames for 4 seconds')
            chunk = os.read(self.proc.stdout.fileno(), 32768)
            if not chunk:
                raise RuntimeError('V4L2 camera stopped producing data')
            self.buffer.extend(chunk)

    def close(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
            if self.proc.stdout:
                self.proc.stdout.close()
            self.proc = None


class OpenCVCamera:
    """Alternate reader if direct v4l2-ctl MJPEG capture is not available."""
    def __init__(self, device='/dev/video0', width=640, height=480):
        self.device = device
        self.width = width
        self.height = height
        self.cap = None

    def open(self):
        self.cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f'OpenCV cannot open {self.device}')
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

    def read(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError('OpenCV could not read the PYNQ USB camera')
        ok, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise RuntimeError('OpenCV JPEG encoding failed')
        return jpg.tobytes()

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class FPGAProcessor:
    """Optional, known 32x32 PYNQ AXI DMA image-processing overlay."""
    def __init__(self, bitfile):
        from pynq import Overlay, allocate
        self.overlay = Overlay(str(bitfile))
        dma_names = [k for k, v in self.overlay.ip_dict.items()
                     if ':axi_dma:' in v.get('type', '')]
        if len(dma_names) != 1:
            raise RuntimeError('Expected exactly one AXI DMA: ' + str(dma_names))
        self.dma = getattr(self.overlay, dma_names[0])
        self.input_buffer = allocate(shape=(PREVIEW_W * PREVIEW_H,), dtype=np.uint32)
        self.output_buffer = allocate(shape=(PREVIEW_W * PREVIEW_H,), dtype=np.uint32)
        print('ASTRA AXI DMA ready:', dma_names[0], flush=True)

    def process(self, jpg):
        decoded = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError('Cannot decode MJPEG for FPGA downsample')
        small = cv2.resize(decoded, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.uint32)
        packed = ((rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]).astype('<u4')
        self.input_buffer[:] = packed.reshape(-1)
        self.input_buffer.flush()
        self.output_buffer[:] = 0
        self.output_buffer.flush()
        self.dma.recvchannel.transfer(self.output_buffer)
        self.dma.sendchannel.transfer(self.input_buffer)
        limit = time.monotonic() + 5
        while not (self.dma.recvchannel.idle and self.dma.sendchannel.idle):
            if time.monotonic() > limit:
                raise TimeoutError('AXI DMA timed out. Restart server/reload overlay; do not retry in place.')
            time.sleep(0.001)
        self.dma.sendchannel.wait()
        self.dma.recvchannel.wait()
        self.output_buffer.invalidate()
        return np.asarray(self.output_buffer, dtype='<u4').tobytes()

    def close(self):
        self.input_buffer.freebuffer()
        self.output_buffer.freebuffer()


def run_server(args):
    accelerator = None
    if args.fpga:
        if not Path(args.bit).exists():
            raise FileNotFoundError('FPGA bitstream missing: ' + args.bit)
        accelerator = FPGAProcessor(args.bit)
    print(f'Camera: {args.device}  {args.width}x{args.height} MJPEG', flush=True)
    print(f'FPGA preview: {"ON (32x32 DMA)" if accelerator else "OFF (camera-only test)"}', flush=True)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(('0.0.0.0', args.port))
    listener.listen(1)
    print(f'ASTRA PYNQ USB CAMERA READY - waiting on TCP {args.port}', flush=True)
    try:
        while True:
            client, addr = listener.accept()
            print('Laptop connected:', addr, flush=True)
            source = (V4L2JPEGCamera(args.device, args.width, args.height)
                      if args.backend == 'v4l2' else
                      OpenCVCamera(args.device, args.width, args.height))
            count = 0
            started = time.monotonic()
            try:
                with client:
                    client.settimeout(10.0)
                    source.open()
                    while True:
                        # Request/response prevents a backlog of old frames if
                        # MediaPipe/YOLO on the laptop runs slower than 30 FPS.
                        request = client.recv(1)
                        if not request:
                            break
                        if request != b'F':
                            raise RuntimeError('Unexpected client request byte')
                        jpg = source.read()
                        if len(jpg) > MAX_JPEG_BYTES:
                            raise RuntimeError('Camera JPEG too large')
                        processed = accelerator.process(jpg) if accelerator else b''
                        client.sendall(HEADER.pack(MAGIC, len(jpg), len(processed)) + jpg + processed)
                        count += 1
                        if count % 60 == 0:
                            elapsed = max(1e-6, time.monotonic() - started)
                            print(f'Sent {count} frames | stream {count/elapsed:.1f} FPS | '
                                  f'JPEG {len(jpg)//1024} KB | FPGA {bool(processed)}', flush=True)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                print('Laptop disconnected', flush=True)
            except (OSError, RuntimeError, TimeoutError) as exc:
                print('Stream stopped:', exc, flush=True)
                if isinstance(exc, TimeoutError) and accelerator is not None:
                    print('FPGA may be stalled: restart script to reload bitstream.', flush=True)
                    break
            finally:
                source.close()
    except KeyboardInterrupt:
        print('Server stopped by user', flush=True)
    finally:
        listener.close()
        if accelerator is not None:
            accelerator.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PYNQ camera MJPEG streamer for ASTRA')
    parser.add_argument('--device', default='/dev/video0')
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--backend', choices=['v4l2', 'opencv'], default='v4l2')
    parser.add_argument('--port', type=int, default=5002)
    parser.add_argument('--fpga', action='store_true', help='Enable optional 32x32 AXI DMA image processing')
    parser.add_argument('--bit', default='astra_preprocess.bit')
    run_server(parser.parse_args())
