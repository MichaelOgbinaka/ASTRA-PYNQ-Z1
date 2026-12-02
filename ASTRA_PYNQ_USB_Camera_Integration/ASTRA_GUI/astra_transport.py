"""Wire protocol shared with ASTRA's known-working 32x32 PYNQ stream.

One frame = 1024 unsigned little-endian 32-bit pixels, each 0x00RRGGBB.
The FPGA server returns the same number of bytes per frame.
"""

from __future__ import annotations

import cv2
import numpy as np

WIDTH = 32
HEIGHT = 32
FRAME_BYTES = WIDTH * HEIGHT * 4


def pack_frame(frame_bgr: np.ndarray) -> bytes:
    """Downsample a BGR webcam frame for the existing PYNQ FPGA stream."""
    small_bgr = cv2.resize(frame_bgr, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB).astype(np.uint32)
    packed = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    return packed.astype('<u4').tobytes()


def unpack_frame(data: bytes) -> np.ndarray:
    """Return a 32x32 BGR uint8 preview of a PYNQ-processed frame."""
    if len(data) != FRAME_BYTES:
        raise ValueError(f"Expected {FRAME_BYTES} bytes, got {len(data)}")
    raw = np.frombuffer(data, dtype='<u4')
    rgb = np.stack(((raw >> 16) & 255, (raw >> 8) & 255, raw & 255), axis=-1)
    return cv2.cvtColor(rgb.astype(np.uint8).reshape(HEIGHT, WIDTH, 3), cv2.COLOR_RGB2BGR)


def receive_exact(sock, count: int) -> bytes:
    """Read an entire frame; TCP may return fewer bytes per recv()."""
    data = bytearray()
    while len(data) < count:
        part = sock.recv(count - len(data))
        if not part:
            raise ConnectionError(f"PYNQ closed connection after {len(data)} of {count} bytes")
        data.extend(part)
    return bytes(data)
