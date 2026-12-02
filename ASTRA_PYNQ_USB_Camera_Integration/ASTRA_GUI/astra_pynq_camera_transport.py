"""Read the PYNQ-originated USB-camera stream (TCP 5002)."""
import struct
import cv2
import numpy as np
from astra_transport import receive_exact, unpack_frame, FRAME_BYTES

_HEADER = struct.Struct('!4sII')
_MAGIC = b'AS01'
_MAX_JPEG = 2_000_000


def receive_pynq_camera_frame(sock):
    header = receive_exact(sock, _HEADER.size)
    magic, jpeg_size, preview_size = _HEADER.unpack(header)
    if magic != _MAGIC:
        raise ValueError(f'Unexpected PYNQ video stream signature: {magic!r}')
    if not (100 <= jpeg_size <= _MAX_JPEG):
        raise ValueError(f'Invalid PYNQ JPEG frame length: {jpeg_size}')
    if preview_size not in (0, FRAME_BYTES):
        raise ValueError(f'Invalid FPGA preview size: {preview_size}')
    jpg = receive_exact(sock, jpeg_size)
    frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError('PYNQ sent invalid JPEG camera image')
    processed = (unpack_frame(receive_exact(sock, preview_size))
                 if preview_size else None)
    return frame, processed
