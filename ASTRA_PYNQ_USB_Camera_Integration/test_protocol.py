"""Offline tests: valid JPEG + 32x32 FPGA preview and GUI worker routing."""
import importlib.util
import os
import queue
import socket
import struct
import sys
import threading
import time
import types
import unittest
from pathlib import Path

ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'ASTRA_GUI'))
sys.path.insert(0,str(ROOT/'PYNQ_BOARD'))

import cv2
import numpy as np
from astra_transport import FRAME_BYTES
from astra_pynq_camera_transport import receive_pynq_camera_frame
from astra_pynq_usb_camera_server import HEADER, MAGIC


def jpg(shape=(480,640)):
    h,w = shape
    a=np.zeros((h,w,3),np.uint8)
    a[...,0] = 80
    a[...,1] = 120
    a[...,2] = 230
    ok, data=cv2.imencode('.jpg',a)
    assert ok
    return data.tobytes()


class TestStream(unittest.TestCase):
    def test_jpeg_only(self):
        x,y=socket.socketpair()
        try:
            raw=jpg()
            x.sendall(HEADER.pack(MAGIC,len(raw),0)+raw)
            frame,p=receive_pynq_camera_frame(y)
            self.assertEqual(frame.shape,(480,640,3))
            self.assertIsNone(p)
            self.assertAlmostEqual(float(frame[1,1,2]),230,delta=2)
        finally: x.close();y.close()

    def test_jpeg_and_fpga(self):
        x,y=socket.socketpair()
        try:
            raw=jpg((320,480))
            fpga=np.full(1024,0x00ff0000,dtype='<u4').tobytes()
            self.assertEqual(len(fpga),FRAME_BYTES)
            x.sendall(HEADER.pack(MAGIC,len(raw),len(fpga))+raw+fpga)
            frame, p=receive_pynq_camera_frame(y)
            self.assertEqual(frame.shape,(320,480,3))
            self.assertEqual(p.shape,(32,32,3))
            self.assertTrue(np.all(p[:,:,2]==255))
        finally: x.close();y.close()

    def test_reject_bad_header(self):
        x,y=socket.socketpair()
        try:
            x.sendall(HEADER.pack(b'NOPE',200,0))
            with self.assertRaisesRegex(ValueError,'signature'):
                receive_pynq_camera_frame(y)
        finally: x.close();y.close()

    def test_frame_request_prevents_backlog(self):
        server=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
        server.bind(('127.0.0.1',0));server.listen(1)
        port=server.getsockname()[1]
        send_times=[]
        def serve():
            connection,_=server.accept()
            with connection:
                for _ in range(3):
                    msg=connection.recv(1)
                    if msg!=b'F':
                        break
                    raw=jpg((50,80))
                    connection.sendall(HEADER.pack(MAGIC,len(raw),0)+raw)
                    send_times.append(time.monotonic())
            server.close()
        t=threading.Thread(target=serve)
        t.start()
        with socket.create_connection(('127.0.0.1',port),timeout=1) as sock:
            sock.settimeout(3)
            for _ in range(3):
                sock.sendall(b'F')
                frame, p=receive_pynq_camera_frame(sock)
                self.assertEqual(frame.shape,(50,80,3))
                self.assertIsNone(p)
        t.join(timeout=3)
        self.assertFalse(t.is_alive())
        self.assertEqual(len(send_times),3)

    def test_worker_pynq_camera_does_not_open_local_camera(self):
        # import actual GUI worker with lightweight CTk stub (no GUI involved).
        # The worker starts with track_hands=False and predictor stubbed off.
        fake=types.ModuleType('customtkinter')
        fake.CTk=object
        fake.set_appearance_mode=lambda _:None
        fake.set_default_color_theme=lambda _:None
        sys.modules['customtkinter']=fake
        import astra_gui
        old_pred=astra_gui._load_optional_predictor
        old_capture=astra_gui.cv2.VideoCapture
        astra_gui._load_optional_predictor=lambda: (None,'Not connected')
        astra_gui.cv2.VideoCapture=lambda *a,**kw: (_ for _ in ()).throw(AssertionError('Windows webcam opened!'))
        srv=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
        srv.bind(('127.0.0.1',5002));srv.listen(1)
        try:
            events=queue.Queue();frames=queue.Queue(maxsize=1)
            worker=astra_gui.StreamWorker(events,frames,use_board=False,board_ip='127.0.0.1',port=5001,
                                          camera_index=0,track_hands=False,source_mode='PYNQ USB camera')
            worker.start()
            conn,addr=srv.accept()
            with conn:
                self.assertEqual(conn.recv(1),b'F')
                raw=jpg((64,80))
                conn.sendall(HEADER.pack(MAGIC,len(raw),0)+raw)
                time.sleep(.08)
                worker.stop()
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
            received=frames.get_nowait()
            self.assertEqual(received['original'].shape,(64,80,3))
            self.assertIsNone(received['processed'])
        finally:
            astra_gui._load_optional_predictor=old_pred
            astra_gui.cv2.VideoCapture=old_capture
            srv.close()


if __name__=='__main__':
    unittest.main(verbosity=2)
