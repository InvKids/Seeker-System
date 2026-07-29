"""
Writer video recording + JPEG preview dashboard, jalan di thread sendiri.

Dipakai bersama oleh realtime_seeker.py (kamera) dan test_footage.py
(file video) supaya disk I/O (encode JPEG, tulis .mp4) tidak pernah
memblokir loop deteksi/PID/MAVLink -- itu salah satu sumber latency
terbesar di versi sebelumnya, karena cv2.imwrite() dan writer.write()
dipanggil langsung di tengah loop AI, tiap frame, tanpa throttle.
"""
import os
import queue
import threading
import time

import cv2

from core import config


class OutputWriter(threading.Thread):
    def __init__(self, video_path=None, fps=None):
        super().__init__(daemon=True)
        self.q = queue.Queue(maxsize=4)
        self.running = True
        self._last_jpeg = 0.0
        self._jpeg_interval = (
            1.0 / config.JPEG_PUBLISH_FPS if config.JPEG_PUBLISH_FPS > 0 else 0
        )
        self.writer = None
        if config.RECORD_VIDEO:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(
                video_path or config.VIDEO_OUTPUT,
                fourcc,
                float(fps or config.CAMERA_FPS),
                (config.FRAME_WIDTH, config.FRAME_HEIGHT),
            )
            print(f"Recording ke: {video_path or config.VIDEO_OUTPUT}")

    def submit(self, frame_bgr):
        try:
            self.q.put_nowait(frame_bgr)
        except queue.Full:
            try:
                self.q.get_nowait()  # buang frame terlama -- prioritas latency
            except queue.Empty:
                pass
            try:
                self.q.put_nowait(frame_bgr)
            except queue.Full:
                pass

    def run(self):
        while self.running or not self.q.empty():
            try:
                f = self.q.get(timeout=0.5)
            except queue.Empty:
                continue

            if self.writer is not None:
                self.writer.write(f)

            now = time.time()
            if now - self._last_jpeg >= self._jpeg_interval:
                self._last_jpeg = now
                root, ext = os.path.splitext(config.PREVIEW_JPEG)
                tmp_path = root + ".tmp" + ext
                cv2.imwrite(tmp_path, f, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
                os.replace(tmp_path, config.PREVIEW_JPEG)

    def stop(self):
        self.running = False
        self.join(timeout=3)
        if self.writer is not None:
            self.writer.release()
            print("[INFO] Video tersimpan.")
