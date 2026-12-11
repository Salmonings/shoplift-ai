"""Threaded RTSP reader: always hands out the newest frame, reconnects on failure."""
from __future__ import annotations

import logging
import os
import threading
import time

# Force TCP for RTSP: far fewer smeared/grey frames than UDP on store networks.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2  # noqa: E402

log = logging.getLogger(__name__)


class CameraReader:
    def __init__(self, cam_id: str, url: str):
        self.cam_id = cam_id
        self.url = url
        self._frame = None
        self._frame_t = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"cam-{cam_id}", daemon=True)

    def start(self) -> "CameraReader":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def latest(self):
        """Return (frame, timestamp) or (None, 0) if nothing yet."""
        with self._lock:
            return self._frame, self._frame_t

    def _run(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                log.warning("[%s] cannot open stream, retry in %.0fs", self.cam_id, backoff)
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue
            log.info("[%s] stream connected", self.cam_id)
            backoff = 1.0
            fails = 0
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    fails += 1
                    if fails > 50:
                        log.warning("[%s] stream lost, reconnecting", self.cam_id)
                        break
                    time.sleep(0.02)
                    continue
                fails = 0
                with self._lock:
                    self._frame = frame
                    self._frame_t = time.time()
            cap.release()
