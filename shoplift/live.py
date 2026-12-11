"""Latest annotated frame per camera, for watching what the detector sees.

Camera workers call `publish()` with the frame they already annotate for clips.
Nothing is JPEG-encoded unless someone is watching: the dashboard asks for
`jpeg()` and each new frame is encoded once, however many screens are open.
"""
from __future__ import annotations

import threading
import time

import cv2


class LiveHub:
    def __init__(self, jpeg_quality: int = 70, max_width: int = 960):
        self.jpeg_quality = int(jpeg_quality)
        self.max_width = int(max_width)
        self._lock = threading.Lock()
        self._frames: dict[str, tuple[object, float, int]] = {}   # cam -> (frame, t, seq)
        self._jpegs: dict[str, tuple[int, bytes]] = {}            # cam -> (seq, bytes)
        self._order: list[str] = []

    def register(self, cam_id: str) -> None:
        """List a camera before its first frame, so it shows as 'connecting'."""
        with self._lock:
            if cam_id not in self._order:
                self._order.append(cam_id)

    def publish(self, cam_id: str, frame, t: float | None = None) -> None:
        with self._lock:
            if cam_id not in self._order:
                self._order.append(cam_id)
            seq = self._frames[cam_id][2] + 1 if cam_id in self._frames else 1
            self._frames[cam_id] = (frame, t if t is not None else time.time(), seq)

    def cameras(self) -> list[dict]:
        now = time.time()
        with self._lock:
            out = []
            for cam in self._order:
                f = self._frames.get(cam)
                out.append({"id": cam, "last_frame_t": f[1] if f else None,
                            "online": bool(f) and now - f[1] < 5})
            return out

    def seq(self, cam_id: str) -> int:
        with self._lock:
            f = self._frames.get(cam_id)
            return f[2] if f else 0

    def has(self, cam_id: str) -> bool:
        with self._lock:
            return cam_id in self._order

    def jpeg(self, cam_id: str) -> tuple[int, bytes | None]:
        """(seq, jpeg bytes) of the newest frame; (0, None) if none yet."""
        with self._lock:
            f = self._frames.get(cam_id)
            if f is None:
                return 0, None
            frame, _, seq = f
            cached = self._jpegs.get(cam_id)
            if cached and cached[0] == seq:
                return cached
        h, w = frame.shape[:2]
        if w > self.max_width:
            frame = cv2.resize(frame, (self.max_width, int(h * self.max_width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            return seq, None
        data = buf.tobytes()
        with self._lock:
            self._jpegs[cam_id] = (seq, data)
        return seq, data
