"""Model loading and sharing.

- Pose model: one instance per camera, because the ByteTrack tracker keeps
  per-stream state inside the model object.
- Bag detector: ONE instance shared by all cameras (no tracking needed), guarded
  by a lock. This saves GPU memory with 15 cameras.

Both accept .pt (PyTorch) or .engine (TensorRT, 2-3x faster) files. Make .engine
files with `python -m shoplift.export_trt` ON THE STORE PC: an engine only runs
on the GPU model and driver it was built with.
"""
from __future__ import annotations

import logging
import threading

log = logging.getLogger(__name__)

BAG_CLASSES = [24, 26, 28]  # COCO: backpack, handbag, suitcase


def load(path: str, task: str):
    from ultralytics import YOLO

    if path.endswith(".engine"):
        log.info("loading TensorRT engine %s", path)
    return YOLO(path, task=task)


def estimate_cameras(pose_ms: float, bag_ms: float, fps: float, bag_every: int = 1,
                     headroom: float = 0.8) -> int:
    """How many cameras one GPU can serve, keeping `headroom` of its time busy at most.

    Per camera per second the GPU spends fps * (pose_ms + bag_ms / bag_every) ms.
    """
    per_cam_ms = fps * (pose_ms + (bag_ms / max(1, bag_every) if bag_ms else 0.0))
    if per_cam_ms <= 0:
        return 0
    return int((1000.0 * headroom) // per_cam_ms)


class SharedBagDetector:
    def __init__(self, path: str, device, conf: float, imgsz: int, half: bool):
        self.model = load(path, "detect")
        self.device, self.conf, self.imgsz, self.half = device, conf, imgsz, half
        self._lock = threading.Lock()

    def detect(self, frame) -> list[tuple[float, float, float, float]]:
        with self._lock:
            r = self.model.predict(frame, classes=BAG_CLASSES, conf=self.conf, imgsz=self.imgsz,
                                   half=self.half, device=self.device, verbose=False)[0]
        if r.boxes is None:
            return []
        return [tuple(b) for b in r.boxes.xyxy.tolist()]
