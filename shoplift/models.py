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


def quantize_from(cfg: dict) -> int:
    """Inference precision for Ultralytics' `quantize` argument: 16 (FP16) or 32 (FP32).

    `quantize` replaced the deprecated `half` flag (Ultralytics 8.4.80). An old
    `half:` key in config.yaml is still honoured, with a warning, so existing
    store configs keep working. Default: FP16 on a GPU, FP32 on the CPU.
    """
    if "quantize" in cfg and cfg["quantize"] is not None:
        q = cfg["quantize"]
        q = {"fp16": 16, "half": 16, "fp32": 32}.get(str(q).lower(), q)
        if int(q) not in (16, 32):
            raise ValueError(f"quantize must be 16 or 32 for inference, got {cfg['quantize']!r}")
        return int(q)
    if "half" in cfg:
        log.warning("config key 'half' is deprecated: use 'quantize: %d' instead", 16 if cfg["half"] else 32)
        return 16 if cfg["half"] else 32
    return 32 if str(cfg.get("device", 0)) == "cpu" else 16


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
    def __init__(self, path: str, device, conf: float, imgsz: int, quantize: int = 16):
        self.model = load(path, "detect")
        self.device, self.conf, self.imgsz, self.quantize = device, conf, imgsz, quantize
        self._lock = threading.Lock()

    def detect(self, frame) -> list[tuple[float, float, float, float]]:
        with self._lock:
            r = self.model.predict(frame, classes=BAG_CLASSES, conf=self.conf, imgsz=self.imgsz,
                                   quantize=self.quantize, device=self.device, verbose=False)[0]
        if r.boxes is None:
            return []
        return [tuple(b) for b in r.boxes.xyxy.tolist()]
