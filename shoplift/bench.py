"""Measure how many cameras this PC can handle, before going live.

    python -m shoplift.bench --config config.yaml
    python -m shoplift.bench --config config.yaml --source rtsp://...   # use a real camera frame

Runs the pose model (with tracking) and the bag detector from your config on one
frame, repeatedly, and prints the time per frame and the estimated camera count
at your process_fps and bag_every_n_frames, keeping 20% of the GPU free.
"""
from __future__ import annotations

import argparse
import os
import statistics
import time

import cv2

from .main import load_config
from .models import SharedBagDetector, estimate_cameras, load, quantize_from


def sample_frame(source: str | None):
    if source:
        if os.path.isfile(source):
            return cv2.imread(source)
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        cap = cv2.VideoCapture(os.path.expandvars(source), cv2.CAP_FFMPEG)
        for _ in range(30):
            ok, frame = cap.read()
        cap.release()
        if ok:
            return frame
        raise SystemExit("could not read a frame from --source")
    from ultralytics.utils import ASSETS

    frame = cv2.imread(str(ASSETS / "bus.jpg"))
    if frame is None:
        raise SystemExit("could not load the built-in sample image")
    return cv2.resize(frame, (640, 360))  # typical sub-stream size


def time_it(fn, n: int) -> float:
    for _ in range(10):  # warm-up (CUDA init, TensorRT kernels)
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--source", help="camera URL or image; default: built-in sample at 640x360")
    ap.add_argument("-n", type=int, default=100)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = cfg.get("device", 0)
    imgsz = int(cfg.get("imgsz", 640))
    quantize = quantize_from(cfg)
    fps = float(cfg.get("process_fps", 8))
    bag_cfg = cfg.get("bags", {}) or {}
    bag_every = int(bag_cfg.get("every_n_frames", 1))
    frame = sample_frame(args.source)

    pose = load(cfg.get("model", "yolo11n-pose.pt"), "pose")
    pose_ms = time_it(lambda: pose.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0],
                                         imgsz=imgsz, quantize=quantize, device=device, verbose=False), args.n)
    bag_ms = 0.0
    if bag_cfg.get("enabled", True):
        bags = SharedBagDetector(bag_cfg.get("model", "yolo11n.pt"), device,
                                 float(bag_cfg.get("conf", 0.30)), imgsz, quantize)
        bag_ms = time_it(lambda: bags.detect(frame), args.n)

    n_cfg = len(cfg.get("cameras", []))
    cap = estimate_cameras(pose_ms, bag_ms, fps, bag_every)
    if frame is None:
        raise SystemExit("could not load a frame")
    print(f"frame {frame.shape[1]}x{frame.shape[0]}, imgsz {imgsz}, quantize={quantize}, device={device}")
    print(f"pose + tracking : {pose_ms:6.1f} ms/frame")
    print(f"bag detector    : {bag_ms:6.1f} ms/frame (every {bag_every} frame(s))")
    print(f"at {fps:g} fps     : about {cap} cameras with 20% GPU headroom")
    for f in (6, 8):
        if f != fps:
            print(f"at {f} fps        : about {estimate_cameras(pose_ms, bag_ms, f, bag_every)} cameras")
    if n_cfg:
        verdict = "OK" if cap >= n_cfg else "TOO MANY: lower process_fps, raise bag every_n_frames, use TensorRT or imgsz 480"
        print(f"config has {n_cfg} cameras -> {verdict}")
    print("Note: CPU video decoding is not included. Check `htop` stays under ~70% with all cameras running.")


if __name__ == "__main__":
    main()
