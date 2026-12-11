"""Convert the models to TensorRT engines (2-3x faster on NVIDIA GPUs).

Run ON EACH STORE PC (or one with the exact same GPU model and driver):

    python -m shoplift.export_trt                    # both default models, FP16, 640px
    python -m shoplift.export_trt --imgsz 480        # smaller input = faster, slightly less accurate

Then point config.yaml at the .engine files it prints. Needs `pip install tensorrt`
(the CUDA 12 build matching your driver). Takes a few minutes per model.
"""
from __future__ import annotations

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["yolo11n-pose.pt", "yolo11n.pt"])
    ap.add_argument("--imgsz", type=int, default=640, help="must match imgsz in config.yaml")
    ap.add_argument("--fp32", action="store_true", help="disable FP16 (only if FP16 gives bad results)")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO

    out = []
    for m in args.models:
        print(f"exporting {m} ...")
        path = YOLO(m).export(format="engine", imgsz=args.imgsz, half=not args.fp32,
                              device=args.device, batch=1, dynamic=False, workspace=4)
        out.append((m, path))

    print("\nDone. Put these in config.yaml:")
    for m, p in out:
        key = "model" if "pose" in m else "bags.model"
        print(f"  {key}: {p}")
    print(f"  imgsz: {args.imgsz}")


if __name__ == "__main__":
    main()
