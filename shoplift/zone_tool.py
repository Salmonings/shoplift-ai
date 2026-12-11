"""Draw zones on a camera snapshot and print the YAML to paste into config.yaml.

    python -m shoplift.zone_tool --source rtsp://... (or a .jpg)

Left-click: add point · n: finish zone (you'll be asked its name/type in the terminal)
u: undo point · s: print YAML and quit · q: quit
Run this on a machine with a screen (your laptop), not the headless store box.
"""
from __future__ import annotations

import argparse
import os

import cv2
import yaml

TYPES = ["high_value", "till", "exit", "floor"]


def grab(source: str):
    if os.path.isfile(source):
        return cv2.imread(source)
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    cap = cv2.VideoCapture(os.path.expandvars(source), cv2.CAP_FFMPEG)
    for _ in range(30):  # skip the first frames, often grey
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("could not read a frame from the source")
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    args = ap.parse_args()
    base = grab(args.source)
    if base is None:
        raise SystemExit("could not read an image from the source")
    zones, current = [], []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append([x, y])

    cv2.namedWindow("zones")
    cv2.setMouseCallback("zones", on_mouse)
    while True:
        img = base.copy()
        for z in zones:
            pts = z["polygon"]
            for i in range(len(pts)):
                cv2.line(img, tuple(pts[i]), tuple(pts[(i + 1) % len(pts)]), (0, 0, 255), 2)
            cv2.putText(img, f"{z['name']} ({z['type']})", tuple(pts[0]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        for i, p in enumerate(current):
            cv2.circle(img, tuple(p), 4, (0, 255, 255), -1)
            if i:
                cv2.line(img, tuple(current[i - 1]), tuple(p), (0, 255, 255), 2)
        cv2.imshow("zones", img)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("u") and current:
            current.pop()
        elif k == ord("n") and len(current) >= 3:
            name = input("zone name: ").strip() or f"zone{len(zones) + 1}"
            ztype = ""
            while ztype not in TYPES:
                ztype = input(f"zone type {TYPES}: ").strip()
            zones.append({"name": name, "type": ztype, "polygon": list(current)})
            current.clear()
        elif k == ord("s"):
            print(yaml.safe_dump({"zones": zones}, default_flow_style=None, sort_keys=False))
            break
        elif k == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
