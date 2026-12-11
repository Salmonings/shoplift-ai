"""Pose sequences saved with each alert, for training the v2 model later.

For every alert, the same window as the clip (pre + post seconds) is written to
<pose_dir>/<name>.pose.json.gz. Each file holds every tracked person in every
analysed frame, not only the person who triggered the alert, so a model can also
learn from the people around them.

File layout (gzipped JSON):
    {
      "version": 1,
      "keypoint_format": "coco17",     # YOLO pose order: nose, eyes, ears, shoulders, ...
      "store_id", "camera_id", "event_id", "rule", "severity", "track_id", "alert_t",
      "fps", "frame_size": [w, h], "model", "imgsz",
      "zones": [{"name", "type", "polygon": [[x, y], ...]}, ...],
      "frames": [
        {"t": 1733900000.12,
         "tracks": [{"id": 7, "box": [x1, y1, x2, y2],
                     "kp": [[x, y] * 17], "kc": [conf * 17],
                     "staff_score": 0.1, "is_staff": false}, ...],
         "bags": [[x1, y1, x2, y2], ...]},
        ...
      ]
    }

"staff_score" is this frame's uniform check (1 = uniform seen, 0 = not) or null
when it could not be checked (shoulders/collar not visible). "is_staff" is the
smoothed decision over time.

Coordinates are pixels in the camera frame. The event's label lives in the
events table (pose_path column), so join on event_id when building a dataset.
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

VERSION = 1


def frame_record(t, tracks, bags) -> dict:
    """Compact per-frame record. tracks: (id, box, kp, kc, staff_score, is_staff)."""
    return {
        "t": round(float(t), 3),
        "tracks": [
            {"id": int(tid),
             "box": [round(float(v), 1) for v in box],
             "kp": [[round(float(x), 1), round(float(y), 1)] for x, y in kp],
             "kc": [round(float(c), 3) for c in kc],
             "staff_score": None if score is None else round(float(score), 3),
             "is_staff": bool(is_staff)}
            for tid, box, kp, kc, score, is_staff in tracks
        ],
        "bags": [[round(float(v), 1) for v in b[:4]] for b in bags],
    }


def write(path: str | Path, header: dict, frames: list[dict]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump({"version": VERSION, "keypoint_format": "coco17", **header, "frames": frames},
                  f, separators=(",", ":"))
    os.replace(tmp, path)  # never leave a half-written file behind
    return str(path)


def load(path: str | Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)
