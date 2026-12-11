"""Keeps a rolling buffer of annotated frames and writes short MP4 clips around alerts.

If a pose_dir is given, the pose record pushed with each frame is buffered too and
saved for the exact same window as the clip (see posedata.py).
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
from collections import deque
from pathlib import Path
from typing import Callable

import cv2

from . import posedata

log = logging.getLogger(__name__)


class _Pending:
    def __init__(self, items, post_needed, path, on_done, pose_path, pose_header):
        self.items = items  # (frame, pose_record) pairs
        self.post_needed = post_needed
        self.path = path
        self.on_done = on_done
        self.pose_path = pose_path
        self.pose_header = pose_header


class ClipRecorder:
    def __init__(self, out_dir: str | Path, fps: float, pre_s: float, post_s: float,
                 pose_dir: str | Path | None = None):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.pose_dir = Path(pose_dir) if pose_dir else None
        self.fps = fps
        self.buffer: deque = deque(maxlen=max(1, int(pre_s * fps)))
        self.post_frames = max(1, int(post_s * fps))
        self.pending: list[_Pending] = []

    def push(self, frame, pose: dict | None = None) -> None:
        item = (frame, pose)
        self.buffer.append(item)
        done = []
        for p in self.pending:
            p.items.append(item)
            p.post_needed -= 1
            if p.post_needed <= 0:
                done.append(p)
        for p in done:
            self.pending.remove(p)
            threading.Thread(target=self._write, args=(p,), daemon=True).start()

    def trigger(self, name: str, on_done: Callable[[str, str | None], None] | None = None,
                pose_header: dict | None = None) -> str:
        """on_done(clip_path, pose_path) runs once the clip (and pose file, if any) is written."""
        path = str(self.out_dir / f"{name}.mp4")
        pose_path = str(self.pose_dir / f"{name}.pose.json.gz") if self.pose_dir else None
        self.pending.append(_Pending(list(self.buffer), self.post_frames, path, on_done,
                                     pose_path, pose_header or {}))
        return path

    def _write(self, p: _Pending) -> None:
        if not p.items:
            return
        # pose first: it is small and fast, and must not be lost if video encoding fails
        pose_path = None
        poses = [pose for _, pose in p.items if pose is not None]
        if p.pose_path and poses:
            try:
                h, w = p.items[0][0].shape[:2]
                pose_path = posedata.write(p.pose_path, {**p.pose_header, "fps": self.fps,
                                                         "frame_size": [w, h]}, poses)
            except Exception:
                log.exception("pose save failed %s", p.pose_path)
        try:
            h, w = p.items[0][0].shape[:2]
            raw = p.path + ".raw.mp4"
            vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            for f, _ in p.items:
                vw.write(f)
            vw.release()
            _to_browser_mp4(raw, p.path)
            log.info("clip saved %s", p.path)
        except Exception:
            log.exception("clip save failed %s", p.path)
        if p.on_done:
            try:
                p.on_done(p.path, pose_path)
            except Exception:  # never let an alert failure kill the pipeline
                log.exception("clip callback failed")


def _to_browser_mp4(src: str, dst: str) -> None:
    """Re-encode to H.264 so browsers can play it. Falls back to the raw file."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        r = subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-preset", "veryfast",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst],
            capture_output=True, text=True,
        )
        if r.returncode == 0:
            os.remove(src)
            return
        log.warning("ffmpeg failed (%s); keeping mp4v clip", r.stderr.strip()[-200:])
    else:
        log.warning("ffmpeg not found; clips will not play in browsers (apt install ffmpeg)")
    os.replace(src, dst)
