"""Keeps a rolling buffer of annotated frames and writes short MP4 clips around alerts."""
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

log = logging.getLogger(__name__)


class _Pending:
    def __init__(self, frames, post_needed, path, on_done):
        self.frames = frames
        self.post_needed = post_needed
        self.path = path
        self.on_done = on_done


class ClipRecorder:
    def __init__(self, out_dir: str | Path, fps: float, pre_s: float, post_s: float):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.buffer: deque = deque(maxlen=max(1, int(pre_s * fps)))
        self.post_frames = max(1, int(post_s * fps))
        self.pending: list[_Pending] = []

    def push(self, frame) -> None:
        self.buffer.append(frame)
        done = []
        for p in self.pending:
            p.frames.append(frame)
            p.post_needed -= 1
            if p.post_needed <= 0:
                done.append(p)
        for p in done:
            self.pending.remove(p)
            threading.Thread(target=self._write, args=(p,), daemon=True).start()

    def trigger(self, name: str, on_done: Callable[[str], None] | None = None) -> str:
        path = str(self.out_dir / f"{name}.mp4")
        self.pending.append(_Pending(list(self.buffer), self.post_frames, path, on_done))
        return path

    def _write(self, p: _Pending) -> None:
        if not p.frames:
            return
        h, w = p.frames[0].shape[:2]
        raw = p.path + ".raw.mp4"
        vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        for f in p.frames:
            vw.write(f)
        vw.release()
        _to_browser_mp4(raw, p.path)
        log.info("clip saved %s", p.path)
        if p.on_done:
            try:
                p.on_done(p.path)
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
