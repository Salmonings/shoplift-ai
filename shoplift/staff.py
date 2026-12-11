"""Staff detection by uniform colour (default: red shirt with black collar).

Looks at the torso region between the shoulder and hip keypoints and measures
how much of it is "uniform red", then checks the collar area just below the neck
for black. Returns a score in [0, 1] per frame; RuleEngine smooths it per track.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 5, 6, 11, 12


@dataclass
class StaffConfig:
    enabled: bool = True
    # OpenCV HSV: H 0-179. Red wraps around 0, so two hue bands.
    red_hue_low: int = 10        # hue <= this ...
    red_hue_high: int = 165      # ... or hue >= this counts as red
    min_saturation: int = 90
    min_value: int = 50
    min_red_fraction: float = 0.35   # share of torso pixels that must be red
    require_collar: bool = True      # also require a black collar (fewer red-shirted customers ignored)
    collar_max_value: int = 70       # "black" = V below this
    min_collar_fraction: float = 0.25
    min_kpt_conf: float = 0.4


def _crop(img, x1, y1, x2, y2):
    h, w = img.shape[:2]
    x1, x2 = max(0, int(min(x1, x2))), min(w, int(max(x1, x2)))
    y1, y2 = max(0, int(min(y1, y2))), min(h, int(max(y1, y2)))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return img[y1:y2, x1:x2]


def red_fraction(bgr, cfg: StaffConfig) -> float:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((h <= cfg.red_hue_low) | (h >= cfg.red_hue_high)) & (s >= cfg.min_saturation) & (v >= cfg.min_value)
    return float(red.mean())


def dark_fraction(bgr, cfg: StaffConfig) -> float:
    v = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2]
    return float((v <= cfg.collar_max_value).mean())


def staff_score(frame, kpts, kconf, cfg: StaffConfig) -> float | None:
    """1.0 = looks like staff, 0.0 = looks like a customer, None = can't tell this frame."""
    if not cfg.enabled or any(kconf[i] < cfg.min_kpt_conf for i in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)):
        return None
    ls, rs, lh, rh = kpts[L_SHOULDER], kpts[R_SHOULDER], kpts[L_HIP], kpts[R_HIP]
    sh_y = (ls[1] + rs[1]) / 2
    hip_y = (lh[1] + rh[1]) / 2
    torso = hip_y - sh_y
    if torso < 15:
        return None
    xs = [ls[0], rs[0], lh[0], rh[0]]
    # inner 70% of the torso box, skipping arms at the edges
    left, right = min(xs), max(xs)
    pad = 0.15 * (right - left)
    body = _crop(frame, left + pad, sh_y + 0.15 * torso, right - pad, hip_y - 0.05 * torso)
    if body is None:
        return None
    red_ok = red_fraction(body, cfg) >= cfg.min_red_fraction
    if not red_ok:
        return 0.0
    if not cfg.require_collar:
        return 1.0
    # collar: small band centred between the shoulders, around the shoulder line
    cx = (ls[0] + rs[0]) / 2
    half = 0.18 * abs(rs[0] - ls[0]) + 2
    collar = _crop(frame, cx - half, sh_y - 0.12 * torso, cx + half, sh_y + 0.08 * torso)
    if collar is None:
        return None
    return 1.0 if dark_fraction(collar, cfg) >= cfg.min_collar_fraction else 0.0
