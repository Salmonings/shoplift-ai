"""Theft-pattern rules on top of tracked people + pose keypoints.

Pure Python (no OpenCV / numpy) so it is easy to unit-test.

COCO-17 keypoint indices used by YOLO pose models.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable

L_SHOULDER, R_SHOULDER = 5, 6
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12

Point = tuple[float, float]


# ---------------------------------------------------------------- geometry
def point_in_polygon(p: Point, poly: list[Point]) -> bool:
    """Ray-casting point-in-polygon test."""
    x, y = p
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def mid(a: Point, b: Point) -> Point:
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


# ---------------------------------------------------------------- config
@dataclass
class Zone:
    name: str
    type: str  # "high_value" | "till" | "exit" | "floor"
    polygon: list[Point]

    def contains(self, p: Point) -> bool:
        return point_in_polygon(p, self.polygon)


@dataclass
class RuleConfig:
    dwell_seconds: float = 45.0           # long stay in a high-value zone
    reach_to_conceal_seconds: float = 1.5  # max time between shelf reach and hand-to-body
    concealment_window_seconds: float = 60.0
    concealment_min_events: int = 2        # how many reach->conceal moves before alerting
    reach_ratio: float = 0.9               # wrist-to-body-centre distance / torso length = "arm extended"
    conceal_hip_ratio: float = 0.30        # wrist-to-hip distance / torso length = "at pocket"
    min_kpt_conf: float = 0.4
    alert_cooldown_seconds: float = 120.0  # per track, per rule
    track_timeout_seconds: float = 30.0
    enable_exit_rule: bool = True
    # staff filter: per-track running average of the per-frame uniform score
    staff_alpha: float = 0.2               # smoothing (higher = reacts faster)
    staff_threshold: float = 0.6           # above this the track is treated as staff
    # staff may restock from a trolley, but not move items into their own bag or pocket.
    # Trolley handling puts hands in front of the belly, so for staff only a hand right
    # at the hip counts as "pocket", "under the shirt" is not checked, and more repeats are needed.
    staff_bag_alerts: bool = True          # shelf -> staff member's own bag: high
    staff_pocket_alerts: bool = True       # shelf -> staff member's pocket: medium
    staff_conceal_hip_ratio: float = 0.15  # tighter than customers' 0.30
    staff_concealment_min_events: int = 3
    # bag concealment: reach to shelf, then hand into a bag the person carries
    bag_min_events: int = 1
    bag_pad_ratio: float = 0.15            # grow bag boxes a little (hand goes inside the opening)


@dataclass
class Alert:
    rule: str        # "bag_concealment" | "concealment" | "staff_bag_concealment" | "staff_concealment"
                     # | "long_dwell" | "exit_without_till"
    severity: str    # "low" | "medium" | "high"
    camera_id: str
    track_id: int
    t: float
    details: str


# ---------------------------------------------------------------- state
@dataclass
class _WristState:
    last_reach_t: float | None = None
    state: str | None = None   # "reach" | "body" | "bag" | None, last frame, for the live view


@dataclass
class _Track:
    first_seen: float
    last_seen: float
    zone_entry: dict[str, float] = field(default_factory=dict)  # zone name -> entry time
    visited_types: set[str] = field(default_factory=set)
    wrists: dict[int, _WristState] = field(
        default_factory=lambda: {L_WRIST: _WristState(), R_WRIST: _WristState()}
    )
    conceal_events: deque = field(default_factory=deque)
    pose_note: str | None = None   # why hands couldn't be judged this frame, for the live view
    bag_events: deque = field(default_factory=deque)
    staff_ema: float | None = None
    last_alert: dict[str, float] = field(default_factory=dict)
    exit_alerted: bool = False


# ---------------------------------------------------------------- engine
class RuleEngine:
    """One engine per camera."""

    def __init__(self, camera_id: str, zones: Iterable[Zone], cfg: RuleConfig | None = None):
        self.camera_id = camera_id
        self.zones = list(zones)
        self.cfg = cfg or RuleConfig()
        self.tracks: dict[int, _Track] = {}

    # -- public -------------------------------------------------------------
    def update(
        self,
        track_id: int,
        bbox: tuple[float, float, float, float],  # x1, y1, x2, y2
        kpts: list[Point],                         # 17 (x, y)
        kconf: list[float],                        # 17 confidences
        t: float,
        staff_score: float | None = None,          # 1 = uniform seen this frame, 0 = not, None = unknown
        bags: list[tuple[float, float, float, float]] | None = None,  # bag boxes in this frame
    ) -> list[Alert]:
        tr = self.tracks.get(track_id)
        if tr is None:
            tr = self.tracks[track_id] = _Track(first_seen=t, last_seen=t)
        tr.last_seen = t
        if staff_score is not None:
            a = self.cfg.staff_alpha
            tr.staff_ema = staff_score if tr.staff_ema is None else (1 - a) * tr.staff_ema + a * staff_score

        foot = ((bbox[0] + bbox[2]) / 2, bbox[3])
        current = [z for z in self.zones if z.contains(foot)]
        current_names = {z.name for z in current}

        # zone bookkeeping
        for z in current:
            tr.zone_entry.setdefault(z.name, t)
            tr.visited_types.add(z.type)
        for name in list(tr.zone_entry):
            if name not in current_names:
                del tr.zone_entry[name]

        staff = self.is_staff(track_id)
        my_bags = self._bags_of(bbox, bags or [])
        alerts: list[Alert] = []
        in_high_value = [z for z in current if z.type == "high_value"]

        if staff:
            # restocking, long stays and walking out to the warehouse are normal for staff;
            # only shelf-to-own-bag / shelf-to-pocket is checked
            if in_high_value and (self.cfg.staff_bag_alerts or self.cfg.staff_pocket_alerts):
                alerts += self._concealment(track_id, tr, kpts, kconf, t, in_high_value[0], my_bags, staff=True)
            else:
                for w in tr.wrists.values():
                    w.last_reach_t = None
                    w.state = None
            return alerts

        if in_high_value:
            alerts += self._concealment(track_id, tr, kpts, kconf, t, in_high_value[0], my_bags)
            alerts += self._dwell(track_id, tr, t, in_high_value)
        else:
            # leaving the zone resets pending reaches
            for w in tr.wrists.values():
                w.last_reach_t = None
                w.state = None

        if self.cfg.enable_exit_rule:
            alerts += self._exit(track_id, tr, t, current)

        return alerts

    def is_staff(self, track_id: int) -> bool:
        tr = self.tracks.get(track_id)
        return bool(tr and tr.staff_ema is not None and tr.staff_ema >= self.cfg.staff_threshold)

    def describe(self, track_id: int, t: float) -> tuple[list[str], str]:
        """What the rules currently see for one person, for drawing on the live view.

        Returns (short text lines, level) where level is "ok", "watch" (a reach is
        pending or moves have been counted) or "alert" (an alert fired in the last 5 s).
        """
        tr = self.tracks.get(track_id)
        if tr is None:
            return [f"#{track_id}"], "ok"
        c = self.cfg
        staff = self.is_staff(track_id)
        lines = [f"#{track_id} STAFF" if staff else f"#{track_id}"]
        if tr.staff_ema is not None and not staff and tr.staff_ema >= c.staff_threshold / 2:
            lines[0] += f" staff?{tr.staff_ema:.0%}"
        for name, entered in tr.zone_entry.items():
            lines.append(f"{name} {int(t - entered)}s")
        if not tr.zone_entry and self.zones:
            lines.append("no zone")
        elif any(z.type == "high_value" and z.name in tr.zone_entry for z in self.zones) and tr.pose_note:
            lines.append(tr.pose_note)
        hands = {"reach": "reaching", "body": "hand at body", "bag": "hand in bag"}
        for side, w in (("L", tr.wrists[L_WRIST]), ("R", tr.wrists[R_WRIST])):
            if w.state:
                lines.append(f"{side}: {hands[w.state]}")
        need = c.staff_concealment_min_events if staff else c.concealment_min_events
        if tr.conceal_events:
            lines.append(f"{'pocket' if staff else 'conceal'} {len(tr.conceal_events)}/{need}")
        if tr.bag_events:
            lines.append(f"bag {len(tr.bag_events)}/{c.bag_min_events}")
        if any(t - at < 5 for at in tr.last_alert.values()):
            level = "alert"
        elif tr.conceal_events or tr.bag_events or any(w.last_reach_t is not None for w in tr.wrists.values()):
            level = "watch"
        else:
            level = "ok"
        return lines, level

    def _bags_of(self, bbox, bags):
        """Bags whose centre lies inside the person's box, widened by 30% each side."""
        x1, y1, x2, y2 = bbox
        mx = 0.3 * (x2 - x1)
        out = []
        for b in bags:
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if x1 - mx <= cx <= x2 + mx and y1 <= cy <= y2:
                px = self.cfg.bag_pad_ratio * (b[2] - b[0])
                py = self.cfg.bag_pad_ratio * (b[3] - b[1])
                out.append((b[0] - px, b[1] - py, b[2] + px, b[3] + py))
        return out

    def cleanup(self, now: float) -> None:
        stale = [tid for tid, tr in self.tracks.items()
                 if now - tr.last_seen > self.cfg.track_timeout_seconds]
        for tid in stale:
            del self.tracks[tid]

    # -- rules --------------------------------------------------------------
    def _concealment(self, tid, tr, kpts, kconf, t, zone, bags=(), staff=False) -> list[Alert]:
        c = self.cfg
        hip_ratio = c.staff_conceal_hip_ratio if staff else c.conceal_hip_ratio
        min_events = c.staff_concealment_min_events if staff else c.concealment_min_events
        check_bag = c.staff_bag_alerts if staff else True
        check_pocket = c.staff_pocket_alerts if staff else True
        prefix = "staff_" if staff else ""
        who = "staff member's " if staff else ""
        need = (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
        for ws in tr.wrists.values():
            ws.state = None
        tr.pose_note = None
        if any(kconf[i] < c.min_kpt_conf for i in need):
            tr.pose_note = "pose unclear"     # shoulders/hips hidden or blurry
            return []
        sh_mid = mid(kpts[L_SHOULDER], kpts[R_SHOULDER])
        hip_mid = mid(kpts[L_HIP], kpts[R_HIP])
        torso = dist(sh_mid, hip_mid)
        if torso < 10:  # person too small / bad pose
            tr.pose_note = "too small"
            return []
        if all(kconf[w] < c.min_kpt_conf for w in tr.wrists):
            tr.pose_note = "hands hidden"
        body_center = mid(sh_mid, hip_mid)

        for w_idx, ws in tr.wrists.items():
            if kconf[w_idx] < c.min_kpt_conf:
                continue
            w = kpts[w_idx]
            in_bag = any(b[0] <= w[0] <= b[2] and b[1] <= w[1] <= b[3] for b in bags)
            d_hip = min(dist(w, kpts[L_HIP]), dist(w, kpts[R_HIP]))
            at_body = d_hip < hip_ratio * torso or (not staff and self._inside_torso(w, kpts, torso))
            reaching = not (at_body or in_bag) and dist(w, body_center) > c.reach_ratio * torso

            ws.state = "bag" if in_bag else "body" if at_body else "reach" if reaching else None
            if reaching:
                ws.last_reach_t = t
            elif (at_body or in_bag) and ws.last_reach_t is not None:
                if t - ws.last_reach_t <= c.reach_to_conceal_seconds:
                    (tr.bag_events if in_bag else tr.conceal_events).append(t)
                ws.last_reach_t = None  # count each reach at most once

        for q in (tr.conceal_events, tr.bag_events):
            while q and t - q[0] > c.concealment_window_seconds:
                q.popleft()

        if check_bag and len(tr.bag_events) >= c.bag_min_events \
                and self._cooldown_ok(tr, prefix + "bag_concealment", t):
            n = len(tr.bag_events)
            tr.bag_events.clear()
            return [Alert(prefix + "bag_concealment", "high", self.camera_id, tid, t,
                          f"{n} shelf-to-{who}own-bag hand movement(s) in zone '{zone.name}'")]

        if check_pocket and len(tr.conceal_events) >= min_events \
                and self._cooldown_ok(tr, prefix + "concealment", t):
            n = len(tr.conceal_events)
            tr.conceal_events.clear()
            return [Alert(prefix + "concealment", "medium" if staff else "high", self.camera_id, tid, t,
                          f"{n} shelf-to-{who}{'pocket' if staff else 'body'} hand movements in zone '{zone.name}'")]
        return []

    @staticmethod
    def _inside_torso(w: Point, kpts: list[Point], torso: float) -> bool:
        xs = [kpts[L_SHOULDER][0], kpts[R_SHOULDER][0], kpts[L_HIP][0], kpts[R_HIP][0]]
        top = min(kpts[L_SHOULDER][1], kpts[R_SHOULDER][1]) + 0.25 * torso  # below the chest line
        bottom = max(kpts[L_HIP][1], kpts[R_HIP][1]) + 0.15 * torso
        return min(xs) <= w[0] <= max(xs) and top <= w[1] <= bottom

    def _dwell(self, tid, tr, t, zones) -> list[Alert]:
        out = []
        for z in zones:
            entered = tr.zone_entry.get(z.name)
            if entered is not None and t - entered >= self.cfg.dwell_seconds \
                    and self._cooldown_ok(tr, f"dwell:{z.name}", t):
                out.append(Alert("long_dwell", "low", self.camera_id, tid, t,
                                 f"{int(t - entered)}s in zone '{z.name}'"))
        return out

    def _exit(self, tid, tr, t, current) -> list[Alert]:
        if tr.exit_alerted or not any(z.type == "exit" for z in current):
            return []
        has_till = any(z.type == "till" for z in self.zones)
        came_from_floor = tr.visited_types & {"high_value", "floor"}
        if has_till and came_from_floor and "till" not in tr.visited_types:
            tr.exit_alerted = True
            tr.last_alert["exit"] = t
            return [Alert("exit_without_till", "medium", self.camera_id, tid, t,
                          "reached exit from shop floor without passing a till")]
        return []

    def _cooldown_ok(self, tr, key, t) -> bool:
        last = tr.last_alert.get(key)
        if last is not None and t - last < self.cfg.alert_cooldown_seconds:
            return False
        tr.last_alert[key] = t
        return True
