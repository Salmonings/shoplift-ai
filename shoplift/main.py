"""Entry point: python -m shoplift.main --config config.yaml"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import threading
import time

import cv2
import yaml

from . import posedata
from .alerts import build_sender
from .camera import CameraReader
from .clipper import ClipRecorder
from .events import EventStore
from .rules import RuleConfig, RuleEngine, Zone
from .models import SharedBagDetector, load
from .staff import StaffConfig, staff_score

log = logging.getLogger("shoplift")

ZONE_COLORS = {"high_value": (0, 0, 255), "till": (0, 200, 0), "exit": (255, 0, 255), "floor": (200, 200, 0)}


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for cam in cfg["cameras"]:
        cam["url"] = os.path.expandvars(cam["url"])  # keep camera passwords in env vars
    return cfg


def draw_zones(frame, zones):
    for z in zones:
        pts = [(int(x), int(y)) for x, y in z.polygon]
        color = ZONE_COLORS.get(z.type, (255, 255, 255))
        for i in range(len(pts)):
            cv2.line(frame, pts[i], pts[(i + 1) % len(pts)], color, 2)
        cv2.putText(frame, z.name, pts[0], cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


class CameraWorker(threading.Thread):
    def __init__(self, cam_cfg, global_cfg, store: EventStore, sender, stop: threading.Event,
                 bag_detector: SharedBagDetector | None = None):
        super().__init__(name=f"worker-{cam_cfg['id']}", daemon=True)
        self.cam_id = cam_cfg["id"]
        self.cfg = global_cfg
        self.store = store
        self.sender = sender
        self.stop_evt = stop
        # per-camera overrides: low-risk cameras can run slower to save GPU
        self.fps = float(cam_cfg.get("process_fps", global_cfg.get("process_fps", 8)))
        self.imgsz = int(cam_cfg.get("imgsz", global_cfg.get("imgsz", 640)))
        self.device = global_cfg.get("device", 0)
        self.half = bool(global_cfg.get("half", self.device != "cpu"))
        self.reader = CameraReader(self.cam_id, cam_cfg["url"])
        # one pose model per camera: the tracker keeps per-stream state
        self.model = load(global_cfg.get("model", "yolo11n-pose.pt"), "pose")
        self.staff_cfg = StaffConfig(**global_cfg.get("staff", {}))
        bag_cfg = global_cfg.get("bags", {}) or {}
        self.bag_detector = bag_detector
        self.bag_every = max(1, int(cam_cfg.get("bag_every_n_frames", bag_cfg.get("every_n_frames", 1))))
        self._frame_no = 0
        self._last_bags: list = []
        self.zones = [Zone(z["name"], z["type"], [tuple(p) for p in z["polygon"]])
                      for z in cam_cfg.get("zones", [])]
        rule_cfg = RuleConfig(**{**global_cfg.get("rules", {}), **cam_cfg.get("rules", {})})
        self.engine = RuleEngine(self.cam_id, self.zones, rule_cfg)
        self.clipper = ClipRecorder(global_cfg.get("clip_dir", "data/clips"), self.fps,
                                    global_cfg.get("clip_pre_seconds", 8),
                                    global_cfg.get("clip_post_seconds", 4),
                                    pose_dir=global_cfg.get("pose_dir", "data/pose") or None)
        self.zones_cfg = [{"name": z.name, "type": z.type, "polygon": [list(p) for p in z.polygon]}
                          for z in self.zones]

    def run(self):
        self.reader.start()
        period = 1.0 / self.fps
        last_t = 0.0
        last_cleanup = time.time()
        while not self.stop_evt.is_set():
            frame, ft = self.reader.latest()
            if frame is None or ft == last_t:
                time.sleep(0.01)
                continue
            if ft - last_t < period:
                time.sleep(max(0.0, period - (ft - last_t)))
                continue
            last_t = ft
            try:
                self._process(frame, ft)
            except Exception:
                log.exception("[%s] frame processing failed", self.cam_id)
            if ft - last_cleanup > 10:
                self.engine.cleanup(ft)
                last_cleanup = ft
        self.reader.stop()

    def _process(self, frame, t):
        results = self.model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0],
                                   imgsz=self.imgsz, half=self.half, device=self.device, verbose=False)
        res = next(iter(results), None)
        if res is None:
            return
        # bag detection every N frames; bags barely move between them
        if self.bag_detector is not None and self._frame_no % self.bag_every == 0:
            self._last_bags = self.bag_detector.detect(frame)
        self._frame_no += 1
        bags = self._last_bags

        alerts = []
        staff_ids = set()
        pose_tracks = []
        if res.boxes is not None and res.boxes.id is not None and res.keypoints is not None:
            ids = [int(tid) for tid in res.boxes.id.tolist()]
            boxes = res.boxes.xyxy.tolist()
            kxy = res.keypoints.xy.tolist()
            kconf = res.keypoints.conf.tolist() if res.keypoints.conf is not None else [[1.0] * 17] * len(ids)
            for tid, box, kp, kc in zip(ids, boxes, kxy, kconf):
                kp = [tuple(p) for p in kp]
                score = staff_score(frame, kp, kc, self.staff_cfg)
                alerts += self.engine.update(tid, tuple(box), kp, kc, t, staff_score=score, bags=bags)
                is_staff = self.engine.is_staff(tid)
                pose_tracks.append((tid, box, kp, kc, score, is_staff))
                if is_staff:
                    staff_ids.add(tid)
                    log.debug("[%s] track %s treated as staff", self.cam_id, tid)

        annotated = res.plot(boxes=True, kpt_line=True)
        if res.boxes is not None and res.boxes.id is not None:
            for tid, box in zip(res.boxes.id.tolist(), res.boxes.xyxy.tolist()):
                tid = int(tid)
                if tid in staff_ids:
                    cv2.putText(annotated, "STAFF", (int(box[0]), int(box[3]) - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        for b in bags:
            cv2.rectangle(annotated, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 200, 0), 2)
            cv2.putText(annotated, "bag", (int(b[0]), int(b[1]) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
        draw_zones(annotated, self.zones)
        cv2.putText(annotated, time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)),
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        self.clipper.push(annotated, posedata.frame_record(t, pose_tracks, bags))

        for a in alerts:
            store_id = self.cfg["store_id"]
            name = f"{store_id}_{self.cam_id}_{time.strftime('%Y%m%d_%H%M%S', time.localtime(a.t))}_t{a.track_id}_{a.rule}"
            event_id = self.store.add(store_id, a)

            def done(path, pose_path, a=a, event_id=event_id):
                self.store.set_clip(event_id, path)
                if pose_path:
                    self.store.set_pose(event_id, pose_path)
                self.sender.send(store_id, a, path, event_id)

            header = {"store_id": store_id, "camera_id": self.cam_id, "event_id": event_id,
                      "rule": a.rule, "severity": a.severity, "track_id": a.track_id, "alert_t": a.t,
                      "model": self.cfg.get("model", "yolo11n-pose.pt"), "imgsz": self.imgsz,
                      "zones": self.zones_cfg}
            self.clipper.trigger(name, on_done=done, pose_header=header)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    store = EventStore(cfg.get("event_db", "data/events.db"))
    sender = build_sender(cfg.get("alerts", {}))
    dash = cfg.get("dashboard", {}) or {}
    if dash.get("enabled", True):
        from .dashboard import start_in_thread
        token = os.environ.get(dash.get("token_env", "DASHBOARD_TOKEN")) or None
        start_in_thread(store, cfg["store_id"], dash.get("host", "0.0.0.0"), int(dash.get("port", 8080)), token)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    bag_cfg = cfg.get("bags", {}) or {}
    bag_detector = None
    if bag_cfg.get("enabled", True):
        device = cfg.get("device", 0)
        bag_detector = SharedBagDetector(bag_cfg.get("model", "yolo11n.pt"), device,
                                         float(bag_cfg.get("conf", 0.30)), int(cfg.get("imgsz", 640)),
                                         bool(cfg.get("half", device != "cpu")))
    workers = [CameraWorker(c, cfg, store, sender, stop, bag_detector) for c in cfg["cameras"]]
    for w in workers:
        w.start()
    log.info("running %d camera(s) for store %s", len(workers), cfg["store_id"])
    while not stop.is_set():
        time.sleep(1)
    for w in workers:
        w.join(timeout=5)


if __name__ == "__main__":
    main()
