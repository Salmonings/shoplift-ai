import sqlite3
import threading

import numpy as np

from shoplift import posedata
from shoplift.clipper import ClipRecorder
from shoplift.events import EventStore
from shoplift.rules import Alert

KP = [(100.0 + i, 200.0 + i) for i in range(17)]
KC = [0.9] * 17


def rec(t, tid=7):
    return posedata.frame_record(t, [(tid, (10, 20, 110, 320), KP, KC, 0.1, False)], [(50, 60, 90, 120)])


def test_frame_record_round_trip(tmp_path):
    path = posedata.write(tmp_path / "p" / "a.pose.json.gz", {"event_id": 3}, [rec(1.0), rec(1.125)])
    d = posedata.load(path)
    assert d["version"] == 1 and d["keypoint_format"] == "coco17" and d["event_id"] == 3
    tr = d["frames"][1]["tracks"][0]
    assert d["frames"][1]["t"] == 1.125
    assert tr["id"] == 7 and len(tr["kp"]) == 17 and tr["kp"][0] == [100.0, 200.0]
    assert tr["box"] == [10, 20, 110, 320] and tr["is_staff"] is False
    assert d["frames"][0]["bags"] == [[50, 60, 90, 120]]


def test_clipper_saves_pose_for_same_window_as_clip(tmp_path):
    # fps 4, 1 s before + 1 s after -> 4 pre frames, 4 post frames
    c = ClipRecorder(tmp_path / "clips", 4, 1, 1, pose_dir=tmp_path / "pose")
    frame = np.zeros((48, 64, 3), np.uint8)
    for i in range(10):                        # only the last 4 stay in the buffer
        c.push(frame, rec(i))
    got = {}
    done = threading.Event()

    def on_done(clip, pose):
        got.update(clip=clip, pose=pose)
        done.set()

    c.trigger("s_cam_x", on_done=on_done, pose_header={"event_id": 1, "rule": "concealment"})
    for i in range(10, 14):
        c.push(frame, rec(i))
    assert done.wait(30)
    d = posedata.load(got["pose"])
    assert [f["t"] for f in d["frames"]] == [6, 7, 8, 9, 10, 11, 12, 13]
    assert d["rule"] == "concealment" and d["fps"] == 4 and d["frame_size"] == [64, 48]
    assert got["pose"].endswith("s_cam_x.pose.json.gz") and "pose" in got["pose"]


def test_clipper_without_pose_dir_still_works(tmp_path):
    c = ClipRecorder(tmp_path / "clips", 4, 1, 1)
    done = threading.Event()
    got = {}
    c.trigger("x", on_done=lambda clip, pose: (got.update(pose=pose), done.set()))
    for i in range(4):
        c.push(np.zeros((48, 64, 3), np.uint8))
    assert done.wait(30) and got["pose"] is None


def test_event_store_pose_path_and_migration(tmp_path):
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)                 # a database from before pose saving
    con.executescript("""CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
        store_id TEXT NOT NULL, camera_id TEXT NOT NULL, track_id INTEGER, rule TEXT NOT NULL,
        severity TEXT NOT NULL, details TEXT, clip_path TEXT, label TEXT, note TEXT);""")
    con.close()
    s = EventStore(db)
    eid = s.add("s1", Alert("concealment", "high", "cam", 7, 1.0, "2 moves"))
    s.set_pose(eid, "data/pose/a.pose.json.gz")
    assert s.get(eid)["pose_path"] == "data/pose/a.pose.json.gz"


def test_frame_record_unknown_staff_score():
    # staff_score() returns None when the shoulders/collar aren't visible; that must not crash the frame
    kp = [(1.0, 2.0)] * 17
    rec = posedata.frame_record(5.0, [(3, (0, 0, 10, 20), kp, [0.5] * 17, None, False),
                                      (4, (0, 0, 10, 20), kp, [0.5] * 17, 1.0, True)], [])
    assert rec["tracks"][0]["staff_score"] is None
    assert rec["tracks"][1]["staff_score"] == 1.0


def test_old_mp4v_clips_are_converted(tmp_path, monkeypatch):
    import cv2

    from shoplift import clipper
    if not clipper.find_ffmpeg():
        import pytest
        pytest.skip("no ffmpeg")
    clip = tmp_path / "old.mp4"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 8, (64, 48))
    for _ in range(8):
        vw.write(np.zeros((48, 64, 3), np.uint8))
    vw.release()
    assert clipper.needs_fix(clip)
    assert clipper.fix_clips(tmp_path) == (1, 0)
    assert not clipper.needs_fix(clip) and clip.stat().st_size > 0
    assert clipper.fix_clips(tmp_path) == (0, 0)             # already fine: left alone
