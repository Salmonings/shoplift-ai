import time

from fastapi.testclient import TestClient

from shoplift.dashboard import create_app
from shoplift.events import EventStore
from shoplift.rules import Alert


def make(tmp_path, token=None):
    store = EventStore(tmp_path / "e.db")
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    a = store.add("s1", Alert("bag_concealment", "high", "aisle-1", 7, time.time(), "1 move"))
    store.set_clip(a, str(clip))
    b = store.add("s1", Alert("long_dwell", "low", "aisle-2", 8, time.time(), "50s"))
    return store, TestClient(create_app(store, "store-01", token)), a, b


def test_page_and_events(tmp_path):
    _, c, a, b = make(tmp_path)
    r = c.get("/")
    assert r.status_code == 200 and "store-01" in r.text
    ev = c.get("/api/events").json()
    assert [e["id"] for e in ev] == [b, a]           # newest first
    assert ev[1]["clip_url"] == f"/clips/{a}"
    assert ev[0]["clip_url"] is None                 # no clip yet
    assert c.get("/api/events", params={"since_id": a}).json()[0]["id"] == b


def test_clip_and_label(tmp_path):
    store, c, a, b = make(tmp_path)
    assert c.get(f"/clips/{a}").status_code == 200
    assert c.get(f"/clips/{b}").status_code == 404
    assert c.post(f"/api/events/{a}/label", json={"label": "true"}).json() == {"ok": True}
    assert store.get(a)["label"] == "true"
    assert c.post(f"/api/events/{a}/label", json={"label": "maybe"}).status_code == 400
    assert c.post("/api/events/999/label", json={"label": "true"}).status_code == 404
    s = c.get("/api/stats").json()
    assert s["today"] == 2 and s["real"] == 1 and s["unreviewed"] == 1


def test_token(tmp_path):
    _, c, a, _ = make(tmp_path, token="s3cret")
    assert c.get("/api/events").status_code == 401
    assert c.get("/").status_code == 401
    assert c.get("/?token=wrong").status_code == 401
    assert c.get("/?token=s3cret").status_code == 200   # sets cookie
    assert c.get("/api/events").status_code == 200
    assert c.get(f"/clips/{a}").status_code == 200


def make_live(tmp_path, token=None):
    import numpy as np

    from shoplift.live import LiveHub

    hub = LiveHub()
    hub.register("aisle-1")
    hub.register("door")
    hub.publish("aisle-1", np.zeros((360, 640, 3), dtype=np.uint8))
    store = EventStore(tmp_path / "e.db")
    return hub, TestClient(create_app(store, "store-01", token, live=hub, live_fps=50))


def test_live_page_and_cameras(tmp_path):
    _, c = make_live(tmp_path)
    assert c.get("/live").status_code == 200
    cams = c.get("/api/cameras").json()
    assert [x["id"] for x in cams] == ["aisle-1", "door"]
    assert cams[0]["online"] and not cams[1]["online"]


def test_live_snapshot(tmp_path):
    _, c = make_live(tmp_path)
    r = c.get("/live/aisle-1.jpg")
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"
    assert c.get("/live/door.jpg").status_code == 503     # registered, no frame yet
    assert c.get("/live/nope.jpg").status_code == 404
    assert c.get("/live/nope.mjpg").status_code == 404


def test_live_jpeg_encoded_once_per_frame(tmp_path):
    import numpy as np

    hub, _ = make_live(tmp_path)
    s1, a = hub.jpeg("aisle-1")
    s2, b = hub.jpeg("aisle-1")
    assert s1 == s2 and a is b                             # cached, not re-encoded
    hub.publish("aisle-1", np.zeros((1080, 1920, 3), dtype=np.uint8))
    s3, _ = hub.jpeg("aisle-1")
    assert s3 == s1 + 1


def test_live_mjpeg_stream(tmp_path):
    # a real server: the in-process test client never returns from an endless stream
    import socket
    import threading

    import httpx
    import uvicorn

    hub, _ = make_live(tmp_path)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    app = create_app(EventStore(tmp_path / "s.db"), "s", None, live=hub, live_fps=50)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        with httpx.stream("GET", f"http://127.0.0.1:{port}/live/aisle-1.mjpg", timeout=5) as r:
            assert r.status_code == 200
            assert r.headers["content-type"].startswith("multipart/x-mixed-replace")
            body = b""
            for chunk in r.iter_bytes():
                body += chunk
                if body.count(b"--frame") >= 2:
                    break
            assert body.startswith(b"--frame") and b"\xff\xd8" in body
            assert body.rstrip().endswith(b"--frame")      # frame is closed, so browsers paint it
    finally:
        server.should_exit = True


def test_live_needs_token_and_can_be_off(tmp_path):
    _, c = make_live(tmp_path, token="s3cret")
    assert c.get("/live").status_code == 401
    assert c.get("/api/cameras").status_code == 401
    assert c.get("/live/aisle-1.jpg").status_code == 401
    off = TestClient(create_app(EventStore(tmp_path / "f.db"), "s", None))
    assert off.get("/api/cameras").json() == []
    assert off.get("/live/aisle-1.mjpg").status_code == 404
