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
