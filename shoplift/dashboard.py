"""In-store alert screen: a small FastAPI app served by the detection process.

Open http://<store-box-ip>:8080 on the security monitor (or a manager's phone on the
store Wi-Fi). http://<ip>:8080/live shows every camera's annotated feed: boxes,
skeletons, zones and what the rules currently see per person. If a token is configured, open http://<ip>:8080/?token=XXXX once per
device; it is remembered in a cookie.
"""
from __future__ import annotations

import asyncio
import logging
import os
import secrets
import threading
import time
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel

from .events import EventStore

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
COOKIE = "shoplift_token"


class LabelIn(BaseModel):
    label: str          # "true" | "false"
    note: str | None = None


def create_app(store: EventStore, store_id: str, token: str | None = None, live=None,
               live_fps: float = 8.0) -> FastAPI:
    app = FastAPI(title="shoplift-ai", docs_url=None, redoc_url=None)

    def check(request: Request):
        if not token:
            return
        given = request.cookies.get(COOKIE) or request.headers.get("x-token") or ""
        if not secrets.compare_digest(given, token):
            raise HTTPException(401, "missing or wrong token")

    def public(e: dict) -> dict:
        has_clip = bool(e["clip_path"]) and os.path.exists(e["clip_path"])
        return {
            "id": e["id"], "ts": e["ts"], "camera_id": e["camera_id"], "track_id": e["track_id"],
            "rule": e["rule"], "severity": e["severity"], "details": e["details"],
            "label": e["label"], "clip_url": f"/clips/{e['id']}" if has_clip else None,
        }

    def page(request: Request, name: str):
        html = (STATIC / name).read_text(encoding="utf-8").replace("{{STORE_ID}}", store_id)
        resp = HTMLResponse(html)
        q = request.query_params.get("token")
        if token and q:
            if not secrets.compare_digest(q, token):
                raise HTTPException(401, "wrong token")
            resp.set_cookie(COOKIE, q, max_age=365 * 86400, httponly=True, samesite="strict")
        elif token and not secrets.compare_digest(request.cookies.get(COOKIE) or "", token):
            return HTMLResponse("<h2 style='font-family:sans-serif'>Open this page with ?token=… once.</h2>", 401)
        return resp

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return page(request, "dashboard.html")

    @app.get("/live", response_class=HTMLResponse)
    def live_page(request: Request):
        return page(request, "live.html")

    def live_cam(cam_id: str):
        if live is None:
            raise HTTPException(404, "live view is turned off")
        if not live.has(cam_id):
            raise HTTPException(404, "no such camera")

    @app.get("/api/cameras", dependencies=[Depends(check)])
    def cameras():
        return live.cameras() if live is not None else []

    @app.get("/live/{cam_id}.jpg", dependencies=[Depends(check)])
    async def snapshot(cam_id: str):
        live_cam(cam_id)
        _, data = await asyncio.to_thread(live.jpeg, cam_id)
        if data is None:
            raise HTTPException(503, "no frame yet")
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/live/{cam_id}.mjpg", dependencies=[Depends(check)])
    async def stream(cam_id: str):
        live_cam(cam_id)
        period = 1.0 / max(0.5, live_fps)

        async def frames():
            # the boundary goes right after each frame: browsers only paint a part once
            # they see the next boundary, so a still picture would otherwise never show
            yield b"--frame\r\n"
            last, sent_at = -1, 0.0
            while True:
                now = time.monotonic()
                if live.seq(cam_id) != last or now - sent_at > 2:   # resend a still frame now and then
                    last, data = await asyncio.to_thread(live.jpeg, cam_id)
                    if data:
                        sent_at = now
                        yield (b"Content-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode()
                               + b"\r\n\r\n" + data + b"\r\n--frame\r\n")
                await asyncio.sleep(period)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/api/events", dependencies=[Depends(check)])
    def events(since_id: int = 0, limit: int = 50):
        return [public(e) for e in store.recent(since_id, min(limit, 200))]

    @app.get("/api/stats", dependencies=[Depends(check)])
    def stats():
        lt = time.localtime()
        midnight = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))
        rows = store.query(
            "SELECT COUNT(*), SUM(label='true'), SUM(label='false'), SUM(label IS NULL) "
            "FROM events WHERE ts >= ?", (midnight,))
        n, t, f, u = rows[0]
        return {"today": n or 0, "real": t or 0, "false": f or 0, "unreviewed": u or 0}

    @app.post("/api/events/{event_id}/label", dependencies=[Depends(check)])
    def label(event_id: int, body: LabelIn):
        if body.label not in ("true", "false"):
            raise HTTPException(400, "label must be 'true' or 'false'")
        if store.get(event_id) is None:
            raise HTTPException(404, "no such event")
        store.label(event_id, body.label, body.note)
        return {"ok": True}

    @app.get("/clips/{event_id}", dependencies=[Depends(check)])
    def clip(event_id: int):
        e = store.get(event_id)
        if not e or not e["clip_path"] or not os.path.exists(e["clip_path"]):
            raise HTTPException(404, "clip not ready")
        return FileResponse(e["clip_path"], media_type="video/mp4")

    return app


def start_in_thread(store: EventStore, store_id: str, host: str, port: int, token: str | None,
                    live=None, live_fps: float = 8.0):
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(create_app(store, store_id, token, live, live_fps), host=host, port=port,
                                           log_level="warning"))
    threading.Thread(target=server.run, name="dashboard", daemon=True).start()
    log.info("alert screen on http://%s:%d", host, port)
    if live is not None:
        log.info("live camera view on http://%s:%d/live", host, port)
    return server
