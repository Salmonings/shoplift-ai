"""SQLite event log: every alert is stored so staff can label it real / false alarm."""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    store_id    TEXT NOT NULL,
    camera_id   TEXT NOT NULL,
    track_id    INTEGER,
    rule        TEXT NOT NULL,
    severity    TEXT NOT NULL,
    details     TEXT,
    clip_path   TEXT,
    label       TEXT,           -- NULL = unreviewed, 'true' or 'false'
    note        TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
"""


class EventStore:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.executescript(SCHEMA)
        self._lock = threading.Lock()

    def add(self, store_id, alert, clip_path=None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO events(ts, store_id, camera_id, track_id, rule, severity, details, clip_path)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (alert.t, store_id, alert.camera_id, alert.track_id, alert.rule,
                 alert.severity, alert.details, clip_path),
            )
            self._conn.commit()
            return cur.lastrowid

    def label(self, event_id: int, label: str, note: str | None = None) -> None:
        with self._lock:
            self._conn.execute("UPDATE events SET label=?, note=? WHERE id=?", (label, note, event_id))
            self._conn.commit()

    def set_clip(self, event_id: int, clip_path: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE events SET clip_path=? WHERE id=?", (clip_path, event_id))
            self._conn.commit()

    COLUMNS = ("id", "ts", "store_id", "camera_id", "track_id", "rule", "severity",
               "details", "clip_path", "label", "note")

    def recent(self, since_id: int = 0, limit: int = 50) -> list[dict]:
        rows = self.query(
            f"SELECT {', '.join(self.COLUMNS)} FROM events WHERE id > ? ORDER BY id DESC LIMIT ?",
            (since_id, limit))
        return [dict(zip(self.COLUMNS, r)) for r in rows]

    def get(self, event_id: int) -> dict | None:
        rows = self.query(f"SELECT {', '.join(self.COLUMNS)} FROM events WHERE id = ?", (event_id,))
        return dict(zip(self.COLUMNS, rows[0])) if rows else None

    def query(self, sql: str, params=()):
        with self._lock:
            return self._conn.execute(sql, params).fetchall()
