"""Label alerts and measure how good the system is.

    python -m shoplift.review list            # unreviewed alerts
    python -m shoplift.review mark 42 true    # it was real
    python -m shoplift.review mark 43 false "customer with basket"
    python -m shoplift.review stats           # precision per rule and camera
"""
from __future__ import annotations

import argparse
import time

from .events import EventStore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/events.db")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    m = sub.add_parser("mark")
    m.add_argument("id", type=int)
    m.add_argument("label", choices=["true", "false"])
    m.add_argument("note", nargs="?")
    s = sub.add_parser("stats")
    s.add_argument("--days", type=int, default=7)
    args = ap.parse_args()
    db = EventStore(args.db)

    if args.cmd == "list":
        rows = db.query("SELECT id, ts, camera_id, rule, severity, details, clip_path FROM events "
                        "WHERE label IS NULL ORDER BY ts DESC LIMIT 100")
        for r in rows:
            print(f"#{r[0]:<5} {time.strftime('%m-%d %H:%M', time.localtime(r[1]))} "
                  f"{r[2]:<18} {r[3]:<18} {r[4]:<6} {r[5]}\n       {r[6]}")
        print(f"{len(rows)} unreviewed")
    elif args.cmd == "mark":
        db.label(args.id, args.label, args.note)
        print(f"#{args.id} -> {args.label}")
    elif args.cmd == "stats":
        since = time.time() - args.days * 86400
        rows = db.query(
            "SELECT camera_id, rule, COUNT(*), SUM(label='true'), SUM(label='false'), SUM(label IS NULL) "
            "FROM events WHERE ts >= ? GROUP BY camera_id, rule ORDER BY camera_id, rule", (since,))
        print(f"last {args.days} days")
        print(f"{'camera':<18} {'rule':<18} {'alerts':>6} {'real':>5} {'false':>6} {'todo':>5} {'precision':>9}")
        for cam, rule, n, t, f, u in rows:
            t, f = t or 0, f or 0
            prec = f"{100 * t / (t + f):.0f}%" if t + f else "-"
            print(f"{cam:<18} {rule:<18} {n:>6} {t:>5} {f:>6} {u or 0:>5} {prec:>9}")


if __name__ == "__main__":
    main()
