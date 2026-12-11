"""Alert delivery. Alerts are logged here and shown on the local dashboard.

Add WhatsApp Business API, SMS, or a store PA system by adding another sender
with the same .send(store_id, alert, clip_path, event_id) method.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)


class LogSender:
    def send(self, store_id, alert, clip_path, event_id):
        log.warning("ALERT #%s %s/%s %s track=%s %s clip=%s", event_id, store_id,
                    alert.camera_id, alert.rule, alert.track_id, alert.details, clip_path)


class MultiSender:
    def __init__(self, senders):
        self.senders = senders

    def send(self, *args):
        for s in self.senders:
            s.send(*args)


def build_sender(cfg: dict) -> MultiSender:
    return MultiSender([LogSender()])
