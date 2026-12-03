"""A single worker per Streamlit session, with a bounded latest-snapshot mailbox."""

from __future__ import annotations

import queue
import threading
import time

from neurorun.control.replay import ReplaySession


class ReplayWorker:
    def __init__(self, session: ReplaySession):
        self.session = session
        self.lock = threading.RLock()
        self.closed = threading.Event()
        self.mailbox = queue.Queue(maxsize=1)
        self.last_seen = time.monotonic()
        self.speed = 1.0
        self.error = None
        self.last_snapshot = session.snapshot()
        self.thread = threading.Thread(target=self._loop, name="neurorun-replay", daemon=True)
        self.thread.start()

    def _publish(self):
        snapshot = self.session.snapshot()
        try:
            self.mailbox.get_nowait()
        except queue.Empty:
            pass
        self.mailbox.put_nowait(snapshot)

    def _loop(self):
        step = 1 / self.session.cfg["game"]["tick_hz"]
        previous, accumulator = time.monotonic(), 0.0
        published = previous
        try:
            while not self.closed.wait(0.005):
                now = time.monotonic()
                dt, previous = min(now - previous, 0.1), now
                with self.lock:
                    if now - self.last_seen > 120:
                        self.session.stop()
                        self.session.export()
                        self.closed.set()
                        break
                    if self.session.state == "running":
                        accumulator += dt * self.speed
                        while accumulator >= step:
                            if self.session.cfg["game"].get("clock") == "wall":
                                self.session.advance(step, game_dt=step / self.speed)
                            else:
                                self.session.advance(step)
                            accumulator -= step
                    else:
                        accumulator = 0.0
                    if now - published >= 1 / 25:
                        self._publish()
                        published = now
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.session.stop()
            self.closed.set()

    def command(self, action: str, speed=None):
        with self.lock:
            self.last_seen = time.monotonic()
            if speed is not None:
                if not 0.25 <= speed <= 16:
                    raise ValueError("Invalid speed")
                self.speed = float(speed)
            if action not in ("start", "pause", "stop", "reset", "heartbeat"):
                raise ValueError("Unknown playback action")
            if action != "heartbeat":
                if action == "reset" and self.session.trace:
                    self.session.export()
                getattr(self.session, action)()
            self._publish()

    def snapshot(self):
        self.command("heartbeat")
        try:
            self.last_snapshot = self.mailbox.get_nowait()
        except queue.Empty:
            pass
        return self.last_snapshot

    def close(self):
        self.closed.set()
        self.thread.join(timeout=2)
        with self.lock:
            self.session.stop()
            self.session.export()
