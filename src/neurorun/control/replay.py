"""Recorded EEG replay: only consumed samples reach causal filters and inference."""

from __future__ import annotations

import time
import uuid
from collections import deque

import numpy as np

from neurorun.common import ROOT, write_json
from neurorun.control.policy import DecisionPolicy
from neurorun.data.dataset import RecordedRun, trial_windows
from neurorun.game.engine import GameEngine
from neurorun.signal.processing import CausalProcessor, quality_statistics


class ReplaySession:
    def __init__(self, recording: RecordedRun, bundle, cfg: dict):
        if hasattr(bundle, "subject") and bundle.subject != recording.subject:
            raise ValueError("A personal spatial model requires its own recorded subject")
        if hasattr(bundle, "source") and bundle.source != cfg["data"]["source"]:
            raise ValueError("Replay source and spatial model source disagree")
        if bundle.name.startswith("personal_"):
            if int(bundle.name.split("_")[1]) != recording.subject:
                raise ValueError("A personal model requires its own recorded subject")
        self.recording = recording
        self.bundle = bundle
        self.cfg = cfg
        self.windows = trial_windows(recording, cfg)  # no class IDs or T1/T2 codes
        self.processor = CausalProcessor(cfg)
        self.policy = DecisionPolicy(bundle.threshold, getattr(bundle, "n_classes", 2))
        self.game = GameEngine(cfg)
        self.reset()

    def reset(self):
        self.session_id = uuid.uuid4().hex[:12]
        self.processor.reset()
        self.policy.reset()
        self.game.reset()
        self.cursor = 0
        self.clock = 0.0
        self.next_window = 0
        self.state = "ready"
        # Bounded past-sample buffers. No future signal is prefiltered.
        size = self.cfg["signal"]["epoch"]["expected_samples"]
        self.raw_buffer = deque(maxlen=size)
        self.main_buffer = deque(maxlen=size)
        self.bank_buffer = deque(maxlen=size)
        self.trace: list[dict] = []
        self.events = [{"event": "reset", "recorded_seconds": 0.0, "session_id": self.session_id}]
        self.latest = {"quality": "waiting", "probabilities": None, "status": "waiting"}
        self.game.running = False

    def start(self):
        if self.state in ("ready", "paused"):
            self.state = "running"
            self.policy.enabled = True
            self.game.running = True
            self.events.append({"event": "start_or_resume", "recorded_seconds": self.clock})

    def pause(self):
        if self.state == "running":
            self.state = "paused"
            self.game.running = False
            self.events.append({"event": "pause", "recorded_seconds": self.clock})

    def stop(self):
        if self.state != "stopped":
            self.events.append({"event": "stop", "recorded_seconds": self.clock})
        self.state = "stopped"
        self.policy.enabled = False
        self.game.running = False

    def _consume(self, target: int):
        if target <= self.cursor:
            return
        raw = self.recording.raw[:, self.cursor : target]
        main, bank = self.processor.process(raw)
        self.raw_buffer.extend(raw.T)
        self.main_buffer.extend(main.T)
        self.bank_buffer.extend(np.moveaxis(bank, -1, 0))
        self.cursor = target

    def _predict_window(self, window: dict):
        started = time.perf_counter()
        if window["exclusion_reason"] is not None:
            prediction = {
                "quality": "invalid",
                "reason": window["exclusion_reason"],
                "probabilities": None,
            }
        else:
            raw = np.asarray(self.raw_buffer).T
            main = np.asarray(self.main_buffer).T
            bank = np.moveaxis(np.asarray(self.bank_buffer), 0, -1)
            ptp, std = quality_statistics(raw)
            if getattr(self.bundle, "uses_raw_window", False):
                prediction = self.bundle.predict_raw(raw)
            else:
                prediction = self.bundle.predict(main, bank, ptp, std)
        decision = self.policy.decide(window["trial_id"], prediction)
        lane_before = self.game.lane
        applied = self.game.apply_command(decision)
        row = {
            "session_id": self.session_id,
            "trial_id": window["trial_id"],
            "prediction_id": f"{self.session_id}:{window['trial_id']}:prediction",
            "command_id": f"{self.session_id}:{window['trial_id']}:command" if applied else None,
            "window_start_sample": window["start_sample"],
            "window_end_sample": window["end_sample"],
            "sample_cursor": self.cursor,
            "recorded_seconds": self.cursor / self.recording.fs,
            "subject_id": self.recording.subject,
            "run_id": self.recording.run,
            "source_sha256": self.recording.checksum,
            "bundle": self.bundle.name,
            "model_sha256": self.bundle.hash,
            "threshold": self.bundle.threshold,
            **prediction,
            **decision,
            "command_applied": applied,
            "lane": self.game.lane,
            "lane_before": lane_before,
            "score": self.game.score,
            "collisions": self.game.collisions,
            "feature_inference_command_ms": (time.perf_counter() - started) * 1000,
            "signal_window_seconds": self.cfg["signal"]["epoch"]["expected_samples"]
            / self.recording.fs,
            "cue_to_decision_seconds": self.cfg["signal"]["epoch"]["end_seconds_exclusive"],
        }
        self.trace.append(row)
        self.latest = row

    def advance(self, dt: float, game_dt: float | None = None):
        if dt < 0 or dt > 0.1:
            raise ValueError("Replay advances with a bounded fixed step")
        if self.state != "running":
            return
        self.clock += dt
        target = min(int(self.clock * self.recording.fs), self.recording.raw.shape[-1])
        while self.next_window < len(self.windows):
            window = self.windows[self.next_window]
            if window["end_sample"] > target:
                break
            if window["end_sample"] <= self.recording.raw.shape[-1]:
                self._consume(window["end_sample"])
                self._predict_window(window)
            self.next_window += 1
        self._consume(target)
        self.game.step(dt if game_dt is None else game_dt)
        if self.game.game_over:
            self.state = "game_over"
            self.events.append({"event": "game_over", "recorded_seconds": self.clock})
            self.policy.enabled = False
        if self.cursor == self.recording.raw.shape[-1]:
            for window in self.windows[self.next_window :]:
                if window["exclusion_reason"] is not None:
                    self._predict_window(window)
            self.state = "finished"
            self.events.append({"event": "finished", "recorded_seconds": self.clock})
            self.policy.enabled = False
            self.game.running = False

    def snapshot(self) -> dict:
        channels = self.recording.raw.shape[0]
        signal = np.asarray(self.main_buffer).T if self.main_buffer else np.empty((channels, 0))
        raw = np.asarray(self.raw_buffer).T if self.raw_buffer else np.empty((channels, 0))
        return {
            "session_id": self.session_id,
            "state": self.state,
            "seconds": self.cursor / self.recording.fs,
            "duration": self.recording.raw.shape[-1] / self.recording.fs,
            "latest": dict(self.latest),
            "trace": [dict(row) for row in self.trace],
            "events": [dict(row) for row in self.events],
            "game": self.game.snapshot(),
            "signal": signal.copy(),
            "raw": raw.copy(),
        }

    def export(self):
        path = ROOT / "reports/sessions" / f"{self.session_id}.json"
        write_json(
            path,
            {
                "mode": "cue_gated_recorded_replay",
                "state": self.state,
                "subject_id": self.recording.subject,
                "data_source": self.cfg["data"]["source"],
                "run_id": self.recording.run,
                "seed": self.cfg["game"]["obstacle_seed"],
                "final_game": self.game.snapshot(),
                "decisions": self.trace,
                "events": self.events,
            },
        )
        return path
