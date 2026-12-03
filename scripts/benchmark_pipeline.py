"""Measure full causal filtering + features + model + policy/game advance on real EEG."""

from __future__ import annotations

import platform
import time

import numpy as np

from neurorun.common import ROOT, load_config, write_json
from neurorun.control.replay import ReplaySession
from neurorun.data.dataset import read_run
from neurorun.models.bundle import ModelBundle


def main():
    cfg = load_config()
    session = ReplaySession(read_run(1, 8, cfg), ModelBundle("personal_001", cfg), cfg)
    session.start()
    all_ticks, decision_ticks = [], []
    while session.state == "running":
        count = len(session.trace)
        started = time.perf_counter()
        session.advance(1 / 60)
        elapsed = (time.perf_counter() - started) * 1000
        all_ticks.append(elapsed)
        if len(session.trace) > count:
            decision_ticks.append(elapsed)
    report = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "source": "S001R08 development recording",
        "sampling_rate": 160,
        "channels": cfg["data"]["channels"],
        "window_samples": 480,
        "tick_ms_p50": float(np.median(all_ticks)),
        "tick_ms_p95": float(np.quantile(all_ticks, 0.95)),
        "decision_tick_ms_p50": float(np.median(decision_ticks)),
        "decision_tick_ms_p95": float(np.quantile(decision_ticks, 0.95)),
        "decision_count": len(decision_ticks),
        "includes": "causal chunk filtering, feature extraction, model, policy, game step",
        "excludes": "disk/model loading, UI rendering, real-time signal accumulation",
        "cue_to_decision_recorded_seconds": 3.5,
        "target_decision_execution_p95_ms": 250,
        "passed_execution_target": bool(np.quantile(decision_ticks, 0.95) < 250),
    }
    write_json(ROOT / "reports/pipeline_benchmark.json", report)
    print(report)


if __name__ == "__main__":
    main()
