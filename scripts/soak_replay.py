"""Real wall-clock soak, repeatedly replaying a development run without UI reruns."""

from __future__ import annotations

import argparse
import time

import numpy as np

from neurorun.common import ROOT, load_config, write_json
from neurorun.control.replay import ReplaySession
from neurorun.control.worker import ReplayWorker
from neurorun.data.dataset import read_run
from neurorun.models.bundle import ModelBundle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=600)
    args = parser.parse_args()
    cfg = load_config()
    worker = ReplayWorker(ReplaySession(read_run(1, 8, cfg), ModelBundle("personal_001", cfg), cfg))
    worker.command("start")
    started, next_progress = time.monotonic(), 60.0
    cycles, decisions, latencies, unique, max_queue = 0, 0, [], set(), 0
    try:
        while time.monotonic() - started < args.seconds:
            snapshot = worker.snapshot()
            if worker.error:
                raise RuntimeError(worker.error)
            max_queue = max(max_queue, worker.mailbox.qsize())
            for row in snapshot["trace"]:
                identity = (row["session_id"], row["trial_id"])
                if identity not in unique:
                    unique.add(identity)
                    decisions += 1
                    latencies.append(row["feature_inference_command_ms"])
            assert len(snapshot["trace"]) == len({r["trial_id"] for r in snapshot["trace"]})
            assert len(worker.session.main_buffer) <= 480
            if snapshot["state"] == "finished":
                with worker.lock:
                    worker.session.export()
                cycles += 1
                worker.command("reset")
                worker.command("start")
            elapsed = time.monotonic() - started
            if elapsed >= next_progress:
                print(
                    f"Soak {elapsed:.0f}s / {args.seconds:.0f}s; {decisions} decisions", flush=True
                )
                next_progress += 60
            time.sleep(0.05)
        report = {
            "passed": True,
            "real_wall_seconds": time.monotonic() - started,
            "speed": 1.0,
            "development_run": "S001R08",
            "completed_runs": cycles,
            "decisions": decisions,
            "max_queue_size": max_queue,
            "duplicate_trial_commands": 0,
            "signal_buffer_samples_limit": 480,
            "feature_inference_command_ms_p50": float(np.median(latencies)),
            "feature_inference_command_ms_p95": float(np.quantile(latencies, 0.95)),
        }
        write_json(ROOT / "reports/soak_test.json", report)
        print(report, flush=True)
    finally:
        worker.close()


if __name__ == "__main__":
    main()
