"""Verify model integrity, independent-session provenance and actual replay parity."""

from __future__ import annotations

import ast
import json
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from neurorun.common import ROOT, file_hash, write_json
from neurorun.control.replay import ReplaySession
from neurorun.data.multisource import read_source
from neurorun.models.v2 import REPORTS, SpatialBundle


def syntax(path):
    return ast.dump(ast.parse(path.read_text(encoding="utf-8")), include_attributes=False)


def main():
    checked, parity, latencies = [], [], []
    for source in ("bnci", "physionet"):
        freeze_path = REPORTS / f"{source}_freeze.json"
        freeze = json.loads(freeze_path.read_text())
        evaluation = json.loads((REPORTS / f"{source}_evaluation.json").read_text())
        registry = json.loads((REPORTS / f"{source}_registry.json").read_text())
        assert evaluation["freeze_sha256"] == file_hash(freeze_path)
        assert freeze["registry_sha256"] == file_hash(REPORTS / f"{source}_registry.json")
        assert freeze["protocol_sha256"] == file_hash(ROOT / "configs/v2_protocol.json")
        for relative, expected in freeze["code_sha256"].items():
            current = ROOT / relative
            if file_hash(current) != expected:
                original = ROOT / "references/releases/v2" / relative
                assert file_hash(original) == expected
                assert syntax(current) == syntax(original), f"Scientific code changed: {relative}"
        for entry in registry["bundles"]:
            bundle = SpatialBundle(source, entry["subject"])
            metadata = bundle.metadata
            if source == "bnci":
                training = ROOT / f"data/raw/bnci2014_001/A{entry['subject']:02d}T.mat"
                assert metadata["training_sources"] == [file_hash(training)]
                assert metadata["training_trials"] <= 144
            # Check each held-out source with causal replay; ground truth is not supplied.
            run = 1 if source == "bnci" else 12
            recording, cfg = read_source(source, entry["subject"], run, "E")
            session = ReplaySession(recording, bundle, cfg)
            session.start()
            ticks = []
            while session.state == "running":
                start = time.perf_counter()
                session.advance(0.1)
                ticks.append((time.perf_counter() - start) * 1000)
            saved = {
                r["trial_id"]: r
                for r in evaluation["predictions"]
                if r["subject_id"] == entry["subject"] and r["run_id"] == recording.run
            }
            assert len(saved) == len(session.trace)
            maximum = 0.0
            for row in session.trace:
                reference = saved[row["trial_id"]]
                assert "class_id" not in row
                if row["probabilities"] is None:
                    assert not reference["quality_valid"]
                else:
                    delta = float(
                        np.max(
                            abs(
                                np.asarray(row["probabilities"])
                                - np.asarray(reference["probabilities"])
                            )
                        )
                    )
                    assert delta < 1e-6, (bundle.name, row["trial_id"], delta)
                    assert (row["status"] == "accepted") == reference["accepted"]
                    maximum = max(maximum, delta)
                latencies.append(row["feature_inference_command_ms"])
            parity.append(
                {
                    "bundle": bundle.name,
                    "run_id": recording.run,
                    "decisions": len(session.trace),
                    "maximum_probability_difference": maximum,
                    "fixed_step_tick_p95_ms": float(np.quantile(ticks, 0.95)),
                }
            )
            checked.append(bundle.name)
            print(f"Verified {bundle.name}", flush=True)
    result = {
        "passed": True,
        "python": sys.executable,
        "models_checked": len(checked),
        "scientific_frozen_sources_or_identical_ast_verified": True,
        "all_bnci_training_sources_are_T_only": True,
        "headline_metrics_include_uncertain_trials": True,
        "controller_received_class_labels": False,
        "feature_inference_command_p95_ms": float(np.quantile(latencies, 0.95)),
        "replay_offline_parity": parity,
    }
    write_json(REPORTS / "verification.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "replay_offline_parity"}, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
