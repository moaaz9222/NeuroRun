"""Verify saved artifacts and real frozen-model replay against independent test CSV."""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from neurorun.common import ROOT, digest, file_hash, load_config, write_json
from neurorun.control.replay import ReplaySession
from neurorun.data.dataset import load_dataset, read_run
from neurorun.models.bundle import ModelBundle


def main():
    cfg = load_config()
    _, manifest = load_dataset(cfg)
    frozen = json.loads((ROOT / "reports/frozen_release.json").read_text())
    registry = json.loads((ROOT / "reports/training_summary.json").read_text())
    final = json.loads((ROOT / "reports/final_evaluation.json").read_text())
    assert frozen["registry_hash"] == digest(registry) == final["frozen_registry_hash"]
    assert final["manifest_hash"] == manifest["manifest_hash"]
    assert not final["test_used_for_tuning"]
    for relative, expected in frozen["code_files"].items():
        original = ROOT / "references/releases/v1" / relative
        target = original if original.exists() else ROOT / relative
        assert file_hash(target) == expected, f"Archived frozen source differs: {relative}"
    for entry in registry["bundles"]:
        ModelBundle(entry["name"], cfg)
    predictions = pd.read_csv(ROOT / "reports/test_predictions_evaluation_only.csv")
    checks = []
    for name, subject in [(f"personal_{s:03d}", s) for s in range(1, 11)] + [("population", 25)]:
        session = ReplaySession(read_run(subject, 12, cfg), ModelBundle(name, cfg), cfg)
        session.start()
        while session.state == "running":
            session.advance(0.1)
        saved = predictions[
            (predictions.bundle == name)
            & (predictions.subject_id == subject)
            & (predictions.run_id == 12)
        ].set_index("trial_id")
        maximum_difference, decisions = 0.0, 0
        for row in session.trace:
            reference = saved.loc[row["trial_id"]]
            if row["probabilities"] is None:
                assert reference.quality == "invalid"
            else:
                probability = reference[["p_left", "p_right"]].to_numpy(dtype=float)
                delta = float(np.max(abs(np.array(row["probabilities"]) - probability)))
                assert delta < 1e-10, f"Replay differs from offline test: {row['trial_id']}"
                assert (row["status"] == "accepted") == bool(reference.accepted)
                maximum_difference = max(maximum_difference, delta)
            assert "ground_truth" not in row
            decisions += 1
        assert len(session.trace) == len(saved)
        checks.append(
            {
                "bundle": name,
                "source": f"S{subject:03d}R12",
                "decisions": decisions,
                "maximum_probability_difference": maximum_difference,
            }
        )
    write_json(
        ROOT / "reports/v2/legacy_v1_verification.json",
        {
            "passed": True,
            "python_executable": sys.executable,
            "bundles_checked": len(registry["bundles"]),
            "archived_v1_frozen_source_unchanged": True,
            "replay_runtime_version": "v2 backward-compatible replay",
            "test_labels_used_by_controller": False,
            "replay_offline_probability_parity": checks,
            "dataset_manifest_hash": manifest["manifest_hash"],
            "frozen_registry_hash": frozen["registry_hash"],
        },
    )
    print(f"Release verified: {len(checks)} real-model replays match frozen test predictions.")


if __name__ == "__main__":
    main()
