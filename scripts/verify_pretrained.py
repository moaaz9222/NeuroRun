"""Verify original weights, offline/replay parity, and label-blind four-action control."""

import json

import numpy as np

from neurorun.common import ROOT, file_hash, write_json
from neurorun.control.replay import ReplaySession
from neurorun.models.pretrained import MODELS, REPORTS, PretrainedBundle, official_epochs, read_four

manifest = json.loads((ROOT / "references/atcnet_sources.json").read_text(encoding="utf-8"))
checks, latencies = [], []
for subject in range(1, 10):
    expected_hash = next(
        f["sha256"] for f in manifest["files"] if f["path"].endswith(f"subject-{subject}.h5")
    )
    assert file_hash(MODELS / f"atcnet_A{subject:02d}.h5") == expected_hash
    bundle = PretrainedBundle(subject)
    assert bundle.metadata["normalization_session"] == "T"
    epochs, _, _, _ = official_epochs(subject, "E")
    expected = bundle.predict_batch(epochs[:48])
    recording, cfg = read_four(subject, 1, "E")
    replay = ReplaySession(recording, bundle, cfg)
    replay.start()
    while replay.state == "running":
        replay.advance(0.1)
    assert len(replay.trace) == 48
    for row, p in zip(replay.trace, expected, strict=True):
        np.testing.assert_allclose(row["probabilities"], p, rtol=1e-4, atol=1e-5)
        assert row["sample_cursor"] == row["window_end_sample"]
        assert "true_class" not in row and "class_id" not in row
        if row["status"] == "accepted":
            assert row["action"] == ("left", "right", "jump", "duck")[int(p.argmax())]
        latencies.append(row["feature_inference_command_ms"])
    actions = [row.get("action") for row in replay.trace]
    if subject == 1:
        for annotation in recording.annotations:
            annotation["code"] = "T4"
        replay_blind = ReplaySession(recording, bundle, cfg)
        replay_blind.start()
        while replay_blind.state == "running":
            replay_blind.advance(0.1)
        for original, blinded in zip(replay.trace, replay_blind.trace, strict=True):
            np.testing.assert_array_equal(original["probabilities"], blinded["probabilities"])
            assert original["action"] == blinded["action"]
    checks.append(
        {
            "subject": subject,
            "weights_sha256": expected_hash,
            "replay_trials": 48,
            "offline_replay_parity": True,
            "actions_seen": sorted(set(actions)),
        }
    )
    print(f"Verified A{subject:02d}: 48 replay trials; {sorted(set(actions))}", flush=True)
report = {
    "all_nine_upstream_weight_hashes_match": True,
    "normalization_session": "T",
    "normalization_trials_per_subject": 288,
    "all_trials_in_one_E_recording_per_subject_verified": checks,
    "changed_class_annotations_leave_predictions_and_commands_identical": True,
    "feature_inference_command_p95_ms": float(np.quantile(latencies, 0.95)),
    "note": "Latency excludes 4.5-second signal acquisition and browser drawing",
}
write_json(REPORTS / "verification.json", report)
print(json.dumps({k: v for k, v in report.items() if not isinstance(v, list)}, indent=2))
