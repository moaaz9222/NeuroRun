"""Verify actual trained weights against sample-by-sample replay, without label input."""

import argparse
import json

import numpy as np

from neurorun.common import ROOT
from neurorun.control.replay import ReplaySession
from neurorun.models.fusion import read_epochs, save_json
from neurorun.models.fusion_bundle import FusionBundle, read_fusion

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--subjects", nargs="+", type=int, default=[1])
parser.add_argument("--session", choices=["T", "E"], default="T")
args = parser.parse_args()
results, latencies = [], []
for subject in args.subjects:
    bundle = FusionBundle(subject)
    metadata = bundle.metadata
    assert metadata["training_completed"] and metadata["pretrained_weights"] is False
    assert metadata["initial_weights_sha256"] != metadata["final_parameter_sha256"]
    assert metadata["normalization_session"] == "T" and metadata["refit_trials"] == 288
    x, _, _, _, _ = read_epochs(ROOT / "data/raw/bnci2014_001", subject, args.session)
    expected = bundle.predict_batch(x[:48])
    recording, cfg = read_fusion(subject, 1, args.session)
    replay = ReplaySession(recording, bundle, cfg)
    replay.start()
    while replay.state == "running":
        replay.advance(0.1, game_dt=0)
    actual = np.array([row["probabilities"] for row in replay.trace])
    np.testing.assert_allclose(expected, actual, atol=1e-5, rtol=1e-4)
    if subject == args.subjects[0]:
        for annotation in recording.annotations:
            annotation["code"] = "T4"
        modified = ReplaySession(recording, bundle, cfg)
        modified.start()
        while modified.state == "running":
            modified.advance(0.1, game_dt=0)
        np.testing.assert_allclose(
            actual,
            [row["probabilities"] for row in modified.trace],
            atol=1e-7,
        )
        assert [row["action"] for row in replay.trace] == [row["action"] for row in modified.trace]
    latencies.extend(row["feature_inference_command_ms"] for row in replay.trace)
    results.append(
        {
            "subject": subject,
            "trials": len(actual),
            "offline_replay_parity": True,
            "parameter_hash_changed_from_random_initialization": True,
            "weights_sha256": bundle.hash,
        }
    )
    print(f"A{subject:02d} {args.session}: {len(actual)} replay windows verified", flush=True)
result = {
    "session": args.session,
    "subjects": results,
    "changing_labels_did_not_change_commands": True,
    "p95_feature_inference_command_ms": float(np.percentile(latencies, 95)),
    "signal_acquisition_seconds": 4.5,
}
save_json(ROOT / f"reports/fusion/replay_verification_{args.session}.json", result)
print(json.dumps(result, indent=2))
