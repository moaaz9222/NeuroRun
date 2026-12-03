"""Check published NeuroRun-MI parity, label independence, actions and measured latency."""

import argparse
import copy
import json
import platform
import time
from pathlib import Path

import numpy as np

from neurorun.common import ROOT
from neurorun.control.policy import DecisionPolicy
from neurorun.control.replay import ReplaySession
from neurorun.models import neurocross as nc
from neurorun.models.fusion import save_json, sha256, tensorflow_runtime
from neurorun.models.neurocross_bundle import REGISTRY, NeuroCrossBundle, read_neurocross
from neurorun.models.neurocross_release import verify_release
from neurorun.models.pretrained import ACTIONS


def replay_run(recording, bundle, cfg):
    session = ReplaySession(recording, bundle, cfg)
    session.start()
    tick_latencies = []
    while session.state == "running":
        before = len(session.trace)
        started = time.perf_counter()
        session.advance(0.1, game_dt=0)
        elapsed = (time.perf_counter() - started) * 1000
        if len(session.trace) > before:
            tick_latencies.append(elapsed)
    if len(session.trace) != 48 or session.state != "finished":
        raise ValueError("Replay did not retain all 48 trials")
    for row in session.trace:
        if row["sample_cursor"] != row["window_end_sample"]:
            raise ValueError("Replay used samples beyond the current completed window")
        if row["window_end_sample"] - row["window_start_sample"] != 1000:
            raise ValueError("Replay window differs from training")
        if row["status"] != "accepted" or row["action"] != ACTIONS[row["predicted_class"]]:
            raise ValueError("Four-action mapping or prediction acceptance failed")
    return session, tick_latencies


def verify(experiment, device):
    verify_release(experiment / "release")  # Verify all 27 models before any E read.
    completed = json.loads((experiment / "completion.json").read_text())
    if completed["state"] != "evaluated":
        raise ValueError("Final evaluation is not complete")
    value = json.loads((experiment / "evaluation.json").read_text())
    registry = json.loads(REGISTRY.read_text())
    if registry["evaluation_sha256"] != sha256(experiment / "evaluation.json"):
        raise ValueError("Published registry refers to another evaluation")
    if len(registry["bundles"]) != 9 or {r["subject"] for r in registry["bundles"]} != set(
        range(1, 10)
    ):
        raise ValueError("Published default-seed cohort is incomplete")
    if any(r["seed"] != value["default_seed"] for r in registry["bundles"]):
        raise ValueError("Published deployment seed differs from frozen selection")
    tf = tensorflow_runtime()
    physical_gpus = tf.config.list_physical_devices("GPU")
    if device == "GPU" and not physical_gpus:
        raise RuntimeError("GPU verification requested but no GPU is visible")
    results, full_tick_ms, predict_ms = [], [], []
    device_name = f"/{device}:0"
    with tf.device(device_name):
        for subject in range(1, 10):
            data = nc.read_epochs(ROOT / "data/raw/bnci2014_001", subject, "E")
            bundle = NeuroCrossBundle(subject)
            started = time.perf_counter()
            probabilities = bundle.predict_batch(data["x"])
            batch_seconds = time.perf_counter() - started
            saved = {
                r["trial_id"]: r
                for r in value["predictions"]
                if r["subject"] == subject and r["seed"] == value["default_seed"]
            }
            expected = np.asarray([saved[key]["probabilities"] for key in data["ids"]])
            np.testing.assert_allclose(probabilities, expected, atol=1e-4, rtol=1e-3)
            np.testing.assert_array_equal(probabilities.argmax(axis=1), expected.argmax(axis=1))
            recording, cfg = read_neurocross(subject, 1, "E")
            session, ticks = replay_run(recording, bundle, cfg)
            actual = np.asarray([row["probabilities"] for row in session.trace])
            np.testing.assert_allclose(actual, probabilities[:48], atol=1e-5, rtol=1e-4)
            np.testing.assert_array_equal(actual.argmax(axis=1), probabilities[:48].argmax(axis=1))
            if subject == 1:
                mismatched = copy.deepcopy(recording)
                mismatched.subject = 2
                try:
                    ReplaySession(mismatched, bundle, cfg)
                except ValueError:
                    pass
                else:
                    raise ValueError("A participant model accepted another participant's recording")
                changed = copy.deepcopy(recording)
                for row in changed.annotations:
                    row["code"] = "T4"
                modified, _ = replay_run(changed, bundle, cfg)
                np.testing.assert_allclose(
                    actual, [row["probabilities"] for row in modified.trace], atol=1e-7, rtol=1e-6
                )
                if [r["action"] for r in session.trace] != [r["action"] for r in modified.trace]:
                    raise ValueError("Changing source labels changed game commands")
                for raw in (np.zeros((22, 999)), np.full((22, 1000), np.nan)):
                    if bundle.predict_raw(raw)["quality"] != "invalid":
                        raise ValueError("Invalid raw input was accepted")
                policy = DecisionPolicy(0.25, 4)
                for label, action in enumerate(ACTIONS):
                    decision = policy.decide(
                        f"mapping-check-{label}",
                        {"quality": "valid", "probabilities": np.eye(4)[label].tolist()},
                    )
                    if decision["action"] != action:
                        raise ValueError("Policy does not support all four actions")
            predict_ms.extend(r["feature_inference_command_ms"] for r in session.trace)
            full_tick_ms.extend(ticks)
            results.append(
                {
                    "subject": subject,
                    "E_trials": len(probabilities),
                    "replay_windows": len(actual),
                    "published_evaluation_max_probability_error": float(
                        np.max(abs(probabilities - expected))
                    ),
                    "offline_replay_max_probability_error": float(
                        np.max(abs(actual - probabilities[:48]))
                    ),
                    "batch_288_seconds": batch_seconds,
                    "weights_sha256": bundle.hash,
                }
            )
            print(
                f"{device} A{subject:02d}: 288 E predictions and 48 replay windows passed",
                flush=True,
            )
            del bundle
    report = {
        "status": "passed",
        "device": device,
        "tensorflow": tf.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "visible_gpus": [tf.config.experimental.get_device_details(g) for g in physical_gpus],
        "subjects": results,
        "E_trials_verified": 2592,
        "replay_windows_verified": 432,
        "annotation_label_independence": True,
        "four_action_mapping": True,
        "invalid_raw_input_rejection": True,
        "participant_model_recording_binding": True,
        "feature_inference_command_ms_p50": float(np.median(predict_ms)),
        "feature_inference_command_ms_p95": float(np.percentile(predict_ms, 95)),
        "decision_tick_ms_p50": float(np.median(full_tick_ms)),
        "decision_tick_ms_p95": float(np.percentile(full_tick_ms, 95)),
        "signal_acquisition_seconds": 4.0,
        "latency_includes": "Full decision tick includes consumed-sample filtering, buffers, "
        "quality checks, adapter normalization/filter bank, inference, policy and game step.",
        "latency_excludes": "Signal acquisition, loading, UI rendering and network transit.",
        "benchmark_condition": "Sequential replay; game time held fixed to retain every trial.",
        "evaluation_sha256": sha256(experiment / "evaluation.json"),
        "verification_code_sha256": sha256(__file__),
    }
    save_json(ROOT / f"reports/neurocross_mi/replay_verification_{device.lower()}.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("subjects",)}, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", type=Path, default=ROOT / "artifacts/experiments/neurocross_mi/run_v1"
    )
    parser.add_argument("--device", choices=["CPU", "GPU"], default="CPU")
    args = parser.parse_args()
    verify(args.experiment.resolve(), args.device)
