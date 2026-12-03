"""Audit completed T-development records without importing TensorFlow or reading E."""

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "artifacts/experiments/neurocross_mi/run_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def require(condition, description):
    if not condition:
        raise ValueError(description)


def prediction_metrics(result, labels, expected):
    key, predictions = result["job_path"], result["predictions"]
    require(len(predictions) == len(expected), f"Prediction count: {key}")
    require({row["trial_id"] for row in predictions} == expected, f"Prediction IDs: {key}")
    y = np.asarray([row["true_class"] for row in predictions])
    require(
        np.array_equal(y, [labels[row["trial_id"]] for row in predictions]),
        f"Saved labels differ from original T source: {key}",
    )
    probabilities = np.asarray([row["probabilities"] for row in predictions])
    require(probabilities.shape == (len(expected), 4), f"Probability shape: {key}")
    require(np.isfinite(probabilities).all() and (probabilities >= 0).all(), f"Values: {key}")
    require(np.allclose(probabilities.sum(axis=1), 1, atol=1e-5), f"Probability sums: {key}")
    predicted = probabilities.argmax(axis=1)
    metrics = {
        "trials": len(predictions),
        "accuracy": accuracy_score(y, predicted),
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "f1_macro": f1_score(y, predicted, average="macro", zero_division=0),
    }
    for metric, value in metrics.items():
        require(np.isclose(value, result["metrics"][metric], atol=1e-12), f"Metric: {key}/{metric}")
    return metrics


def verify_artifacts(directory, result):
    key = result["job_path"]
    weights = (directory / result["weights"]).resolve()
    require(weights.is_relative_to(directory.resolve()), f"Weights escape job: {key}")
    require(digest(weights) == result["weights_sha256"], f"Weights: {key}")
    require(
        digest(directory / "normalization.npz") == result["normalization_sha256"],
        f"Normalizer: {key}",
    )


def audit_shared_source(directory, adapted, labels, audited):
    shared_directory = directory.parent / "shared"
    shared = read(shared_directory / "result.json")
    key, run = shared["job_path"], adapted["heldout_run"]
    require((EXPERIMENT / key).resolve() == shared_directory.resolve(), "Shared source path")
    require(shared["subject"] == 0 and shared["recipe"] == "pooled", "Shared source role")
    require(
        all(shared[field] == adapted[field] for field in ("candidate", "heldout_run", "seed")),
        "Shared source configuration",
    )
    if key not in audited:
        split = read(shared_directory / "split.json")
        expected_validation = {
            f"A{subject:02d}TR{run}T{trial:02d}" for subject in range(1, 10) for trial in range(48)
        }
        expected_training = set(labels) - expected_validation
        require(split["session"] == "T", "Shared split must use T")
        require(
            split["shared_excludes_run_for_every_participant"] == run,
            "Shared held-out run metadata",
        )
        require(
            set(split["train_ids"]) == expected_training and len(split["train_ids"]) == 2160,
            "Shared source must exclude the held-out run from every participant",
        )
        require(
            set(split["validation_ids"]) == expected_validation
            and len(split["validation_ids"]) == 432,
            "Shared validation coverage",
        )
        verify_artifacts(shared_directory, shared)
        audited[key] = prediction_metrics(shared, labels, expected_validation)
    configuration = read(directory / "configuration.json")
    require(configuration["shared_source"] == shared["weights_sha256"], "Adaptation source hash")
    with (
        np.load(shared_directory / "normalization.npz", allow_pickle=False) as source_norm,
        np.load(directory / "normalization.npz", allow_pickle=False) as adapted_norm,
    ):
        require(set(source_norm.files) == set(adapted_norm.files), "Normalization keys")
        require(
            all(
                np.array_equal(source_norm[name], adapted_norm[name]) for name in source_norm.files
            ),
            "Adaptation must retain its source's training-only normalization",
        )


def main():
    provenance = read(EXPERIMENT / "provenance.json")
    require(
        read(ROOT / "configs/neurocross_mi/protocol.json") == provenance["protocol"],
        "Current protocol differs from immutable provenance",
    )
    sources = {
        "model": ROOT / "src/neurorun/models/neurocross.py",
        "training": ROOT / "src/neurorun/models/neurocross_training.py",
        "runner": ROOT / "scripts/train_neurocross.py",
    }
    for key, path in sources.items():
        require(digest(path) == provenance["code_sha256"][key], f"Changed source: {key}")

    # Source labels provide an independent check of the saved trial-level labels.
    labels = {}
    for subject in range(1, 10):
        path = ROOT / f"data/raw/bnci2014_001/A{subject:02d}T.mat"
        require(digest(path) == provenance["T_sources"][str(subject)], f"Changed T: {path}")
        blocks = loadmat(path, simplify_cells=True)["data"]
        imagery = [block for block in blocks if np.asarray(block["trial"]).size]
        require(len(imagery) == 6, "Expected six T imagery runs")
        for run, block in enumerate(imagery, 1):
            classes = np.asarray(block["y"], dtype=int).ravel() - 1
            require(len(classes) == 48, "Expected 48 trials per T run")
            require(np.array_equal(np.bincount(classes, minlength=4), [12] * 4), "Class support")
            for trial, label in enumerate(classes):
                labels[f"A{subject:02d}TR{run}T{trial:02d}"] = int(label)

    audited = {}
    rounds = {}
    for summary_path in sorted(EXPERIMENT.glob("*_summary.json")):
        summary = read(summary_path)
        jobs = summary["jobs"]
        manifest = read(summary_path.with_name(summary_path.name.replace("_summary", "_manifest")))
        expected_jobs = {
            (candidate, recipe, subject, run, seed)
            for candidate, recipe in manifest["specs"]
            for subject in manifest["subjects"]
            for run in manifest["runs"]
            for seed in manifest["seeds"]
        }
        actual_jobs = {
            (row["candidate"], row["recipe"], row["subject"], row["heldout_run"], row["seed"])
            for row in jobs
        }
        require(actual_jobs == expected_jobs and len(jobs) == len(expected_jobs), "Round coverage")
        grouped = {}
        for reference in jobs:
            key = reference["job_path"]
            directory = (EXPERIMENT / key).resolve()
            require(directory.is_relative_to(EXPERIMENT.resolve()), "Artifact escapes experiment")
            result = read(directory / "result.json")
            require(
                all(
                    result[field] == reference[field]
                    for field in ("candidate", "recipe", "subject", "heldout_run", "seed")
                ),
                f"Job metadata differs from summary: {key}",
            )
            subject, run = result["subject"], result["heldout_run"]
            split = read(directory / "split.json")
            train_ids, validation_ids = set(split["train_ids"]), set(split["validation_ids"])
            require(split["session"] == "T", f"Non-T split: {key}")
            require(len(train_ids) == 240 and len(split["train_ids"]) == 240, f"Train count: {key}")
            expected = {f"A{subject:02d}TR{run}T{trial:02d}" for trial in range(48)}
            require(
                validation_ids == expected and len(split["validation_ids"]) == 48, f"Split: {key}"
            )
            require(not train_ids & validation_ids, f"Train/validation overlap: {key}")
            require(
                all(
                    re.fullmatch(rf"A{subject:02d}TR[1-6]T[0-4][0-9]", trial) for trial in train_ids
                )
                and train_ids <= labels.keys(),
                f"Invalid training identifiers: {key}",
            )
            metrics = prediction_metrics(result, labels, expected)
            for metric, value in metrics.items():
                require(
                    np.isclose(value, reference["metrics"][metric], atol=1e-12),
                    f"Summary: {key}/{metric}",
                )
            if key not in audited:
                verify_artifacts(directory, result)
                audited[key] = metrics
            if result["recipe"] == "pooled":
                audit_shared_source(directory, result, labels, audited)
            group = grouped.setdefault((result["candidate"], result["recipe"]), {})
            group.setdefault(subject, []).append(metrics["balanced_accuracy"])
        for ranked in summary["ranking"]:
            group = grouped[(ranked["candidate"], ranked["recipe"])]
            mean = float(np.mean([np.mean(values) for values in group.values()]))
            require(
                np.isclose(mean, ranked["mean_participant_ba"], atol=1e-12),
                "Round ranking mismatch",
            )
        rounds[summary_path.stem] = {"records": len(jobs), "ranking": summary["ranking"]}

    output = {
        "status": "passed",
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "E_read": False,
        "source_T_trials": len(labels),
        "unique_completed_jobs_audited": len(audited),
        "unique_job_prediction_records": sum(record["trials"] for record in audited.values()),
        "checks": [
            "Source and protocol hashes",
            "Complete predefined round coverage without missing or duplicate jobs",
            "Original T labels and original-trial splits",
            "Finite normalized four-class probabilities",
            "Independent accuracy, balanced accuracy, and macro F1",
            "Checkpoint and normalization hashes",
            "Shared-source fold exclusion for every participant",
            "Adaptation checkpoint origin and fixed shared normalization",
            "Equal-participant round rankings",
        ],
        "rounds": rounds,
    }
    destination = ROOT / "reports/neurocross_mi/development_audit.json"
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(
        f"Passed: {len(audited)} distinct completed jobs across {len(rounds)} rounds; E not read."
    )


if __name__ == "__main__":
    main()
