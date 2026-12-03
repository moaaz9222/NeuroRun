"""Independently audit a completed frozen E evaluation; never trains or selects models."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.metrics import average_precision_score, roc_auc_score

from neurorun.common import ROOT
from neurorun.models.fusion import save_json, sha256
from neurorun.models.neurocross_release import verify_release


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, name):
    require(np.allclose(actual, expected, rtol=1e-8, atol=1e-10), f"Metric mismatch: {name}")


def audit_metrics(rows, recorded):
    """Recompute confusion-derived scores and calibration without project metric functions."""
    y = np.asarray([r["true_class"] for r in rows], dtype=int)
    p = np.asarray([r["probabilities"] for r in rows], dtype=np.float64)
    require(p.shape == (len(rows), 4) and len(rows) > 0, "Probability shape")
    require(np.isfinite(p).all() and (p >= 0).all(), "Invalid probabilities")
    require(np.allclose(p.sum(axis=1), 1, atol=1e-5), "Probability sums")
    require(((y >= 0) & (y < 4)).all(), "Invalid labels")
    pred = p.argmax(axis=1)
    require(np.array_equal(pred, [r["predicted_class"] for r in rows]), "Stored argmax labels")
    p = p / p.sum(axis=1, keepdims=True)
    cm = np.zeros((4, 4), dtype=int)
    np.add.at(cm, (y, pred), 1)
    tp, support, predicted = cm.diagonal(), cm.sum(axis=1), cm.sum(axis=0)
    require((support > 0).all(), "Missing class in evaluation")
    fp, fn = predicted - tp, support - tp
    tn = len(y) - tp - fp - fn
    precision = np.divide(tp, predicted, out=np.zeros(4), where=predicted > 0)
    recall = tp / support
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(4), where=(2 * tp + fp + fn) > 0)
    accuracy = float(tp.sum() / len(y))
    expected_agreement = float(np.dot(support, predicted) / len(y) ** 2)
    denominator = np.sqrt(
        (len(y) ** 2 - np.dot(predicted, predicted)) * (len(y) ** 2 - np.dot(support, support))
    )
    truth = np.eye(4)[y]
    confidence = p.max(axis=1)
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = sum(
        float(mask.mean() * abs((pred[mask] == y[mask]).mean() - confidence[mask].mean()))
        for b in range(10)
        if (mask := bins == b).any()
    )
    values = {
        "trials": len(y),
        "accuracy": accuracy,
        "balanced_accuracy": float(recall.mean()),
        "kappa": (accuracy - expected_agreement) / (1 - expected_agreement),
        "mcc": float((tp.sum() * len(y) - np.dot(support, predicted)) / denominator)
        if denominator
        else 0.0,
        "error_rate": 1 - accuracy,
        "log_loss": float(-np.log(np.clip(p[np.arange(len(y)), y], np.finfo(float).eps, 1)).mean()),
        "brier_multiclass_sum": float(np.mean(np.sum((p - truth) ** 2, axis=1))),
        "ece_10_bins": ece,
        "roc_auc_ovr_macro": float(roc_auc_score(truth, p, average="macro")),
        "average_precision_ovr_macro": float(average_precision_score(truth, p, average="macro")),
    }
    for name, value in {"precision": precision, "recall": recall, "f1": f1}.items():
        values[f"{name}_macro"] = float(value.mean())
        values[f"{name}_weighted"] = float(np.average(value, weights=support))
        values[f"{name}_micro"] = accuracy
    extra = {
        "specificity": tn / (tn + fp),
        "npv": np.divide(tn, tn + fn, out=np.zeros(4), where=(tn + fn) > 0),
        "false_positive_rate": fp / (fp + tn),
        "false_negative_rate": fn / (fn + tp),
    }
    for name, value in extra.items():
        values[f"{name}_macro"] = float(value.mean())
    for name, value in values.items():
        close(recorded[name], value, name)
    require(np.array_equal(recorded["confusion_matrix"], cm), "Confusion matrix mismatch")
    require(len(recorded["per_class"]) == 4, "Missing per-class metrics")
    for c, row in enumerate(recorded["per_class"]):
        expected = {
            "class": c,
            "support": support[c],
            "tp": tp[c],
            "fp": fp[c],
            "fn": fn[c],
            "tn": tn[c],
            "precision": precision[c],
            "recall": recall[c],
            "f1": f1[c],
            **{name: value[c] for name, value in extra.items()},
        }
        for name, value in expected.items():
            close(row[name], value, f"class{c}/{name}")
    return values


def verify_trial_table(rows, source):
    ids = [r["trial_id"] for r in rows]
    require(len(ids) == len(source) and len(set(ids)) == len(ids), "Missing or duplicate E trials")
    require(set(ids) == set(source), "E trial coverage differs from source")
    for row in rows:
        original = source[row["trial_id"]]
        require(row["true_class"] == original["label"], "Label differs from original E source")
        require(row["expert_artifact"] == original["artifact"], "Artifact flag changed")


def original_records(path, subject):
    blocks = [b for b in loadmat(path, simplify_cells=True)["data"] if np.asarray(b["trial"]).size]
    require(len(blocks) == 6, "Original E run count")
    rows = {}
    for run, block in enumerate(blocks, 1):
        labels = np.asarray(block["y"]).ravel().astype(int) - 1
        flags = np.asarray(block.get("artifacts", np.zeros(len(labels)))).ravel()
        require(len(labels) == len(flags) == 48, "Original E trial count")
        require(np.array_equal(np.bincount(labels, minlength=4), [12] * 4), "Class support")
        rows.update(
            {
                f"A{subject:02d}ER{run}T{trial:02d}": {"label": int(label), "artifact": int(flag)}
                for trial, (label, flag) in enumerate(zip(labels, flags, strict=True))
            }
        )
    return rows


def audit(experiment, data_dir):
    experiment = experiment.resolve()
    release = experiment / "release"
    freeze, selection = verify_release(release)  # All artifacts verified BEFORE E reads.
    provenance = json.loads((experiment / "provenance.json").read_text())
    require(
        json.loads((ROOT / "configs/neurocross_mi/protocol.json").read_text())
        == provenance["protocol"],
        "Frozen development protocol changed",
    )
    require(
        sha256(ROOT / "scripts/train_neurocross.py") == provenance["code_sha256"]["runner"],
        "Frozen campaign implementation changed",
    )
    for subject in range(1, 10):
        require(
            sha256(data_dir / f"A{subject:02d}T.mat") == provenance["T_sources"][str(subject)],
            "Original T source changed",
        )
    value = json.loads((experiment / "evaluation.json").read_text())
    completion = json.loads((experiment / "completion.json").read_text())
    require(completion["state"] == "evaluated", "Evaluation is incomplete")
    require(
        completion["evaluation_sha256"] == sha256(experiment / "evaluation.json"), "Completion hash"
    )
    require(value["freeze_sha256"] == sha256(release / "freeze.json"), "Evaluation freeze hash")
    require(
        value["evaluation_code_sha256"] == sha256(ROOT / "scripts/evaluate_neurocross.py"),
        "Evaluation implementation differs from recorded code",
    )
    require(value["default_seed"] == selection["default_seed"] == 42, "Deployment seed changed")
    require(
        value["candidate"] == selection["candidate"] and value["recipe"] == selection["recipe"],
        "Evaluation configuration differs from frozen selection",
    )
    require(value["participants"] == 9 and value["trials_per_seed"] == 2592, "Cohort metadata")
    require(len(value["predictions"]) == 7776, "Total prediction count")
    expected = {(s, seed) for s in range(1, 10) for seed in selection["seeds"]}
    summaries = value["per_participant_per_seed"]
    require(
        len(summaries) == 27 and {(r["subject"], r["seed"]) for r in summaries} == expected,
        "Participant/seed summary coverage",
    )
    require(
        len(value["seeds"]) == 3 and {r["seed"] for r in value["seeds"]} == set(selection["seeds"]),
        "Seed summary coverage",
    )
    require(
        {(r["subject"], r["seed"]) for r in value["predictions"]} == expected,
        "Prediction participant/seed coverage",
    )
    if selection["recipe"] == "pooled":
        for seed in selection["seeds"]:
            folder = release / f"seed{seed}/shared"
            shared = json.loads((folder / "bundle.json").read_text())
            progress = json.loads((folder / "progress.json").read_text())
            epochs = selection["shared_epochs"]
            require(
                shared["subject"] == 0
                and shared["seed"] == seed
                and shared["training_completed"]
                and not shared["pretrained_weights"],
                "Shared refit metadata",
            )
            require(
                shared["epochs"] == progress["epoch"] == progress["best_epoch"] == epochs,
                "Shared refit duration differs from T-only selection",
            )
            require(progress["optimizer_iterations"] == epochs * 81, "Shared optimizer count")
            require(
                sha256(folder / shared["weights"]) == shared["weights_sha256"],
                "Shared final weights changed",
            )
            require(
                sha256(folder / "normalization.npz") == shared["normalization_sha256"],
                "Shared final normalization changed",
            )
            require(
                not any("val_" in k for row in progress["history"] for k in row),
                "Shared refit used validation",
            )
            require(
                all(
                    row["normalization_sha256"] == shared["normalization_sha256"]
                    for row in freeze["models"]
                    if row["seed"] == seed
                ),
                "Participant adaptation changed shared normalization",
            )
    for entry in freeze["models"]:
        folder = release / entry["directory"]
        progress = json.loads((folder / "progress.json").read_text())
        epochs = selection["epochs"][str(entry["subject"])]
        require(
            entry["epochs"] == progress["epoch"] == progress["best_epoch"] == epochs,
            "Final adaptation duration differs from T-only selection",
        )
        require(progress["optimizer_iterations"] == epochs * 9, "Adaptation optimizer count")
        require(
            not any("val_" in k for r in progress["history"] for k in r), "Refit used validation"
        )
    per_person = {}
    for subject in range(1, 10):
        path = data_dir / f"A{subject:02d}E.mat"
        source = original_records(path, subject)
        scores = []
        for seed in selection["seeds"]:
            rows = [
                r for r in value["predictions"] if r["subject"] == subject and r["seed"] == seed
            ]
            verify_trial_table(rows, source)
            saved = next(r for r in summaries if r["subject"] == subject and r["seed"] == seed)
            require(saved["source_sha256"] == sha256(path), "Original E source changed")
            scores.append(audit_metrics(rows, saved["metrics"])["balanced_accuracy"])
        per_person[subject] = float(np.mean(scores))
    for seed_summary in value["seeds"]:
        seed = seed_summary["seed"]
        rows = [r for r in value["predictions"] if r["seed"] == seed]
        require(len(rows) == 2592, "Per-seed E trial count")
        audit_metrics(rows, seed_summary["pooled"])
        for key, metric in (
            ("mean_participant_ba", "balanced_accuracy"),
            ("mean_participant_f1", "f1_macro"),
        ):
            close(
                seed_summary[key],
                np.mean([r["metrics"][metric] for r in summaries if r["seed"] == seed]),
                key,
            )
    mean_ba = float(np.mean(list(per_person.values())))
    close(value["mean_participant_ba_across_seeds"], mean_ba, "Primary aggregate")
    person_means = np.asarray(list(per_person.values()))
    boot = (
        np.random.default_rng(42).choice(person_means, size=(10000, 9), replace=True).mean(axis=1)
    )
    close(
        value["participant_bootstrap_95_ci_for_seed_mean"],
        np.quantile(boot, [0.025, 0.975]),
        "Bootstrap CI",
    )
    require(value["primary_target_met"] == (mean_ba >= 0.7), "70% target flag")
    require(value["stretch_target_met"] == (mean_ba >= 0.8), "80% target flag")
    report = {
        "status": "passed",
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "models": 27,
        "predictions": 7776,
        "trials_per_seed": 2592,
        "mean_participant_ba_across_seeds": mean_ba,
        "evaluation_sha256": sha256(experiment / "evaluation.json"),
        "audit_code_sha256": sha256(__file__),
        "checks": [
            "Complete frozen cohort",
            "Unchanged original T sources and frozen campaign code",
            "All shared source refits and inherited normalization",
            "Fixed refit epochs and optimizer steps",
            "Every original E trial, label and artifact flag",
            "Argmax and probabilities",
            "All scalar and per-class metrics",
            "Equal participant and seed weighting",
            "Participant bootstrap interval",
            "Predeclared target flags",
        ],
    }
    save_json(ROOT / "reports/neurocross_mi/evaluation_audit.json", report)
    print(f"Audit passed: 27 frozen models, 2,592 E trials per seed, BA={mean_ba:.2%}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", type=Path, default=ROOT / "artifacts/experiments/neurocross_mi/run_v1"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/bnci2014_001")
    args = parser.parse_args()
    audit(args.experiment, args.data_dir)
