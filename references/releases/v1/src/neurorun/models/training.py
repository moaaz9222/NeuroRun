"""Run-separated personal and subject-separated population experiments."""

from __future__ import annotations

import importlib.metadata
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from neurorun.common import ROOT, digest, file_hash, input_contract, write_json
from neurorun.data.dataset import load_dataset
from neurorun.features.extract import feature_names

EXPERIMENTS = {
    "E0": ("bandpower", "dummy"),
    "E1": ("bandpower", "logreg"),
    "E2": ("dwt", "logreg"),
    "E3": ("filterbank", "logreg"),
    "E4": ("dwt", "svm"),
}


def metrics(y: np.ndarray, predicted: np.ndarray, probability=None, threshold=0.7) -> dict:
    if not len(y):
        return {
            "n_trials": 0,
            "balanced_accuracy": None,
            "macro_f1": None,
            "coverage": 0.0,
            "accepted_accuracy": None,
            "wrong_commands": 0,
            "confusion_matrix": [[0, 0], [0, 0]],
        }
    precision, recall, _, support = precision_recall_fscore_support(
        y, predicted, labels=[0, 1], zero_division=0
    )
    accepted = (
        np.ones(len(y), dtype=bool)
        if probability is None
        else (np.max(probability, axis=1) >= threshold)
    )
    return {
        "n_trials": len(y),
        "balanced_accuracy": float(np.mean(recall)),
        "macro_f1": float(f1_score(y, predicted, labels=[0, 1], average="macro")),
        "accuracy": float(np.mean(y == predicted)),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "support": support.tolist(),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
        "coverage": float(accepted.mean()),
        "accepted_accuracy": float(np.mean(y[accepted] == predicted[accepted]))
        if accepted.any()
        else None,
        "wrong_commands": int(np.sum(predicted[accepted] != y[accepted])),
    }


def make_model(classifier: str, c: float, seed: int):
    if classifier == "dummy":
        return DummyClassifier(strategy="prior", random_state=seed)
    if classifier == "logreg":
        estimator = LogisticRegression(C=c, class_weight="balanced", max_iter=1500)
    else:
        # LibSVM probability calibration uses only the training partition.
        estimator = SVC(
            C=c,
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=seed,
            cache_size=256,
        )
    return make_pipeline(StandardScaler(), estimator)


def quality_limit(dataset: dict, indices: np.ndarray) -> float:
    return float(np.quantile(dataset["ptp"][indices], 0.995) * 1.5)


def quality_indices(dataset: dict, indices: np.ndarray, limit: float) -> np.ndarray:
    return indices[dataset["ptp"][indices] <= limit]


def ordered_probability(model, features: np.ndarray) -> np.ndarray:
    p = model.predict_proba(features)
    ordered = np.zeros((len(features), 2))
    ordered[:, model.classes_.astype(int)] = p
    return ordered


def tune(dataset: dict, folds: list, seed: int) -> tuple[list[dict], dict]:
    results = []
    for experiment, (kind, classifier) in EXPERIMENTS.items():
        matrix = dataset[f"F_{kind}"]
        for c in [1.0] if classifier == "dummy" else [0.1, 1.0, 10.0]:
            ys, probabilities, valid_ids = [], [], []
            excluded = 0
            for train_idx, validation_idx in folds:
                if not len(train_idx) or not len(validation_idx):
                    raise ValueError("Empty training or validation fold")
                if set(train_idx) & set(validation_idx):
                    raise ValueError("Training and validation overlap")
                limit = quality_limit(dataset, train_idx)
                train = quality_indices(dataset, train_idx, limit)
                validation = quality_indices(dataset, validation_idx, limit)
                excluded += len(validation_idx) - len(validation)
                if len(np.unique(dataset["y"][train])) != 2 or not len(validation):
                    raise ValueError("A fold has insufficient two-class training/validation data")
                model = make_model(classifier, c, seed)
                model.fit(matrix[train], dataset["y"][train])
                ys.append(dataset["y"][validation])
                probabilities.append(ordered_probability(model, matrix[validation]))
                valid_ids.extend(validation.tolist())
            y, p = np.concatenate(ys), np.concatenate(probabilities)
            row = {
                "experiment": experiment,
                "feature_kind": kind,
                "classifier": classifier,
                "C": c,
                "validation": metrics(y, p.argmax(axis=1), p),
                "validation_quality_rejected": excluded,
                "validation_indices": valid_ids,
                "validation_y": y,
                "validation_probability": p,
            }
            results.append(row)
    non_dummy = [row for row in results if row["experiment"] != "E0"]
    winner = max(
        non_dummy,
        key=lambda row: (
            row["validation"]["balanced_accuracy"],
            row["validation"]["macro_f1"],
            -int(row["experiment"][1]),
            -row["C"],
        ),
    )
    return results, winner


def choose_threshold(y, p) -> tuple[float, list]:
    curve = []
    for threshold in (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9):
        score = metrics(y, p.argmax(axis=1), p, threshold)
        curve.append({"threshold": threshold, **score})
    # Freeze the best accepted validation accuracy with at least 50% coverage.
    eligible = [row for row in curve if row["coverage"] >= 0.5]
    chosen = max(
        eligible, key=lambda row: (row["accepted_accuracy"], row["coverage"], -row["threshold"])
    )
    return chosen["threshold"], curve


def save_fitted_bundle(name, dataset, train_indices, winner, cfg, manifest, folds):
    kind = winner["feature_kind"]
    limit = quality_limit(dataset, train_indices)
    train = quality_indices(dataset, train_indices, limit)
    model = make_model(winner["classifier"], winner["C"], cfg["project"]["seed"])
    model.fit(dataset[f"F_{kind}"][train], dataset["y"][train])
    threshold, curve = choose_threshold(winner["validation_y"], winner["validation_probability"])
    folder = ROOT / "artifacts/models"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.joblib"
    joblib.dump(model, path, compress=3)
    code_files = list((ROOT / "src/neurorun").rglob("*.py"))
    metadata = {
        "name": name,
        "experiment": winner["experiment"],
        "feature_kind": kind,
        "classifier": winner["classifier"],
        "C": winner["C"],
        "feature_names": feature_names(kind, cfg),
        "input_contract": input_contract(cfg),
        "contract_hash": digest(input_contract(cfg)),
        "config_hash": digest(cfg),
        "manifest_hash": manifest["manifest_hash"],
        "decision_threshold": threshold,
        "threshold_selection": "validation_only",
        "quality_peak_to_peak_limit_volt": limit,
        "quality_fit": "training_only",
        "train_trial_ids": dataset["trial"][train].tolist(),
        "train_subjects": np.unique(dataset["subject"][train]).tolist(),
        "training_quality_rejected": len(train_indices) - len(train),
        "validation_metrics": winner["validation"],
        "coverage_curve": curve,
        "folds": [
            {
                "train_ids": dataset["trial"][a].tolist(),
                "validation_ids": dataset["trial"][b].tolist(),
            }
            for a, b in folds
        ],
        "code_hash": digest({str(p.relative_to(ROOT)): file_hash(p) for p in code_files}),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "mne", "scikit-learn", "PyWavelets")
        },
        "model_sha256": file_hash(path),
        "frozen_before_test": True,
    }
    write_json(folder / f"{name}.json", metadata)
    return {
        "name": name,
        "model_sha256": file_hash(path),
        "metadata_hash": digest(metadata),
        "experiment": winner["experiment"],
        "threshold": threshold,
        "validation_balanced_accuracy": winner["validation"]["balanced_accuracy"],
    }


def train_all(cfg: dict):
    if (ROOT / "reports/final_evaluation.json").exists():
        raise ValueError(
            "Final test was already opened. Create a new release/test protocol to retrain."
        )
    dataset, manifest = load_dataset(cfg)
    bundles, experiments, skipped = [], [], []
    seed = cfg["project"]["seed"]
    for subject in cfg["data"]["personal_subjects"]:
        indices = np.flatnonzero(dataset["subject"] == subject)
        development = indices[np.isin(dataset["run"][indices], [4, 8])]
        folds = [
            (
                development[dataset["run"][development] != run],
                development[dataset["run"][development] == run],
            )
            for run in (4, 8)
        ]
        try:
            results, winner = tune(dataset, folds, seed)
            bundles.append(
                save_fitted_bundle(
                    f"personal_{subject:03d}", dataset, development, winner, cfg, manifest, folds
                )
            )
            for row in results:
                experiments.append(
                    {
                        "protocol": "personal",
                        "subject_id": subject,
                        **{k: v for k, v in row.items() if not k.startswith("validation_")},
                        "validation_quality_rejected": row["validation_quality_rejected"],
                    }
                )
            print(
                f"Personal {subject}: {winner['experiment']} validation BA="
                f"{winner['validation']['balanced_accuracy']:.3f}",
                flush=True,
            )
        except ValueError as exc:
            skipped.append({"subject_id": subject, "reason": str(exc)})
    cross = cfg["split"]["cross_subject_extension"]
    if cross["enabled"]:
        train = np.flatnonzero(np.isin(dataset["subject"], cross["train_subjects"]))
        validation = np.flatnonzero(np.isin(dataset["subject"], cross["validation_subjects"]))
        print(
            f"Population tuning: {len(train)} training, {len(validation)} validation trials",
            flush=True,
        )
        results, winner = tune(dataset, [(train, validation)], seed)
        bundles.append(
            save_fitted_bundle(
                "population", dataset, train, winner, cfg, manifest, [(train, validation)]
            )
        )
        for row in results:
            experiments.append(
                {
                    "protocol": "cross_subject",
                    "subject_id": None,
                    **{k: v for k, v in row.items() if not k.startswith("validation_")},
                    "validation_quality_rejected": row["validation_quality_rejected"],
                }
            )
        print(
            f"Population: {winner['experiment']} validation BA="
            f"{winner['validation']['balanced_accuracy']:.3f}",
            flush=True,
        )
    if not bundles:
        raise ValueError("No models could be trained")
    summary = {
        "config_hash": digest(cfg),
        "manifest_hash": manifest["manifest_hash"],
        "bundles": bundles,
        "experiments": experiments,
        "skipped_subjects": skipped,
        "test_opened": False,
        "selection": "validation BA, macro F1, simpler model",
    }
    write_json(ROOT / "reports/training_summary.json", summary)
    flat = [
        {
            "protocol": r["protocol"],
            "subject_id": r["subject_id"],
            "experiment": r["experiment"],
            "C": r["C"],
            **r["validation"],
        }
        for r in experiments
    ]
    pd.DataFrame(flat).to_csv(ROOT / "reports/validation_experiments.csv", index=False)


def evaluate_final(cfg: dict):
    """Score frozen bundles and E0–E4 ablations without changing any selection."""
    target = ROOT / "reports/final_evaluation.json"
    if target.exists():
        stored = json.loads(target.read_text())
        if stored["config_hash"] != digest(cfg):
            raise ValueError("Existing final evaluation has a different configuration")
        print("Final evaluation already exists; reusing frozen results.")
        return stored
    dataset, manifest = load_dataset(cfg)
    summary = json.loads((ROOT / "reports/training_summary.json").read_text())
    freeze_path = ROOT / "reports/frozen_release.json"
    if not freeze_path.exists():
        raise ValueError("Run scripts/freeze_release.py before opening the final test")
    frozen = json.loads(freeze_path.read_text())
    if (
        frozen["registry_hash"] != digest(summary)
        or frozen["manifest_hash"] != manifest["manifest_hash"]
    ):
        raise ValueError("Models or dataset changed after release freeze")
    for relative, expected in frozen["code_files"].items():
        if file_hash(ROOT / relative) != expected:
            raise ValueError(f"Source changed after release freeze: {relative}")
    if summary["config_hash"] != digest(cfg):
        raise ValueError("Training config differs from evaluation")
    output, prediction_rows, ablations = [], [], []
    for entry in summary["bundles"]:
        name = entry["name"]
        metadata = json.loads((ROOT / f"artifacts/models/{name}.json").read_text())
        if digest(metadata) != entry["metadata_hash"]:
            raise ValueError("Metadata changed after freezing")
        model_path = ROOT / f"artifacts/models/{name}.joblib"
        if file_hash(model_path) != entry["model_sha256"]:
            raise ValueError("Model changed after freezing")
        if name == "population":
            test = np.flatnonzero(
                np.isin(
                    dataset["subject"], cfg["split"]["cross_subject_extension"]["test_subjects"]
                )
            )
            train = np.flatnonzero(
                np.isin(
                    dataset["subject"], cfg["split"]["cross_subject_extension"]["train_subjects"]
                )
            )
            protocol, subject = "cross_subject", None
        else:
            subject = int(name.split("_")[1])
            test = np.flatnonzero((dataset["subject"] == subject) & (dataset["run"] == 12))
            train = np.flatnonzero(
                (dataset["subject"] == subject) & np.isin(dataset["run"], [4, 8])
            )
            protocol = "personal"
        if set(dataset["trial"][test]) & set(metadata["train_trial_ids"]):
            raise ValueError("Training/test trial overlap")
        if name == "population" and set(dataset["subject"][test]) & set(metadata["train_subjects"]):
            raise ValueError("Cross-subject leakage")
        eligible = quality_indices(dataset, test, metadata["quality_peak_to_peak_limit_volt"])
        model = joblib.load(model_path)
        matrix = dataset[f"F_{metadata['feature_kind']}"]
        p = ordered_probability(model, matrix[eligible]) if len(eligible) else np.empty((0, 2))
        elapsed = []
        for index in eligible:
            started = time.perf_counter()
            ordered_probability(model, matrix[index : index + 1])
            elapsed.append((time.perf_counter() - started) * 1000)
        score = metrics(dataset["y"][eligible], p.argmax(axis=1), p, metadata["decision_threshold"])
        per_subject = []
        for sid in np.unique(dataset["subject"][eligible]):
            mask = dataset["subject"][eligible] == sid
            per_subject.append(
                {
                    "subject_id": int(sid),
                    **metrics(
                        dataset["y"][eligible][mask],
                        p[mask].argmax(axis=1),
                        p[mask],
                        metadata["decision_threshold"],
                    ),
                }
            )
        result = {
            "bundle": name,
            "protocol": protocol,
            "subject_id": subject,
            "experiment": metadata["experiment"],
            "threshold": metadata["decision_threshold"],
            "eligible_before_quality": len(test),
            "quality_rejected": len(test) - len(eligible),
            "inference_ms_p50": float(np.median(elapsed)) if elapsed else None,
            "inference_ms_p95": float(np.quantile(elapsed, 0.95)) if elapsed else None,
            "per_subject": per_subject,
            "equal_subject_balanced_accuracy": float(
                np.mean([r["balanced_accuracy"] for r in per_subject])
            )
            if per_subject
            else None,
            **score,
        }
        result["coverage_including_quality_rejections"] = (
            (score["coverage"] * len(eligible) / len(test)) if len(test) else 0.0
        )
        output.append(result)
        lookup = {
            int(index): probabilities for index, probabilities in zip(eligible, p, strict=True)
        }
        for index in test:
            probabilities = lookup.get(int(index))
            prediction_rows.append(
                {
                    "bundle": name,
                    "trial_id": dataset["trial"][index],
                    "subject_id": int(dataset["subject"][index]),
                    "run_id": int(dataset["run"][index]),
                    "ground_truth": int(dataset["y"][index]),
                    "p_left": None if probabilities is None else probabilities[0],
                    "p_right": None if probabilities is None else probabilities[1],
                    "predicted": None if probabilities is None else int(probabilities.argmax()),
                    "accepted": bool(
                        probabilities is not None
                        and probabilities.max() >= metadata["decision_threshold"]
                    ),
                    "quality": "invalid" if probabilities is None else "valid",
                }
            )
        # Each ablation's C is selected from validation only, never from test.
        for experiment, (kind, classifier) in EXPERIMENTS.items():
            candidates = [
                row
                for row in summary["experiments"]
                if row["protocol"] == protocol
                and row["subject_id"] == subject
                and row["experiment"] == experiment
            ]
            best = max(
                candidates,
                key=lambda r: (
                    r["validation"]["balanced_accuracy"],
                    r["validation"]["macro_f1"],
                    -r["C"],
                ),
            )
            limit = metadata["quality_peak_to_peak_limit_volt"]
            fitted = make_model(classifier, best["C"], cfg["project"]["seed"])
            fitting = quality_indices(dataset, train, limit)
            fitted.fit(dataset[f"F_{kind}"][fitting], dataset["y"][fitting])
            probabilities = (
                ordered_probability(fitted, dataset[f"F_{kind}"][eligible])
                if len(eligible)
                else np.empty((0, 2))
            )
            ablations.append(
                {
                    "bundle_protocol": name,
                    "experiment": experiment,
                    "C_selected_on_validation": best["C"],
                    **metrics(dataset["y"][eligible], probabilities.argmax(axis=1), probabilities),
                }
            )
        print(
            f"Final {name}: BA={score['balanced_accuracy']}, coverage="
            f"{result['coverage_including_quality_rejections']:.2f}",
            flush=True,
        )
    evaluation = {
        "config_hash": digest(cfg),
        "manifest_hash": manifest["manifest_hash"],
        "frozen_registry_hash": digest(summary),
        "models": output,
        "ablations": ablations,
        "test_used_for_tuning": False,
        "personal_test": "run 12",
        "cross_subject_test": cfg["split"]["cross_subject_extension"]["test_subjects"],
    }
    write_json(target, evaluation)
    pd.DataFrame(prediction_rows).to_csv(
        ROOT / "reports/test_predictions_evaluation_only.csv", index=False
    )
    pd.DataFrame([{k: v for k, v in r.items() if k != "per_subject"} for r in output]).to_csv(
        ROOT / "reports/test_metrics.csv", index=False
    )
    pd.DataFrame(ablations).to_csv(ROOT / "reports/test_ablations.csv", index=False)
    return evaluation
