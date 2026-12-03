"""Versioned spatial-model selection and evaluation with frozen session boundaries."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from neurorun.common import ROOT, digest, file_hash, input_contract, write_json
from neurorun.data.multisource import epochs_for_subject, protocol, source_config
from neurorun.models.spatial import SpatialFeatures

REPORTS = ROOT / "reports/v2"
MODELS = ROOT / "artifacts/models/v2"


def model_for(candidate):
    classifier = (
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        if candidate["classifier"] == "lda"
        else LogisticRegression(C=candidate["C"], max_iter=2000, random_state=20261010)
    )
    return make_pipeline(
        SpatialFeatures(candidate["kind"], candidate["components"], candidate["shrinkage"]),
        StandardScaler(),
        classifier,
    )


def scores(y, probability, threshold=0.5, quality=None):
    predicted = probability.argmax(axis=1)
    accepted = probability.max(axis=1) >= threshold
    if quality is not None:
        accepted &= quality
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "accuracy": float(np.mean(y == predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro")),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
        "trials": len(y),
        "coverage": float(accepted.mean()),
        "accepted_accuracy": float(np.mean(y[accepted] == predicted[accepted]))
        if accepted.any()
        else None,
    }


def quality_limit(ptps):
    return float(np.quantile(ptps, 0.995) * 1.5)


def train_subject(source, subject):
    plan = protocol()
    x, y, groups, rows, ptp, std = epochs_for_subject(source, subject, "development")
    evaluations, probabilities = [], []
    for index, candidate in enumerate(plan["model_candidates"]):
        oof = np.empty((len(y), 2))
        fold_rows = []
        for group in np.unique(groups):
            train, valid = groups != group, groups == group
            gate = (ptp <= quality_limit(ptp[train])) & (std >= 1e-12)
            model = model_for(candidate)
            model.fit(x[train & gate], y[train & gate])
            oof[valid] = model.predict_proba(x[valid])
            fold_rows.append(
                {
                    "validation_run": int(group),
                    "train_runs": [int(g) for g in np.unique(groups[train])],
                    "training_trials_after_gate": int((train & gate).sum()),
                    **scores(y[valid], oof[valid]),
                }
            )
        metrics = scores(y, oof)
        evaluations.append(
            {"candidate_index": index, "candidate": candidate, "folds": fold_rows, **metrics}
        )
        probabilities.append(oof)
    selected = max(
        range(len(evaluations)),
        key=lambda i: (evaluations[i]["balanced_accuracy"], evaluations[i]["macro_f1"], -i),
    )
    oof = probabilities[selected]
    curve = [
        {"threshold": float(t), **scores(y, oof, float(t))}
        for t in np.round(np.arange(0.5, 0.901, 0.05), 2)
    ]
    eligible = [r for r in curve if r["coverage"] >= 0.5]
    threshold_row = max(eligible, key=lambda r: (r["accepted_accuracy"], r["coverage"]))
    limit = quality_limit(ptp)
    gate = (ptp <= limit) & (std >= 1e-12)
    model = model_for(plan["model_candidates"][selected])
    model.fit(x[gate], y[gate])
    name = f"{source}_personal_{subject:03d}"
    MODELS.mkdir(parents=True, exist_ok=True)
    path = MODELS / f"{name}.joblib"
    joblib.dump(model, path)
    metadata = {
        "name": name,
        "source": source,
        "subject": subject,
        "model_sha256": file_hash(path),
        "protocol_sha256": file_hash(ROOT / "configs/v2_protocol.json"),
        "contract_hash": digest(input_contract(source_config(source))),
        "candidate": plan["model_candidates"][selected],
        "validation": evaluations[selected],
        "all_candidates": evaluations,
        "decision_threshold": threshold_row["threshold"],
        "threshold_curve": curve,
        "quality_peak_to_peak_limit_volt": limit,
        "training_trials": int(gate.sum()),
        "development_trial_ids": [r["trial_id"] for r in rows],
        "training_sources": sorted({r["source_sha256"] for r in rows}),
        "frozen_before_evaluation": True,
        "fit_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(MODELS / f"{name}.json", metadata)
    return {
        "name": name,
        "source": source,
        "subject": subject,
        "metadata_hash": digest(metadata),
        "model_sha256": metadata["model_sha256"],
        "validation_ba": evaluations[selected]["balanced_accuracy"],
        "candidate": metadata["candidate"],
        "threshold": metadata["decision_threshold"],
    }


def train_source(source):
    path = REPORTS / f"{source}_registry.json"
    if (REPORTS / f"{source}_evaluation.json").exists():
        raise ValueError("Evaluation already opened; create a new version before retraining")
    entries, errors = [], []
    subjects = range(1, 10) if source == "bnci" else range(1, 110)
    with threadpool_limits(limits=1):
        for subject in subjects:
            if source == "physionet" and subject in (88, 92, 100):
                continue
            try:
                entry = train_subject(source, subject)
                entries.append(entry)
                print(
                    f"{entry['name']}: validation BA {entry['validation_ba']:.3f} "
                    f"{entry['candidate']}",
                    flush=True,
                )
            except (ValueError, FileNotFoundError) as exc:
                errors.append({"subject": subject, "error": str(exc)})
                print(f"{subject}: FAILED {exc}", flush=True)
            write_json(
                path,
                {
                    "source": source,
                    "bundles": entries,
                    "errors": errors,
                    "protocol_sha256": file_hash(ROOT / "configs/v2_protocol.json"),
                },
            )
    if source == "bnci" and len(entries) != 9:
        raise ValueError("All nine BNCI models must be frozen before E evaluation")
    return entries


class SpatialBundle:
    def __init__(self, source, subject):
        registry = json.loads((REPORTS / f"{source}_registry.json").read_text())
        self.name = f"{source}_personal_{subject:03d}"
        entry = next(e for e in registry["bundles"] if e["name"] == self.name)
        self.metadata = json.loads((MODELS / f"{self.name}.json").read_text())
        self.cfg = source_config(source)
        path = MODELS / f"{self.name}.joblib"
        if (
            digest(self.metadata) != entry["metadata_hash"]
            or file_hash(path) != entry["model_sha256"]
            or self.metadata["contract_hash"] != digest(input_contract(self.cfg))
            or self.metadata["protocol_sha256"] != file_hash(ROOT / "configs/v2_protocol.json")
        ):
            raise ValueError("Spatial bundle provenance/contract mismatch")
        self.model = joblib.load(path)
        self.threshold = self.metadata["decision_threshold"]
        self.hash = entry["model_sha256"]
        self.subject = subject
        self.source = source

    def predict(self, epoch, bank, raw_ptp, raw_std):
        expected = (
            len(self.cfg["data"]["channels"]),
            self.cfg["signal"]["epoch"]["expected_samples"],
        )
        if epoch.shape != expected or bank.shape != (
            len(self.cfg["signal"]["filter_bank_hz"]),
            *expected,
        ):
            raise ValueError("Spatial model input shape mismatch")
        if (
            not np.isfinite(epoch).all()
            or not np.isfinite(bank).all()
            or not np.isfinite([raw_ptp, raw_std]).all()
            or raw_std < 1e-12
            or raw_ptp > self.metadata["quality_peak_to_peak_limit_volt"]
        ):
            return {"quality": "invalid", "reason": "signal_quality_gate", "probabilities": None}
        x = np.concatenate((epoch[None], bank), axis=0)[None]
        probability = self.model.predict_proba(x)[0]
        return {
            "quality": "valid",
            "reason": None,
            "probabilities": probability.tolist(),
            "predicted_class": int(probability.argmax()),
        }


def evaluate_source(source):
    report_path = REPORTS / f"{source}_evaluation.json"
    if report_path.exists():
        return json.loads(report_path.read_text())
    registry_path = REPORTS / f"{source}_registry.json"
    registry = json.loads(registry_path.read_text())
    if source == "bnci" and len(registry["bundles"]) != 9:
        raise ValueError("Nine frozen models required")
    freeze_path = REPORTS / f"{source}_freeze.json"
    code_paths = [
        "src/neurorun/models/spatial.py",
        "src/neurorun/models/v2.py",
        "src/neurorun/data/multisource.py",
        "src/neurorun/signal/processing.py",
    ]
    freeze = {
        "registry_sha256": file_hash(registry_path),
        "protocol_sha256": file_hash(ROOT / "configs/v2_protocol.json"),
        "code_sha256": {p: file_hash(ROOT / p) for p in code_paths},
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "bundles": registry["bundles"],
    }
    if freeze_path.exists():
        previous = json.loads(freeze_path.read_text())
        for field in ("registry_sha256", "protocol_sha256", "code_sha256"):
            if previous[field] != freeze[field]:
                raise ValueError("Frozen evaluation inputs changed")
    else:
        write_json(freeze_path, freeze)
    people, prediction_rows = [], []
    with threadpool_limits(limits=1):
        for entry in registry["bundles"]:
            subject = entry["subject"]
            x, y, groups, rows, ptp, std = epochs_for_subject(source, subject, "evaluation")
            bundle = SpatialBundle(source, subject)
            probabilities = bundle.model.predict_proba(x)
            quality = (ptp <= bundle.metadata["quality_peak_to_peak_limit_volt"]) & (std >= 1e-12)
            metrics = scores(y, probabilities, bundle.threshold, quality)
            people.append(
                {
                    "subject": subject,
                    "name": bundle.name,
                    "candidate": entry["candidate"],
                    "threshold": bundle.threshold,
                    "validation_ba": entry["validation_ba"],
                    "quality_coverage": float(quality.mean()),
                    **metrics,
                }
            )
            for row, prob, valid in zip(rows, probabilities, quality, strict=True):
                prediction_rows.append(
                    {
                        **row,
                        "bundle": bundle.name,
                        "probabilities": prob.tolist(),
                        "predicted_class": int(prob.argmax()),
                        "quality_valid": bool(valid),
                        "accepted": bool(valid and prob.max() >= bundle.threshold),
                    }
                )
            print(f"{bundle.name}: evaluation BA {metrics['balanced_accuracy']:.3f}", flush=True)
    values = np.asarray([p["balanced_accuracy"] for p in people])
    boot = (
        np.random.default_rng(20261010).choice(values, (10000, len(values)), replace=True).mean(1)
    )
    result = {
        "source": source,
        "evaluation_status": "independent held-out E sessions"
        if source == "bnci"
        else "retrospective run-12 follow-up after v1 test was opened",
        "primary_metric": "mean participant balanced accuracy on ALL eligible trials",
        "mean_balanced_accuracy": float(values.mean()),
        "median_balanced_accuracy": float(np.median(values)),
        "subject_bootstrap_95_ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        "participants": len(people),
        "trials": sum(p["trials"] for p in people),
        "per_subject": people,
        "predictions": prediction_rows,
        "freeze_sha256": file_hash(freeze_path),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(report_path, result)
    print(f"{source}: mean participant BA {values.mean():.4f}", flush=True)
    return result
