"""Evaluate all frozen NeuroRun-MI seeds on all 2,592 E trials; never trains."""

import argparse
import shutil
import time
from pathlib import Path

import numpy as np

from neurorun.common import ROOT
from neurorun.models import neurocross as nc
from neurorun.models import neurocross_training as training
from neurorun.models.fusion import save_json, sha256, tensorflow_runtime
from neurorun.models.neurocross_metrics import complete_metrics
from neurorun.models.neurocross_release import verify_release


def evaluate(release, data_dir, publish=False):
    release = release.resolve()
    freeze, selection = verify_release(release)  # Validate every model BEFORE the first E read.
    frozen_hash = sha256(release / "freeze.json")
    rows, predictions = [], []
    tf = tensorflow_runtime()
    for seed in selection["seeds"]:
        for subject in range(1, 10):
            entry = next(
                r for r in freeze["models"] if r["seed"] == seed and r["subject"] == subject
            )
            folder = release / entry["directory"]
            data = nc.read_epochs(data_dir, subject, "E")
            tf.keras.backend.clear_session()
            model = nc.build_model(**entry["model_config"])
            model.load_weights(folder / entry["weights"])
            norm = nc.Normalizer.load(folder / "normalization.npz")
            x, y, ids, _ = training.expanded_views(
                data["x"],
                data["y"],
                data["ids"],
                data["subjects"],
                entry["model_config"]["samples"],
            )
            features = norm.transform(x)
            ys, p, original_ids = training.trial_probabilities(model, features, y, ids)
            assert len(original_ids) == 288 and len(set(original_ids)) == 288
            score = complete_metrics(ys, p)
            rows.append(
                {
                    "subject": subject,
                    "seed": seed,
                    "metrics": score,
                    "source_sha256": data["source_sha256"],
                }
            )
            predictions.extend(
                {
                    "subject": subject,
                    "seed": seed,
                    "trial_id": key,
                    "true_class": int(label),
                    "predicted_class": int(prob.argmax()),
                    "probabilities": prob.tolist(),
                    "expert_artifact": int(flag),
                }
                for key, label, prob, flag in zip(
                    original_ids, ys, p, data["artifact_flags"], strict=True
                )
            )
            print(f"E seed={seed} A{subject:02d}: BA={score['balanced_accuracy']:.2%}", flush=True)
    seed_metrics = []
    for seed in selection["seeds"]:
        pred = [r for r in predictions if r["seed"] == seed]
        part = [r for r in rows if r["seed"] == seed]
        assert len(pred) == 2592
        pooled = complete_metrics(
            [r["true_class"] for r in pred], [r["probabilities"] for r in pred]
        )
        seed_metrics.append(
            {
                "seed": seed,
                "pooled": pooled,
                "mean_participant_ba": float(
                    np.mean([r["metrics"]["balanced_accuracy"] for r in part])
                ),
                "mean_participant_f1": float(np.mean([r["metrics"]["f1_macro"] for r in part])),
            }
        )
    person_means = np.asarray(
        [
            np.mean([r["metrics"]["balanced_accuracy"] for r in rows if r["subject"] == s])
            for s in range(1, 10)
        ]
    )
    boot = (
        np.random.default_rng(42).choice(person_means, size=(10000, 9), replace=True).mean(axis=1)
    )
    mean_ba = float(person_means.mean())
    result = {
        "architecture": nc.ARCHITECTURE,
        "candidate": selection["candidate"],
        "recipe": selection["recipe"],
        "evaluation_status": "Retrospective E benchmark; T-only selection; all trials retained",
        "freeze_sha256": frozen_hash,
        "evaluation_code_sha256": sha256(__file__),
        "trials_per_seed": 2592,
        "participants": 9,
        "seeds": seed_metrics,
        "per_participant_per_seed": rows,
        "mean_participant_ba_across_seeds": mean_ba,
        "participant_bootstrap_95_ci_for_seed_mean": np.quantile(boot, [0.025, 0.975]).tolist(),
        "primary_target_met": mean_ba >= 0.70,
        "stretch_target_met": mean_ba >= 0.80,
        "predictions": predictions,
        "default_seed": selection["default_seed"],
    }
    save_json(release.parent / "evaluation.json", result)
    if publish:
        publish_default(release, freeze, selection, result)
    save_json(
        release.parent / "completion.json",
        {
            "state": "evaluated",
            "evaluation_sha256": sha256(release.parent / "evaluation.json"),
            "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "primary_target_met": result["primary_target_met"],
        },
    )
    return result


def publish_default(release, freeze, selection, result):
    """Expose the predefined default seed as an additional selectable model."""
    target = ROOT / "artifacts/models/neurocross_mi" / release.parent.name
    target.mkdir(parents=True, exist_ok=True)
    entries = []
    for original in freeze["models"]:
        if original["seed"] != selection["default_seed"]:
            continue
        row = dict(original)
        source = release / row["directory"]
        dest = target / f"A{row['subject']:02d}"
        dest.mkdir(exist_ok=True)
        shutil.copy2(source / row["weights"], dest / "model.weights.h5")
        shutil.copy2(source / "normalization.npz", dest / "normalization.npz")
        row.update(
            weights="model.weights.h5",
            directory=str(dest.relative_to(ROOT)).replace("\\", "/"),
            name=f"NeuroRun-MI A{row['subject']:02d}",
            threshold=0.25,
            candidate={"kind": f"neurorun_mi_{selection['candidate']}", "classifier": "softmax"},
            evaluation_status=result["evaluation_status"],
            validation={
                "balanced_accuracy": selection["T_confirmation"]["per_participant_ba"][
                    str(row["subject"])
                ]
            },
        )
        save_json(dest / "bundle.json", row)
        entries.append(row)
    default_rows = [
        r for r in result["per_participant_per_seed"] if r["seed"] == selection["default_seed"]
    ]
    default_ba = [r["metrics"]["balanced_accuracy"] for r in default_rows]
    save_json(
        ROOT / "reports/neurocross_mi/app_evaluation.json",
        {
            "source": "bnci_neurocross",
            "n_classes": 4,
            "classes": nc.CLASSES,
            "evaluation_status": result["evaluation_status"],
            "evaluation_note": "Default seed 42; retrospective session E; all 2,592 trials. "
            "Three-seed results are reported separately in the research report.",
            "participants": 9,
            "trials": 2592,
            "default_seed": selection["default_seed"],
            "mean_balanced_accuracy": float(np.mean(default_ba)),
            "median_balanced_accuracy": float(np.median(default_ba)),
            "per_subject": [
                {
                    "subject": r["subject"],
                    **r["metrics"],
                    "macro_f1": r["metrics"]["f1_macro"],
                    "coverage": 1.0,
                    "accepted_accuracy": r["metrics"]["accuracy"],
                }
                for r in default_rows
            ],
        },
    )
    save_json(
        ROOT / "reports/neurocross_mi/registry.json",
        {
            "source": "bnci_neurocross",
            "bundles": entries,
            "release": str(target.relative_to(ROOT)).replace("\\", "/"),
            "evaluation_sha256": sha256(release.parent / "evaluation.json"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release", type=Path, default=ROOT / "artifacts/experiments/neurocross_mi/run_v1/release"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/bnci2014_001")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    evaluate(args.release, args.data_dir, args.publish)
