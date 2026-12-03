"""Recover T-only normalization, freeze checkpoint metadata, reproduce all E trials."""

import argparse
import time

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from neurorun.common import file_hash, write_json
from neurorun.models.pretrained import (
    ACTIONS,
    CLASSES,
    MODELS,
    REPORTS,
    UPSTREAM_COMMIT,
    PretrainedBundle,
    official_epochs,
)


def main(prepare_only=False):
    MODELS.mkdir(parents=True, exist_ok=True)
    registry = []
    # Session E is never opened to recover normalization or choose the threshold.
    for subject in range(1, 10):
        x, _, _, checksum = official_epochs(subject, "T")
        scalers = [StandardScaler().fit(x[:, channel]) for channel in range(22)]
        mean = np.stack([scaler.mean_ for scaler in scalers])
        scale = np.stack([scaler.scale_ for scaler in scalers])
        path = MODELS / f"atcnet_A{subject:02d}_normalization.npz"
        np.savez_compressed(path, mean=mean, scale=scale)
        metadata = {
            "subject": subject,
            "source": "bnci4",
            "n_classes": 4,
            "candidate": {"kind": "ATCNet", "classifier": "pretrained"},
            "classes": CLASSES,
            "actions": ACTIONS,
            "threshold": 0.4,
            "threshold_origin": "fixed demo operating point; not confidence calibration",
            "weights_sha256": file_hash(MODELS / f"atcnet_A{subject:02d}.h5"),
            "normalization_sha256": file_hash(path),
            "normalization_session": "T",
            "normalization_input_sha256": checksum,
            "normalization_trials": len(x),
            "upstream_commit": UPSTREAM_COMMIT,
            "upstream": "https://github.com/Altaheri/EEG-ATCNet",
            "input": "Raw 22-channel microvolts; 1125 samples; per-channel/per-time T-only scaling",
            "evaluation_status": "Published checkpoint reproduction; not a new independent test",
        }
        write_json(MODELS / f"atcnet_A{subject:02d}.json", metadata)
        registry.append(metadata)
    write_json(REPORTS / "bnci4_registry.json", {"bundles": registry})
    if prepare_only:
        print("Nine checkpoints and T-only normalization prepared", flush=True)
        return
    results, predictions = [], []
    for subject in range(1, 10):
        started = time.perf_counter()
        bundle = PretrainedBundle(subject)
        x, y, ids, checksum = official_epochs(subject, "E")
        probabilities = bundle.predict_batch(x)
        labels = probabilities.argmax(axis=1)
        accepted = probabilities.max(axis=1) >= bundle.threshold
        row = {
            "subject": subject,
            "trials": len(y),
            "candidate": bundle.metadata["candidate"],
            "accuracy": accuracy_score(y, labels),
            "balanced_accuracy": balanced_accuracy_score(y, labels),
            "macro_f1": f1_score(y, labels, average="macro"),
            "confusion_matrix": confusion_matrix(y, labels, labels=range(4)),
            "coverage": accepted.mean(),
            "accepted_accuracy": accuracy_score(y[accepted], labels[accepted])
            if accepted.any()
            else None,
            "weights_sha256": bundle.hash,
            "source_sha256": checksum,
            "seconds": time.perf_counter() - started,
        }
        results.append(row)
        predictions.extend(
            {
                "subject": subject,
                "trial_id": trial,
                "true_class": int(label),
                "predicted_class": int(predicted),
                "probabilities": p,
                "accepted": bool(ok),
            }
            for trial, label, predicted, p, ok in zip(
                ids, y, labels, probabilities, accepted, strict=True
            )
        )
        print(
            f"A{subject:02d}: {row['accuracy']:.2%}; {len(y)} trials; {row['seconds']:.1f}s",
            flush=True,
        )
    report = {
        "source": "bnci4",
        "n_classes": 4,
        "classes": CLASSES,
        "actions": ACTIONS,
        "evaluation_status": "PRETRAINED CHECKPOINT REPRODUCTION",
        "evaluation_note": (
            "Official upstream weights and input convention. We did not train or retune "
            "these weights. This is not a new blind test or a guarantee for a new person."
        ),
        "mean_balanced_accuracy": float(np.mean([r["balanced_accuracy"] for r in results])),
        "mean_accuracy": float(np.mean([r["accuracy"] for r in results])),
        "median_balanced_accuracy": float(np.median([r["balanced_accuracy"] for r in results])),
        "participants": len(results),
        "trials": len(predictions),
        "per_subject": results,
        "predictions": predictions,
    }
    write_json(REPORTS / "bnci4_evaluation.json", report)
    print(f"Mean four-class accuracy: {report['mean_accuracy']:.2%}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    main(parser.parse_args().prepare_only)
