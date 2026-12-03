"""Audit frozen results and compare Linux GPU predictions with Windows inference."""

import json
import platform
from collections import Counter

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from neurorun.common import ROOT
from neurorun.models.fusion import read_epochs, save_json, sha256
from neurorun.models.fusion_bundle import MODELS, FusionBundle, load_fusion

report = json.loads((MODELS / "bnci_fusion_evaluation.json").read_text())
registry = json.loads((MODELS / "bnci_fusion_registry.json").read_text())
assert sha256(MODELS / "bnci_fusion_registry.json") == report["registry_sha256"]
assert set(registry["subjects"]) == set(range(1, 10))
assert set(registry["variants"]) == {"fusion", "temporal", "wavelet"}
assert report["participants"] == 9 and report["trials"] == 2592
assert len(registry["bundles"]) == 27 and len(report["predictions"]) == 7776
source_digest = sha256(ROOT / "src/neurorun/models/fusion.py")
checks, gpu_models, cpu_models = [], 0, 0
for subject in sorted(registry["subjects"]):
    x, y, _, ids, input_digest = read_epochs(ROOT / "data/raw/bnci2014_001", subject, "E")
    assert Counter(y) == Counter({0: 72, 1: 72, 2: 72, 3: 72})
    for variant in registry["variants"]:
        bundle = FusionBundle(subject, variant)
        metadata = bundle.metadata
        assert metadata["code_sha256"] == source_digest
        assert metadata["initial_weights_sha256"] != metadata["final_parameter_sha256"]
        assert metadata["pretrained_weights"] is False and metadata["training_completed"]
        assert metadata["normalization_session"] == "T" and metadata["refit_trials"] == 288
        assert metadata["train_runs"] == [1, 2, 3, 4, 5]
        assert metadata["validation_runs"] == [6]
        rows = [
            r for r in report["predictions"]
            if r["subject"] == subject and r["variant"] == variant
        ]
        assert [r["trial_id"] for r in rows] == ids
        np.testing.assert_array_equal(y, [r["true_class"] for r in rows])
        expected = np.array([r["probabilities"] for r in rows])
        actual = bundle.predict_batch(x)
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-3)
        np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))
        result = next(
            r for r in report["by_variant"][variant]["per_subject"] if r["subject"] == subject
        )
        assert result["source_sha256"] == input_digest
        assert result["weights_sha256"] == bundle.hash
        measured_ba = balanced_accuracy_score(y, actual.argmax(axis=1))
        assert abs(measured_ba - result["balanced_accuracy"]) < 1e-9
        np.testing.assert_array_equal(
            confusion_matrix(y, actual.argmax(axis=1), labels=range(4)), result["confusion_matrix"]
        )
        trained_gpu = any("GPU" in device for device in metadata["device"])
        gpu_models += int(trained_gpu)
        cpu_models += int(not trained_gpu)
        checks.append({
            "subject": subject,
            "variant": variant,
            "windows": len(y),
            "maximum_probability_difference": float(np.abs(actual - expected).max()),
            "class_predictions_identical": True,
            "from_scratch_verified": True,
            "training_device": metadata["device"],
        })
        print(f"A{subject:02d} {variant}: all 288 E probabilities and metrics verified", flush=True)
        load_fusion.cache_clear()
for variant, result in report["by_variant"].items():
    assert result["participants"] == 9 and result["trials"] == 2592
    measured_mean = np.mean([r["balanced_accuracy"] for r in result["per_subject"]])
    assert abs(measured_mean - result["mean_balanced_accuracy"]) < 1e-9
save_json(ROOT / "reports/fusion/release_verification.json", {
    "platform": platform.platform(),
    "frozen_registry_sha256": report["registry_sha256"],
    "models": checks,
    "gpu_trained_models": gpu_models,
    "cpu_trained_models": cpu_models,
    "participants": 9,
    "e_trials_per_variant": 2592,
    "verified_predictions_across_variants": 7776,
    "from_scratch_and_T_only_provenance_verified": True,
    "frozen_evaluation_and_app_predictions_match": True,
})
print(f"Release verified: {gpu_models} GPU / {cpu_models} CPU trained models")
