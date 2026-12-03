from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from neurorun.common import ROOT, digest, load_config
from neurorun.data.dataset import load_dataset
from neurorun.models.bundle import ModelBundle
from neurorun.models.training import choose_threshold, make_model, tune


def test_scaler_fits_training_only():
    x = np.array([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=float)
    model = make_model("logreg", 1, 73)
    model.fit(x, np.array([0, 0, 1, 1]))
    np.testing.assert_array_equal(model.steps[0][1].mean_, x.mean(axis=0))
    model.predict_proba(np.full((2, 2), 90000))
    np.testing.assert_array_equal(model.steps[0][1].mean_, x.mean(axis=0))


def test_threshold_uses_supplied_validation_and_records_coverage():
    p = np.array([[0.9, 0.1], [0.1, 0.9], [0.6, 0.4], [0.4, 0.6]])
    threshold, curve = choose_threshold(np.array([0, 1, 1, 0]), p)
    assert threshold == 0.65 and any(r["coverage"] == 0.5 for r in curve)


def test_empty_or_overlapping_folds_rejected():
    dataset = {"F_bandpower": np.ones((4, 6))}
    with pytest.raises(ValueError, match="Empty"):
        tune(dataset, [(np.array([], dtype=int), np.array([0]))], 73)
    with pytest.raises(ValueError, match="overlap"):
        tune(dataset, [(np.array([0, 1]), np.array([1, 2]))], 73)


def test_manifest_matches_source_splits():
    if not (ROOT / "reports/dataset_manifest.json").exists():
        pytest.skip("Requires downloaded real data and a built manifest")
    cfg = load_config()
    dataset, manifest = load_dataset(cfg)
    assert len(dataset["trial"]) == len(set(dataset["trial"]))
    assert manifest["config_hash"] == digest(cfg)
    for row in manifest["trials"]:
        if row["personal_split"] == "test":
            assert row["run_id"] == 12
        if row["cross_split"] == "test":
            assert row["subject_id"] in cfg["split"]["cross_subject_extension"]["test_subjects"]


def test_registered_bundles_compatibility_and_no_test_fitting():
    path = ROOT / "reports/training_summary.json"
    if not path.exists():
        pytest.skip("Requires trained local bundles")
    cfg = load_config()
    registry = json.loads(path.read_text())
    for entry in registry["bundles"]:
        bundle = ModelBundle(entry["name"], cfg)
        meta = bundle.metadata
        if bundle.name == "population":
            assert not set(meta["train_subjects"]) & set(
                cfg["split"]["cross_subject_extension"]["test_subjects"]
            )
        else:
            assert all("R12" not in trial for trial in meta["train_trial_ids"])
        for fold in meta["folds"]:
            assert not set(fold["train_ids"]) & set(fold["validation_ids"])
        changed = copy.deepcopy(cfg)
        changed["signal"]["wavelet"]["family"] = "sym5"
        with pytest.raises(ValueError, match="Incompatible"):
            ModelBundle(entry["name"], changed)
        with pytest.raises(ValueError, match="bank shape"):
            bundle.predict(np.ones((3, 480)), np.ones((4, 3, 480)), 1e-5, 1e-6)
        prediction = bundle.predict(np.zeros((3, 480)), np.zeros((5, 3, 480)), 0, 0)
        assert prediction["quality"] == "invalid"
