"""An incomplete or modified cohort must never reach E evaluation."""

import numpy as np
import pytest

from neurorun.models import neurocross as nc
from neurorun.models import neurocross_training as training
from neurorun.models.fusion import save_json, sha256
from neurorun.models.neurocross_bundle import neurocross_config, read_neurocross
from neurorun.models.neurocross_release import verify_release


def frozen_fixture(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    selection = {"seeds": [42, 2026, 2027]}
    save_json(release / "selection.json", selection)
    save_json(
        tmp_path / "provenance.json",
        {"code_sha256": {"model": sha256(nc.__file__), "training": sha256(training.__file__)}},
    )
    models = []
    for seed in selection["seeds"]:
        for subject in range(1, 10):
            folder = release / f"seed{seed}" / f"A{subject:02d}"
            folder.mkdir(parents=True)
            (folder / "weights.bin").write_bytes(b"test fixture; not real model weights")
            (folder / "normalization.npz").write_bytes(b"test normalization fixture")
            models.append(
                {
                    "subject": subject,
                    "seed": seed,
                    "directory": str(folder.relative_to(release)),
                    "weights": "weights.bin",
                    "weights_sha256": sha256(folder / "weights.bin"),
                    "normalization_sha256": sha256(folder / "normalization.npz"),
                    "training_completed": True,
                    "pretrained_weights": False,
                }
            )
    freeze = {
        "models": models,
        "selection_sha256": sha256(release / "selection.json"),
        "provenance_sha256": sha256(tmp_path / "provenance.json"),
    }
    save_json(release / "freeze.json", freeze)
    return release, freeze


def test_freeze_requires_all_seeds_and_people(tmp_path):
    release, freeze = frozen_fixture(tmp_path)
    assert len(verify_release(release)[0]["models"]) == 27
    freeze["models"].pop()
    save_json(release / "freeze.json", freeze)
    with pytest.raises(ValueError, match="complete"):
        verify_release(release)


def test_freeze_checks_all_weights_not_only_selected_person(tmp_path):
    release, freeze = frozen_fixture(tmp_path)
    last = freeze["models"][-1]
    (release / last["directory"] / last["weights"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        verify_release(release)


def test_replay_window_matches_training_epoch():
    from neurorun.common import ROOT

    recording, cfg = read_neurocross(1, 1, "T")
    assert cfg == neurocross_config()
    assert cfg["signal"]["epoch"]["expected_samples"] == 1000
    start = round(recording.annotations[0]["onset"] * 250)
    data = nc.read_epochs(ROOT / "data/raw/bnci2014_001", 1)
    np.testing.assert_allclose(
        recording.raw[:, start : start + 1000] * 1e6, data["x"][0], rtol=1e-6, atol=1e-5
    )


def test_unfrozen_evaluation_never_opens_E(tmp_path, monkeypatch):
    import importlib.util

    from neurorun.common import ROOT

    spec = importlib.util.spec_from_file_location(
        "neurocross_evaluator_test", ROOT / "scripts/evaluate_neurocross.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def prohibited(*args, **kwargs):
        raise AssertionError("An unfrozen evaluator attempted to read EEG")

    monkeypatch.setattr(nc, "read_epochs", prohibited)
    with pytest.raises(FileNotFoundError):
        module.evaluate(tmp_path / "missing_release", tmp_path)


def test_reporting_metrics_include_weighted_micro_and_class_error_rates():
    from neurorun.models.neurocross_metrics import complete_metrics

    y = np.tile(np.arange(4), 3)
    p = np.eye(4)[y] * 0.8 + 0.05
    score = complete_metrics(y, p)
    assert score["precision_weighted"] == score["recall_micro"] == score["f1_micro"] == 1
    assert score["npv_macro"] == 1 and score["false_positive_rate_macro"] == 0
    assert score["error_rate"] == 0
