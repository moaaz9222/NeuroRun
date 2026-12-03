"""Leakage boundaries, source mapping and offline/replay parity for new models."""

import copy
import json

import numpy as np
import pytest
from sklearn.base import clone

from neurorun.common import ROOT, file_hash
from neurorun.control.replay import ReplaySession
from neurorun.data.dataset import trial_windows
from neurorun.data.multisource import read_source
from neurorun.models.spatial import SpatialFeatures
from neurorun.models.v2 import SpatialBundle


@pytest.mark.parametrize("kind", ["csp", "fbcsp", "wavelet_csp", "tangent"])
def test_spatial_features_are_fitted_only_to_training_and_cloneable(kind):
    rng = np.random.default_rng(49)
    x = rng.normal(size=(18, 4, 8, 128))
    y = np.arange(18) % 2
    x[y == 0, :, 0] *= 3
    x[y == 1, :, 1] *= 3
    transform = SpatialFeatures(kind, 4, 0.1)
    clone(transform).fit(x[:12], y[:12])
    transform.fit(x[:12], y[:12])
    before = copy.deepcopy(transform.__dict__)
    values = transform.transform(x[12:])
    assert values.shape[0] == 6 and np.isfinite(values).all()
    transform.transform(x[12:] * 100)
    for key in before:
        if key.endswith("_"):
            np.testing.assert_array_equal(
                np.asarray(before[key]), np.asarray(transform.__dict__[key])
            )


def test_real_bnci_mapping_native_units_and_run_boundaries():
    recording, cfg = read_source("bnci", 1, 1, "T")
    assert recording.fs == 250 and recording.raw.shape[0] == 22
    assert "EOG1" not in cfg["data"]["channels"]
    assert np.abs(recording.raw).max() < 0.01  # volts, not MAT microvolts
    windows = trial_windows(recording, cfg, include_labels=True)
    assert len(windows) == 24
    assert sorted(w["class_id"] for w in windows) == [0] * 12 + [1] * 12
    for window in windows:
        assert window["end_sample"] - window["start_sample"] == 750
        assert window["start_sample"] == round((window["cue_onset_seconds"] + 0.5) * 250)
        assert window["exclusion_reason"] is None
    assert all("class_id" not in w for w in trial_windows(recording, cfg))
    with pytest.raises(ValueError):
        read_source("bnci", 1, 7, "T")
    with pytest.raises(ValueError):
        read_source("bnci", 1, 1, "bad")


def test_bnci_models_frozen_without_e_session_sources():
    path = ROOT / "reports/v2/bnci_registry.json"
    if not path.exists():
        pytest.skip("Train BNCI models first")
    registry = json.loads(path.read_text())
    assert len(registry["bundles"]) == 9
    for entry in registry["bundles"]:
        metadata = json.loads((ROOT / f"artifacts/models/v2/{entry['name']}.json").read_text())
        assert metadata["frozen_before_evaluation"]
        assert metadata["training_sources"] == [
            file_hash(ROOT / f"data/raw/bnci2014_001/A{entry['subject']:02d}T.mat")
        ]
        assert all("R10" not in t for t in metadata["development_trial_ids"])
        for candidate in metadata["all_candidates"]:
            assert len(candidate["folds"]) == 6
            for fold in candidate["folds"]:
                assert fold["validation_run"] not in fold["train_runs"]


@pytest.mark.parametrize("source", ["bnci", "physionet"])
def test_spatial_real_replay_matches_offline_and_never_uses_labels(source):
    path = ROOT / f"reports/v2/{source}_registry.json"
    if not path.exists():
        pytest.skip("Train source models first")
    # Development recording only: no test-label access during pipeline verification.
    run = 1 if source == "bnci" else 4
    recording, cfg = read_source(source, 1, run, "T")
    bundle = SpatialBundle(source, 1)
    session = ReplaySession(recording, bundle, cfg)
    from neurorun.signal.processing import CausalProcessor, quality_statistics

    main, bank = CausalProcessor(cfg).process(recording.raw)
    first = session.windows[0]
    start, end = first["start_sample"], first["end_sample"]
    ptp, std = quality_statistics(recording.raw[:, start:end])
    expected = bundle.predict(main[:, start:end], bank[:, :, start:end], ptp, std)
    swapped = copy.deepcopy(recording)
    for annotation in swapped.annotations:
        annotation["code"] = {"T1": "T2", "T2": "T1"}.get(annotation["code"], annotation["code"])
    alternate = ReplaySession(swapped, bundle, cfg)
    session.start()
    alternate.start()
    while not session.trace:
        session.advance(1 / 60)
        alternate.advance(1 / 60)
    assert session.trace[0]["sample_cursor"] == end
    assert "class_id" not in session.trace[0]
    np.testing.assert_allclose(
        session.trace[0]["probabilities"], expected["probabilities"], atol=1e-8
    )
    np.testing.assert_array_equal(
        session.trace[0]["probabilities"], alternate.trace[0]["probabilities"]
    )
    assert session.game.lane == alternate.game.lane
    with pytest.raises(ValueError):
        bundle.predict(main[:, start : end - 1], bank[:, :, start : end - 1], ptp, std)


def test_replay_speed_can_leave_game_on_wall_clock():
    class FakeBundle:
        name = "test"
        threshold = 0.7
        hash = "test"

        def predict(self, *args):
            return {"quality": "valid", "probabilities": [0.8, 0.2]}

    recording, cfg = read_source("physionet", 1, 4)
    session = ReplaySession(recording, FakeBundle(), cfg)
    session.start()
    for _ in range(120):
        session.advance(1 / 60, game_dt=1 / 240)
    assert session.clock == pytest.approx(2)
    assert session.game.elapsed == pytest.approx(0.5)
