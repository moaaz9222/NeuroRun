"""Original-trial splitting, cue timing, crop grouping and scoring invariants."""

import numpy as np
import pytest

from neurorun.models import neurocross as nc
from neurorun.models.neurocross_training import epoch_indices, expanded_views, metrics


def test_matlab_fixation_to_cue_conversion():
    assert nc.cue_sample(1) == 500
    assert nc.cue_sample(1001) == 1500


def test_pooled_split_excludes_every_participants_validation_run():
    runs = np.tile(np.repeat(np.arange(1, 7), 48), 9)
    subjects = np.repeat(np.arange(1, 10), 288)
    for run in (4, 5, 6):
        tr, val = nc.split_run({"runs": runs}, run)
        assert len(tr) == 2160 and len(val) == 432
        assert not set(tr) & set(val)
        for subject in range(1, 10):
            assert np.count_nonzero(subjects[tr] == subject) == 240
            assert np.count_nonzero(subjects[val] == subject) == 48
        assert set(runs[val]) == {run}


def test_normalization_never_learns_from_transformed_validation(tmp_path):
    x = np.random.default_rng(5).normal(size=(8, 22, 1000)).astype(np.float32)
    norm = nc.Normalizer().fit(x[:4])
    saved_mean, saved_band = norm.mean.copy(), norm.band_scale.copy()
    a = norm.transform(x[4:])
    b = norm.transform(x[4:5])
    for key in a:
        np.testing.assert_array_equal(a[key][:1], b[key])
    norm.transform(x[4:] + 1000)
    np.testing.assert_array_equal(norm.mean, saved_mean)
    np.testing.assert_array_equal(norm.band_scale, saved_band)
    norm.save(tmp_path / "norm.npz")
    restored = nc.Normalizer.load(tmp_path / "norm.npz").transform(x[4:])
    for key in a:
        np.testing.assert_array_equal(a[key], restored[key])


def test_crop_sampling_preserves_original_trials_and_bounds():
    x = np.broadcast_to(np.arange(1000), (8, 22, 1000)).copy()
    labels, subjects, ids = (
        np.tile(np.arange(4), 2),
        np.repeat([1, 2], 4),
        [f"T{i}" for i in range(8)],
    )
    cropped, y, parents, people = expanded_views(x, labels, ids, subjects, 500)
    assert cropped.shape == (40, 22, 500)
    assert cropped[0, 0, 0] == 0 and cropped[-1, 0, -1] == 999
    for epoch in range(5):
        selected = epoch_indices(y, people, parents, 42 + epoch)
        assert len(selected) == 8
        assert set(np.asarray(parents)[selected]) == set(ids)
        np.testing.assert_array_equal(np.bincount(y[selected]), [2] * 4)


def test_metrics_count_all_trials_and_reject_bad_probabilities():
    y = np.tile(np.arange(4), 3)
    p = np.eye(4)[y] * 0.8 + 0.05
    m = metrics(y, p)
    assert m["trials"] == 12 and m["balanced_accuracy"] == 1 and m["f1_macro"] == 1
    assert np.asarray(m["confusion_matrix"]).sum() == 12
    with pytest.raises(ValueError):
        metrics(y, p * 2)


def test_real_T_loader_matches_recording_cue_and_all_classes():
    from neurorun.common import ROOT
    from neurorun.data.multisource import read_bnci

    data = nc.read_epochs(ROOT / "data/raw/bnci2014_001", 1)
    recording = read_bnci(1, "T", 1)
    cue = round(recording.annotations[0]["onset"] * 250)
    np.testing.assert_allclose(
        data["x"][0], recording.raw[:, cue : cue + 1000] * 1e6, rtol=1e-6, atol=1e-5
    )
    assert data["x"].shape == (288, 22, 1000)
    assert len(set(data["ids"])) == 288 and all("T" in key for key in data["ids"])
