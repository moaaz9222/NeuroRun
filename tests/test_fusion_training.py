"""Scientific boundaries and features for from-scratch four-class training."""

import numpy as np
import pytest

from neurorun.common import ROOT
from neurorun.models.fusion import (
    FusionNormalizer,
    development_split,
    read_epochs,
    wavelet_features,
)
from neurorun.models.pretrained import official_epochs


def test_run_split_has_no_overlap_and_all_four_classes():
    x, y, groups, _, _ = read_epochs(ROOT / "data/raw/bnci2014_001", 1, "T")
    train, validation = development_split(groups)
    assert len(train) == 240 and len(validation) == 48
    assert not set(train) & set(validation)
    assert set(groups[train]) == {1, 2, 3, 4, 5}
    assert set(groups[validation]) == {6}
    assert set(y[train]) == set(y[validation]) == {0, 1, 2, 3}
    expected, labels, _, _ = official_epochs(1, "T")
    np.testing.assert_allclose(x, expected, rtol=1e-6, atol=1e-4)
    np.testing.assert_array_equal(y, labels)


def test_normalization_fits_training_only_and_single_window_parity(tmp_path):
    x = np.random.default_rng(123).normal(size=(6, 22, 1125)).astype(np.float32)
    normalizer = FusionNormalizer().fit(x[:4])
    original_mean = normalizer.raw_mean.copy()
    heldout = x[4:] * 100 + 20
    batch = normalizer.transform(heldout)
    one = normalizer.transform(heldout[:1])
    for name in batch:
        np.testing.assert_allclose(batch[name][:1], one[name], rtol=1e-6, atol=1e-5)
        assert np.isfinite(batch[name]).all()
    np.testing.assert_array_equal(normalizer.raw_mean, original_mean)
    path = tmp_path / "stats.npz"
    normalizer.save(path)
    restored = FusionNormalizer.load(path)
    for name, values in restored.transform(x).items():
        np.testing.assert_array_equal(values, normalizer.transform(x)[name])


def test_wavelet_features_distinguish_frequency_and_reject_invalid_input():
    t = np.arange(1125) / 250
    x = np.stack([np.tile(np.sin(2 * np.pi * f * t), (22, 1)) for f in (10, 40)])
    features = wavelet_features(x)
    assert features.shape == (2, 6, 8, 22)
    assert not np.allclose(features[0], features[1])
    with pytest.raises(ValueError):
        wavelet_features(np.zeros((1, 22, 100)))
    x[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        wavelet_features(x)
