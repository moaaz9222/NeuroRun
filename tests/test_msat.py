"""Data boundaries for the new experiment; no session E or model training needed."""
import numpy as np
import pytest

from neurorun.models.msat import MSATNormalizer, run_split


def test_every_development_fold_preserves_runs_and_never_fits_heldout_statistics(tmp_path):
    groups=np.repeat(np.arange(1,7),4)
    x=np.random.default_rng(18).normal(size=(24,22,1125)).astype(np.float32)
    for run in (4,5,6):
        train,val=run_split(groups,run)
        assert not set(train)&set(val)
        assert set(groups[val])=={run}
        norm=MSATNormalizer().fit(x[train])
        original_mean=norm.mean.copy()
        before=norm.transform(x[val])["temporal"]
        single=norm.transform(x[val[:1]])["temporal"]
        np.testing.assert_array_equal(before[:1],single)
        assert before.shape==(4,1125,22,1)
        norm.transform(x[val]+1000)
        np.testing.assert_array_equal(norm.mean,original_mean)
        path=tmp_path/f"run{run}.npz"
        norm.save(path)
        np.testing.assert_array_equal(MSATNormalizer.load(path).transform(x[val])["temporal"],before)


def test_invalid_normalization_and_runs_rejected(tmp_path):
    with pytest.raises(ValueError):
        run_split(np.repeat([1,2,3],4),6)
    with pytest.raises(ValueError):
        run_split(np.repeat(np.arange(1,7),4),7)
    path=tmp_path/"invalid.npz"
    np.savez(path,mean=np.zeros((22,1)),scale=np.zeros((22,1)))
    with pytest.raises(ValueError,match="Nonpositive"):
        MSATNormalizer.load(path)
