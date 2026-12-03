"""Scientific contract checks use explicit test signals, never fake demo EEG."""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest

from neurorun.common import load_config
from neurorun.control.policy import DecisionPolicy
from neurorun.control.replay import ReplaySession
from neurorun.data.dataset import RecordedRun, read_run, trial_windows
from neurorun.features.extract import extract_features, feature_names, wavelet_analysis
from neurorun.game.engine import GameEngine, Obstacle
from neurorun.signal.processing import CausalProcessor


@pytest.fixture
def cfg():
    return load_config()


def test_causal_chunk_parity_and_future_independence(cfg):
    raw = np.random.default_rng(73).normal(size=(3, 2000)) * 1e-5
    offline, offline_bank = CausalProcessor(cfg).process(raw)
    processor = CausalProcessor(cfg)
    chunks, banks = [], []
    for start in range(0, raw.shape[-1], 37):
        main, bank = processor.process(raw[:, start : start + 37])
        chunks.append(main)
        banks.append(bank)
    np.testing.assert_allclose(np.concatenate(chunks, axis=-1), offline, atol=1e-18)
    np.testing.assert_allclose(np.concatenate(banks, axis=-1), offline_bank, atol=1e-18)
    altered = raw.copy()
    altered[:, 1000:] *= 300
    changed, _ = CausalProcessor(cfg).process(altered)
    np.testing.assert_array_equal(changed[:, :1000], offline[:, :1000])
    processor.reset()
    main, _ = processor.process(raw)
    np.testing.assert_array_equal(main, offline)


def test_features_and_reconstruction(cfg):
    t = np.arange(480) / 160
    raw = np.stack([np.sin(2 * np.pi * f * t) * 1e-5 for f in (10, 18, 24)])
    main, bank = CausalProcessor(cfg).process(raw)
    values = extract_features(main, bank, cfg)
    assert {k: len(v) for k, v in values.items()} == {"bandpower": 6, "dwt": 60, "filterbank": 15}
    for kind, value in values.items():
        assert len(feature_names(kind, cfg)) == len(value)
        assert np.isfinite(value).all()
    assert wavelet_analysis(main, cfg)["relative_reconstruction_error"] < 1e-6
    assert np.argmax(values["filterbank"].reshape(5, 3), axis=0).tolist() == [0, 2, 4]


def test_real_edf_contract_and_windows(cfg):
    rec = read_run(1, 4, cfg)
    assert rec.fs == 160 and rec.raw.shape[0] == 3
    assert np.max(abs(rec.raw)) < 0.01  # EDF reader returns volts, not microvolts
    labelled = trial_windows(rec, cfg, include_labels=True)
    public = trial_windows(rec, cfg)
    assert {w["class_id"] for w in labelled} == {0, 1}
    assert all("class_id" not in w and "code" not in w for w in public)
    for window in labelled:
        assert window["end_sample"] - window["start_sample"] == 480
        assert window["end_sample"] <= rec.raw.shape[-1]
        event = next(a for a in rec.annotations if a["onset"] == window["cue_onset_seconds"])
        assert window["class_id"] == cfg["data"]["label_map"][event["code"]]
    with pytest.raises(ValueError, match="only left/right"):
        read_run(1, 3, cfg)
    changed = copy.deepcopy(cfg)
    changed["data"]["channels"] = ["C3", "Cz", "ABSENT_CHANNEL"]
    with pytest.raises(ValueError, match="Missing configured channels"):
        read_run(1, 4, changed)
    changed = copy.deepcopy(cfg)
    changed["data"]["expected_fs_hz"] = 128
    with pytest.raises(ValueError, match="sampling_rate"):
        read_run(1, 4, changed)


def test_bounds_and_filters_reject_invalid(cfg):
    rec = RecordedRun(
        1, 4, 160, np.ones((3, 900)), [{"code": "T1", "onset": 4.0, "duration": 1.0}], [], "test"
    )
    assert trial_windows(rec, cfg)[0]["exclusion_reason"] == "epoch_exceeds_task_interval"
    with pytest.raises(ValueError):
        CausalProcessor(cfg).process(np.full((3, 20), np.nan))
    with pytest.raises(ValueError):
        CausalProcessor(cfg).process(np.ones((2, 20)))


def test_prespecified_partitions_are_disjoint(cfg):
    cross = cfg["split"]["cross_subject_extension"]
    sets = [set(cross[key]) for key in ("train_subjects", "validation_subjects", "test_subjects")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert set.union(*sets) == set(range(1, 110))
    assert not set(cfg["split"]["personal"]["development_runs"]) & set(
        cfg["split"]["personal"]["test_runs"]
    )


def test_abstention_duplicates_stop_and_reset():
    policy = DecisionPolicy(0.7)
    assert (
        policy.decide("a", {"quality": "valid", "probabilities": [0.6, 0.4]})["status"]
        == "uncertain"
    )
    assert policy.decide("b", {"quality": "invalid"})["target_lane"] is None
    accepted = policy.decide("c", {"quality": "valid", "probabilities": [0.1, 0.9]})
    assert accepted["target_lane"] == 1
    assert (
        policy.decide("c", {"quality": "valid", "probabilities": [0.9, 0.1]})["status"]
        == "duplicate"
    )
    policy.enabled = False
    assert (
        policy.decide("d", {"quality": "valid", "probabilities": [0.1, 0.9]})["status"] == "stopped"
    )
    policy.reset()
    assert (
        policy.decide("c", {"quality": "valid", "probabilities": [0.9, 0.1]})["status"]
        == "accepted"
    )


def test_game_score_collision_game_over_stop(cfg):
    game = GameEngine(cfg)
    game.obstacles = [Obstacle(0, 1, 0.999)]
    game.step(1 / 60)
    assert game.score == 1 and game.collisions == 0
    game.obstacles = [Obstacle(1, 0, 0.999)]
    game.step(1 / 60)
    assert game.collisions == 1
    before = game.snapshot()
    game.running = False
    game.step(1 / 60)
    assert game.elapsed == before["elapsed"]
    assert not game.apply_command({"trial_id": "a", "status": "accepted", "target_lane": 1})
    cfg_end = copy.deepcopy(cfg)
    cfg_end["game"]["collision_mode_initial"] = "game_over"
    game = GameEngine(cfg_end)
    game.obstacles = [Obstacle(0, game.lane, 0.999)]
    game.step(1 / 60)
    assert game.game_over and not game.running
    game.reset()
    assert not game.game_over and game.score == 0 and game.lane == 0


class InspectingTestBundle:
    """Explicit test double checks replay samples without using real model outcomes."""

    name, threshold, hash = "test", 0.7, "test-only"

    def __init__(self):
        self.epochs = []

    def predict(self, epoch, bank, raw_ptp, raw_std):
        self.epochs.append((epoch.copy(), bank.copy()))
        return {"quality": "valid", "probabilities": [0.8, 0.2], "predicted_class": 0}


def test_replay_parity_and_label_isolation_pause_stop_reset(cfg):
    rec = read_run(1, 4, cfg)  # development run only
    main, banks = CausalProcessor(cfg).process(rec.raw)
    bundle = InspectingTestBundle()
    session = ReplaySession(rec, bundle, cfg)
    session.start()
    while session.state == "running":
        session.advance(0.1)
    windows = trial_windows(rec, cfg)
    assert len(session.trace) == len(windows) == len(bundle.epochs)
    for window, (epoch, bank), row in zip(windows, bundle.epochs, session.trace, strict=True):
        start, end = window["start_sample"], window["end_sample"]
        np.testing.assert_allclose(epoch, main[:, start:end], atol=1e-18)
        np.testing.assert_allclose(bank, banks[:, :, start:end], atol=1e-18)
        assert row["sample_cursor"] == end
        assert "ground_truth" not in row and "class_id" not in row
    swapped = replace(
        rec,
        annotations=[
            {**a, "code": {"T1": "T2", "T2": "T1"}.get(a["code"], a["code"])}
            for a in rec.annotations
        ],
    )
    other = ReplaySession(swapped, InspectingTestBundle(), cfg)
    other.start()
    while other.state == "running":
        other.advance(0.1)
    assert [(r["probabilities"], r["target_lane"]) for r in session.trace] == [
        (r["probabilities"], r["target_lane"]) for r in other.trace
    ]
    session.reset()
    assert not session.trace and session.cursor == 0 and session.game.score == 0
    session.start()
    session.advance(0.1)
    session.pause()
    cursor = session.cursor
    session.advance(0.1)
    assert session.cursor == cursor
    session.start()
    session.advance(0.1)
    assert session.cursor > cursor
    session.stop()
    stopped = session.cursor
    session.start()  # stop requires reset, not resume
    session.advance(0.1)
    assert session.cursor == stopped
