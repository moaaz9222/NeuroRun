"""Four-way decoding, authoritative vertical collisions, and original input parity."""

import numpy as np
import pytest

from neurorun.control.policy import DecisionPolicy
from neurorun.data.dataset import trial_windows
from neurorun.game.engine import GameEngine, Obstacle
from neurorun.models.pretrained import four_config, official_epochs, read_four


def test_four_probabilities_map_to_distinct_actions_and_abstain():
    policy = DecisionPolicy(0.4, n_classes=4)
    for label, action in enumerate(("left", "right", "jump", "duck")):
        p = np.full(4, 0.05)
        p[label] = 0.85
        decision = policy.decide(str(label), {"quality": "valid", "probabilities": p})
        assert decision["action"] == action
        assert decision["target_lane"] == (label if label < 2 else None)
        assert (
            policy.decide(str(label), {"quality": "valid", "probabilities": p})["status"]
            == "duplicate"
        )
    assert (
        policy.decide("uncertain", {"quality": "valid", "probabilities": [0.25] * 4})["status"]
        == "uncertain"
    )
    assert (
        policy.decide("bad", {"quality": "valid", "probabilities": [0.5, 0.5]})["status"]
        == "invalid"
    )


@pytest.mark.parametrize(
    "action,kind,expected_collision",
    [
        ("jump", "hurdle", 0),
        ("duck", "beam", 0),
        ("jump", "beam", 1),
        ("duck", "hurdle", 1),
        ("jump", "block", 1),
    ],
)
def test_vertical_actions_have_real_collision_effects(action, kind, expected_collision):
    game = GameEngine(four_config())
    game.next_spawn = 100
    game.obstacles = [Obstacle(1, game.lane, progress=0.999, kind=kind)]
    assert game.apply_command({"trial_id": "one", "status": "accepted", "action": action})
    assert not game.apply_command({"trial_id": "one", "status": "accepted", "action": action})
    game.step(0.05)
    assert game.collisions == expected_collision
    assert game.score == 1 - expected_collision
    for _ in range(45):
        game.step(0.05)
    assert game.action == "run"


def test_four_window_exactly_matches_official_mat_slice_without_labels():
    recording, cfg = read_four(1, 1, "T")
    windows = trial_windows(recording, cfg)
    expected, labels, _, _ = official_epochs(1, "T")
    assert len(windows) == 48
    assert set(labels) == {0, 1, 2, 3}
    for window, epoch in zip(windows, expected[:48], strict=True):
        assert window["exclusion_reason"] is None
        assert "class_id" not in window
        np.testing.assert_allclose(
            recording.raw[:, window["start_sample"] : window["end_sample"]] * 1e6,
            epoch,
            rtol=1e-12,
            atol=1e-10,
        )
    original = [dict(a) for a in recording.annotations]
    for annotation in recording.annotations:
        annotation["code"] = "T4"  # Change every label but preserve cue timing.
    assert trial_windows(recording, cfg) == windows
    recording.annotations = original
