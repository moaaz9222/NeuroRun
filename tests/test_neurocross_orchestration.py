"""Resume manifests and ranking must remain stable across process restarts."""

import importlib.util

import pytest

from neurorun.common import ROOT


def runner():
    spec = importlib.util.spec_from_file_location(
        "neurocross_runner_test", ROOT / "scripts/train_neurocross.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manifests_resume_with_json_normalized_device_and_candidate_tuples(tmp_path):
    module = runner()
    value = {"specs": [("gated", "personal")], "gpu": {"compute_capability": (6, 1)}}
    module.immutable_json(tmp_path / "manifest.json", value)
    module.immutable_json(tmp_path / "manifest.json", value)
    with pytest.raises(ValueError, match="Immutable"):
        module.immutable_json(
            tmp_path / "manifest.json", {**value, "specs": [("cross", "personal")]}
        )


def test_ranking_uses_participant_means_not_job_count():
    module = runner()

    def row(subject, ba):
        return {
            "candidate": "gated",
            "recipe": "personal",
            "subject": subject,
            "parameters": 100,
            "metrics": {"balanced_accuracy": ba, "f1_macro": ba},
        }

    ranking = module.rank([row(1, 1.0), row(1, 1.0), row(2, 0.0)])
    assert ranking[0]["mean_participant_ba"] == 0.5
