"""The independent final audit rejects altered metrics and omitted/changed trials."""

import copy
import importlib.util

import numpy as np
import pytest

from neurorun.common import ROOT
from neurorun.models.neurocross_metrics import complete_metrics

spec = importlib.util.spec_from_file_location(
    "neurocross_evaluation_audit", ROOT / "scripts/audit_neurocross_evaluation.py"
)
auditor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auditor)


def prediction_fixture():
    y = np.asarray([0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3])
    predicted = np.asarray([0, 1, 1, 2, 1, 0, 2, 2, 3, 1, 3, 2])
    probabilities = np.eye(4)[predicted] * 0.7 + 0.075
    rows = [
        {
            "trial_id": f"trial{i}",
            "true_class": int(label),
            "predicted_class": int(pred),
            "probabilities": p.tolist(),
            "expert_artifact": i % 2,
        }
        for i, (label, pred, p) in enumerate(zip(y, predicted, probabilities, strict=True))
    ]
    source = {
        r["trial_id"]: {"label": r["true_class"], "artifact": r["expert_artifact"]} for r in rows
    }
    return rows, complete_metrics(y, probabilities), source


def test_independent_metrics_check_on_imperfect_imbalanced_predictions():
    rows, recorded, source = prediction_fixture()
    result = auditor.audit_metrics(rows, recorded)
    assert result["accuracy"] != result["balanced_accuracy"]
    auditor.verify_trial_table(rows, source)


@pytest.mark.parametrize("metric", ["f1_macro", "log_loss", "npv_macro"])
def test_altered_metric_is_rejected(metric):
    rows, recorded, _ = prediction_fixture()
    recorded[metric] += 0.01
    with pytest.raises(ValueError, match="Metric mismatch"):
        auditor.audit_metrics(rows, recorded)


@pytest.mark.parametrize("mutation", ["omit", "duplicate", "artifact", "label"])
def test_trial_coverage_and_original_metadata_are_required(mutation):
    rows, _, source = prediction_fixture()
    rows = copy.deepcopy(rows)
    if mutation == "omit":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = rows[0]
    elif mutation == "artifact":
        rows[0]["expert_artifact"] = 1
    else:
        rows[0]["true_class"] = 3
    with pytest.raises(ValueError):
        auditor.verify_trial_table(rows, source)
