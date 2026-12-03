"""Additional reporting metrics; this module does not participate in model selection."""

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from neurorun.models.neurocross_training import metrics


def complete_metrics(y, probabilities):
    result = metrics(y, probabilities)
    y, p = np.asarray(y), np.asarray(probabilities)
    for average in ("micro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y, p.argmax(axis=1), average=average, zero_division=0
        )
        result.update(
            {
                f"precision_{average}": float(precision),
                f"recall_{average}": float(recall),
                f"f1_{average}": float(f1),
            }
        )
    for row in result["per_class"]:
        row["npv"] = row["tn"] / max(row["tn"] + row["fn"], 1)
        row["false_positive_rate"] = row["fp"] / max(row["fp"] + row["tn"], 1)
        row["false_negative_rate"] = row["fn"] / max(row["fn"] + row["tp"], 1)
    for metric in ("specificity", "npv", "false_positive_rate", "false_negative_rate"):
        result[f"{metric}_macro"] = float(np.mean([r[metric] for r in result["per_class"]]))
    result["error_rate"] = 1 - result["accuracy"]
    return result
