"""One absolute lane command per completed, valid and confident trial."""

from __future__ import annotations

import numpy as np


class DecisionPolicy:
    def __init__(self, threshold: float, n_classes: int = 2):
        if n_classes not in (2, 4) or not 1 / n_classes <= threshold <= 1:
            raise ValueError("Threshold must be a probability above chance")
        self.n_classes = n_classes
        self.threshold = threshold
        self.seen: set[str] = set()
        self.enabled = True

    def reset(self):
        self.seen.clear()
        self.enabled = True

    def decide(self, trial_id: str, prediction: dict) -> dict:
        result = {"trial_id": trial_id, "status": "stopped", "target_lane": None}
        if not self.enabled:
            return result
        if trial_id in self.seen:
            return {**result, "status": "duplicate"}
        self.seen.add(trial_id)
        if prediction["quality"] != "valid":
            return {**result, "status": "invalid"}
        p = np.asarray(prediction["probabilities"], dtype=float)
        if p.shape != (self.n_classes,) or not np.isfinite(p).all() or np.any(p < 0):
            return {**result, "status": "invalid"}
        if not np.isclose(p.sum(), 1):
            return {**result, "status": "invalid"}
        if p.max() < self.threshold:
            return {**result, "status": "uncertain"}
        label = int(p.argmax())
        return {
            **result,
            "status": "accepted",
            "predicted_class": label,
            "action": ("left", "right", "jump", "duck")[label],
            "target_lane": label if label < 2 else None,
        }
