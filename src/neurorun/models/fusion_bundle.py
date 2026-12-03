"""Load locally trained NeuroWaveFusion artifacts into the existing replay pipeline."""

from functools import lru_cache

import numpy as np

from neurorun.common import ROOT
from neurorun.models.fusion import (
    ACTIONS,
    CLASSES,
    SOURCE,
    FusionNormalizer,
    build_model,
    predict,
    sha256,
)
from neurorun.models.pretrained import MODEL_LOCK, four_config, read_four

MODELS = ROOT / "artifacts/models/fusion_v2"


def fusion_config():
    cfg = four_config()
    cfg["data"]["source"] = SOURCE
    return cfg


def read_fusion(subject, run, session="E"):
    recording, _ = read_four(subject, run, session)
    return recording, fusion_config()


@lru_cache(maxsize=2)
def load_fusion(subject, variant="fusion"):
    import json

    prefix = f"fusion_A{subject:02d}_{variant}"
    metadata = json.loads((MODELS / f"{prefix}.json").read_text())
    if not metadata.get("training_completed") or metadata.get("pretrained_weights"):
        raise ValueError("Expected a completed from-scratch training bundle")
    weights = MODELS / f"{prefix}.weights.h5"
    stats = MODELS / f"{prefix}_normalization.npz"
    if sha256(weights) != metadata["weights_sha256"]:
        raise ValueError("Fusion weights hash mismatch")
    if sha256(stats) != metadata["normalization_sha256"]:
        raise ValueError("Fusion normalization hash mismatch")
    with MODEL_LOCK:
        model = build_model(variant, metadata["seed"] + subject)
        model.load_weights(weights)
        normalizer = FusionNormalizer.load(stats)
        predict(model, normalizer.transform(np.zeros((1, 22, 1125))), variant)
    return model, normalizer, metadata


class FusionBundle:
    uses_raw_window = True
    n_classes = 4
    source = SOURCE

    def __init__(self, subject, variant="fusion"):
        self.subject = subject
        self.variant = variant
        self.model, self.normalizer, self.metadata = load_fusion(subject, variant)
        self.name = self.metadata["name"]
        self.hash = self.metadata["weights_sha256"]
        self.threshold = self.metadata["threshold"]

    def predict_batch(self, microvolt_epochs):
        with MODEL_LOCK:
            return predict(self.model, self.normalizer.transform(microvolt_epochs), self.variant)

    def predict_raw(self, raw):
        raw = np.asarray(raw, dtype=np.float64)
        if raw.shape != (22, 1125) or not np.isfinite(raw).all():
            return {"quality": "invalid", "reason": "invalid_raw_window", "probabilities": None}
        p = self.predict_batch(raw[None] * 1e6)[0]
        label = int(p.argmax())
        return {
            "quality": "valid" if np.std(raw, axis=-1).min() > 1e-12 else "invalid",
            "probabilities": p.tolist(),
            "predicted_class": label,
            "imagery": CLASSES[label],
            "action": ACTIONS[label],
            "checkpoint_origin": "Project NeuroWaveFusion; locally trained from random weights",
        }
