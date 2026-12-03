"""Load only completed NeuroRun-MI releases for the recorded-EEG playground."""

import json
from functools import lru_cache

import numpy as np

from neurorun.common import ROOT
from neurorun.models import neurocross as nc
from neurorun.models.fusion import sha256
from neurorun.models.pretrained import ACTIONS, MODEL_LOCK, four_config, read_four

REGISTRY = ROOT / "reports/neurocross_mi/registry.json"
SOURCE = "bnci_neurocross"


def neurocross_config():
    cfg = four_config()
    cfg["data"]["source"] = SOURCE
    cfg["signal"]["epoch"].update(
        start_seconds=0.0, end_seconds_exclusive=4.0, expected_samples=1000
    )
    return cfg


def read_neurocross(subject, run, session="E"):
    recording, _ = read_four(subject, run, session)
    return recording, neurocross_config()


@lru_cache(maxsize=2)
def load_bundle(subject, registry_hash):
    registry = json.loads(REGISTRY.read_text())
    entry = next((r for r in registry["bundles"] if r["subject"] == subject), None)
    if entry is None:
        raise ValueError("This participant has no completed NeuroRun-MI model")
    folder = (ROOT / entry["directory"]).resolve()
    if not folder.is_relative_to((ROOT / "artifacts/models/neurocross_mi").resolve()):
        raise ValueError("Invalid release directory")
    if not entry["training_completed"] or entry["pretrained_weights"]:
        raise ValueError("Expected completed project training")
    for name, checksum in [
        (entry["weights"], entry["weights_sha256"]),
        ("normalization.npz", entry["normalization_sha256"]),
    ]:
        path = (folder / name).resolve()
        if not path.is_relative_to(folder) or sha256(path) != checksum:
            raise ValueError("NeuroRun-MI artifact hash mismatch")
    with MODEL_LOCK:
        model = nc.build_model(**entry["model_config"])
        model.load_weights(folder / entry["weights"])
        normalizer = nc.Normalizer.load(folder / "normalization.npz")
    return model, normalizer, entry


class NeuroCrossBundle:
    uses_raw_window = True
    n_classes = 4
    source = SOURCE

    def __init__(self, subject):
        self.subject = subject
        self.model, self.normalizer, self.metadata = load_bundle(subject, sha256(REGISTRY))
        self.name = self.metadata["name"]
        self.hash = self.metadata["weights_sha256"]
        self.threshold = self.metadata["threshold"]

    def predict_batch(self, epochs):
        epochs = nc.check_epochs(epochs)
        with MODEL_LOCK:
            if self.metadata["model_config"]["samples"] == 500:
                scores = [
                    nc.probabilities(
                        self.model, self.normalizer.transform(epochs[..., start : start + 500])
                    )
                    for start in (0, 125, 250, 375, 500)
                ]
                return np.mean(scores, axis=0)
            return nc.probabilities(self.model, self.normalizer.transform(epochs))

    def predict_raw(self, raw):
        raw = np.asarray(raw, dtype=np.float64)
        if raw.shape != (22, 1000) or not np.isfinite(raw).all():
            return {"quality": "invalid", "reason": "invalid_raw_window", "probabilities": None}
        p = self.predict_batch(raw[None] * 1e6)[0]
        label = int(p.argmax())
        return {
            "quality": "valid" if np.std(raw, axis=-1).min() > 1e-12 else "invalid",
            "probabilities": p.tolist(),
            "predicted_class": label,
            "imagery": nc.CLASSES[label],
            "action": ACTIONS[label],
            "checkpoint_origin": "NeuroRun-MI; trained here from random weights",
        }
