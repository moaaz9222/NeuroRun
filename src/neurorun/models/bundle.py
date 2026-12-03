"""Load only locally generated, registry-matched bundles; validate input contracts."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from neurorun.common import ROOT, digest, file_hash, input_contract
from neurorun.features.extract import extract_features, feature_names


class ModelBundle:
    def __init__(self, name: str, cfg: dict):
        if Path(name).name != name or not name.replace("_", "").isalnum():
            raise ValueError("Choose a registered local bundle name")
        registry = json.loads((ROOT / "reports/training_summary.json").read_text())
        entry = next((item for item in registry["bundles"] if item["name"] == name), None)
        if entry is None:
            raise ValueError("Bundle is not in the locally generated registry")
        self.name = name
        self.metadata = json.loads((ROOT / f"artifacts/models/{name}.json").read_text())
        if digest(self.metadata) != entry["metadata_hash"]:
            raise ValueError("Bundle metadata integrity check failed")
        if self.metadata["contract_hash"] != digest(input_contract(cfg)):
            raise ValueError(
                "Incompatible fs/channels/filter/wavelet/features; retrain this config"
            )
        model_path = ROOT / f"artifacts/models/{name}.joblib"
        if file_hash(model_path) != entry["model_sha256"]:
            raise ValueError("Bundle model integrity check failed")
        self.model = joblib.load(model_path)  # only our registered and hashed local artifacts
        self.cfg = cfg
        self.kind = self.metadata["feature_kind"]
        if self.metadata["feature_names"] != feature_names(self.kind, cfg):
            raise ValueError("Feature order is incompatible")
        self.threshold = self.metadata["decision_threshold"]
        self.hash = entry["model_sha256"]

    def predict(self, epoch: np.ndarray, bank: np.ndarray, raw_ptp: float, raw_std: float) -> dict:
        if bank.shape != (len(self.cfg["signal"]["filter_bank_hz"]), *epoch.shape):
            raise ValueError("Filter bank shape does not match bundle")
        if epoch.shape != (
            len(self.cfg["data"]["channels"]),
            self.cfg["signal"]["epoch"]["expected_samples"],
        ):
            raise ValueError("Input epoch shape does not match bundle")
        if not np.isfinite(epoch).all() or not np.isfinite(bank).all():
            return {"quality": "invalid", "reason": "nonfinite_samples", "probabilities": None}
        if (
            not np.isfinite([raw_std, raw_ptp]).all()
            or raw_std < 1e-12
            or raw_ptp > self.metadata["quality_peak_to_peak_limit_volt"]
        ):
            return {"quality": "invalid", "reason": "signal_quality_gate", "probabilities": None}
        values = extract_features(epoch, bank, self.cfg)[self.kind]
        if values.size != len(self.metadata["feature_names"]) or not np.isfinite(values).all():
            raise ValueError("Feature vector violates the frozen schema")
        probability = self.model.predict_proba(values[None, :])[0]
        classes = self.model.classes_.astype(int)
        ordered = np.zeros(2)
        ordered[classes] = probability
        return {
            "quality": "valid",
            "reason": None,
            "probabilities": ordered.tolist(),
            "predicted_class": int(ordered.argmax()),
        }
