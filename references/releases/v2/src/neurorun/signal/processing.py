"""Stateful causal SOS filtering; identical sample processing offline and replay."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt


class CausalProcessor:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.channels = len(cfg["data"]["channels"])
        fs = cfg["data"]["expected_fs_hz"]
        order = cfg["signal"]["filter"]["order_parameter"]
        bands = [cfg["signal"]["filter"]["passband_hz"], *cfg["signal"]["filter_bank_hz"]]
        self.filters = [
            butter(order, band, btype="bandpass", fs=fs, output="sos") for band in bands
        ]
        self.reset()

    def reset(self):
        self.states = [np.zeros((len(sos), self.channels, 2)) for sos in self.filters]
        self.samples_processed = 0

    def process(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw = np.asarray(raw, dtype=np.float64)
        if raw.ndim != 2 or raw.shape[0] != self.channels or not np.isfinite(raw).all():
            raise ValueError("Filter input must be finite [configured channels, samples]")
        if not raw.shape[1]:
            return raw.copy(), np.empty((len(self.filters) - 1, self.channels, 0))
        outputs = []
        for i, sos in enumerate(self.filters):
            filtered, self.states[i] = sosfilt(sos, raw, axis=-1, zi=self.states[i])
            outputs.append(filtered)
        self.samples_processed += raw.shape[1]
        return outputs[0], np.stack(outputs[1:])


def quality_statistics(raw_epoch: np.ndarray) -> tuple[float, float]:
    if not np.isfinite(raw_epoch).all():
        return float("inf"), 0.0
    return float(np.ptp(raw_epoch, axis=-1).max()), float(np.std(raw_epoch, axis=-1).min())
