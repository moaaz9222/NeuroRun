"""Documented fixed-order features for ablation and inference."""

from __future__ import annotations

import numpy as np
import pywt
from scipy.signal import welch


def wavelet_analysis(epoch: np.ndarray, cfg: dict) -> dict:
    settings = cfg["signal"]["wavelet"]
    coeffs = [
        pywt.wavedec(
            channel, settings["family"], mode=settings["boundary_mode"], level=settings["level"]
        )
        for channel in epoch
    ]
    reconstructed = np.stack(
        [
            pywt.waverec(c, settings["family"], mode=settings["boundary_mode"])[: epoch.shape[-1]]
            for c in coeffs
        ]
    )
    error = float(np.linalg.norm(epoch - reconstructed) / max(np.linalg.norm(epoch), 1e-20))
    wavelet = pywt.Wavelet(settings["family"])
    return {
        "coefficients": coeffs,
        "reconstructed": reconstructed,
        "relative_reconstruction_error": error,
        "lowpass_taps": wavelet.dec_lo,
        "highpass_taps": wavelet.dec_hi,
        "energies": np.array([[np.sum(c * c) for c in channel] for channel in coeffs]),
    }


def feature_names(kind: str, cfg: dict) -> list[str]:
    channels = cfg["data"]["channels"]
    if kind == "bandpower":
        return [f"{ch}_{band}_log_power" for ch in channels for band in ("mu8_12", "beta12_30")]
    if kind == "dwt":
        return [
            f"{ch}_{level}_{stat}"
            for ch in channels
            for level in cfg["signal"]["wavelet"]["coefficient_order"]
            for stat in cfg["signal"]["wavelet"]["features"]
        ]
    if kind == "filterbank":
        return [
            f"{ch}_{lo}_{hi}_log_variance"
            for lo, hi in cfg["signal"]["filter_bank_hz"]
            for ch in channels
        ]
    raise ValueError(f"Unsupported feature kind: {kind}")


def extract_features(epoch: np.ndarray, bank: np.ndarray, cfg: dict) -> dict[str, np.ndarray]:
    fs = cfg["data"]["expected_fs_hz"]
    epsilon = cfg["signal"]["wavelet"]["energy_epsilon"]
    frequency, density = welch(epoch, fs=fs, nperseg=min(256, epoch.shape[-1]), axis=-1)
    powers = []
    for channel in density:
        for lo, hi in ((8, 12), (12, 30)):
            mask = (frequency >= lo) & (frequency < hi)
            power = np.sum(channel[mask]) * (frequency[1] - frequency[0])
            powers.append(np.log(power + epsilon))
    analysis = wavelet_analysis(epoch, cfg)
    wavelet_features = []
    for channel in analysis["coefficients"]:
        energies = [np.sum(c * c) for c in channel]
        total = sum(energies)
        for coeff, energy in zip(channel, energies, strict=True):
            p = coeff * coeff / (energy + epsilon)
            entropy = -np.sum(p[p > 0] * np.log(p[p > 0]))
            wavelet_features.extend(
                [np.log(energy + epsilon), energy / (total + epsilon), np.std(coeff), entropy]
            )
    return {
        "bandpower": np.asarray(powers, dtype=np.float64),
        "dwt": np.asarray(wavelet_features, dtype=np.float64),
        "filterbank": np.log(np.var(bank, axis=-1).ravel() + epsilon),
    }
