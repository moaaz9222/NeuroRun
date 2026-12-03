"""Configuration, serialization and provenance shared by all entry points."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def digest(value) -> str:
    encoded = json.dumps(value, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(type(item).__name__)

    path.write_text(
        json.dumps(value, indent=2, default=convert, allow_nan=False) + "\n", encoding="utf-8"
    )


def load_config(path: str | Path = "configs/full.yaml") -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if set(cfg["data"]["runs"]) != {4, 8, 12}:
        raise ValueError("Only imagery runs 4/8/12 are supported")
    if cfg["data"]["label_map"] != {"T1": 0, "T2": 1}:
        raise ValueError("Imagery label map must be T1=left(0), T2=right(1)")
    epoch = cfg["signal"]["epoch"]
    n = round(
        (epoch["end_seconds_exclusive"] - epoch["start_seconds"]) * cfg["data"]["expected_fs_hz"]
    )
    if n != epoch["expected_samples"]:
        raise ValueError("Epoch duration and sample count disagree")
    dev = set(cfg["split"]["personal"]["development_runs"])
    test = set(cfg["split"]["personal"]["test_runs"])
    if dev & test:
        raise ValueError("Personal development/test runs overlap")
    if dev != {4, 8} or test != {12}:
        raise ValueError("This release requires development runs 4/8 and test run 12")
    wavelet = cfg["signal"]["wavelet"]
    expected_order = [f"A{wavelet['level']}", *[f"D{i}" for i in range(wavelet["level"], 0, -1)]]
    if wavelet["coefficient_order"] != expected_order:
        raise ValueError("Wavelet level and coefficient order disagree")
    if wavelet["features"] != [
        "log_energy",
        "relative_energy",
        "standard_deviation",
        "energy_entropy",
    ]:
        raise ValueError("This release supports only its documented four DWT statistics")
    cross = cfg["split"]["cross_subject_extension"]
    groups = [set(cross[k]) for k in ("train_subjects", "validation_subjects", "test_subjects")]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Cross-subject partitions overlap")
    return cfg


def input_contract(cfg: dict) -> dict:
    return {
        "fs": cfg["data"]["expected_fs_hz"],
        "channels": cfg["data"]["channels"],
        "signal": cfg["signal"],
        "labels": cfg["data"]["label_map"],
    }
