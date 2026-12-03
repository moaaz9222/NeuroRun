"""Verify an entire frozen cohort before any E-session evaluation or deployment."""

import json
from pathlib import Path

from neurorun.models import neurocross as nc
from neurorun.models import neurocross_training as training
from neurorun.models.fusion import sha256


def verify_release(release):
    release = Path(release).resolve()
    freeze = json.loads((release / "freeze.json").read_text())
    selection = json.loads((release / "selection.json").read_text())
    if sha256(release / "selection.json") != freeze["selection_sha256"]:
        raise ValueError("Frozen selection changed")
    if sha256(release.parent / "provenance.json") != freeze["provenance_sha256"]:
        raise ValueError("Frozen provenance changed")
    provenance = json.loads((release.parent / "provenance.json").read_text())
    for name, path in {"model": nc.__file__, "training": training.__file__}.items():
        if sha256(path) != provenance["code_sha256"][name]:
            raise ValueError("Scientific implementation differs from frozen training code")
    expected = {(subject, seed) for subject in range(1, 10) for seed in selection["seeds"]}
    entries = freeze["models"]
    if len(entries) != len(expected) or {(r["subject"], r["seed"]) for r in entries} != expected:
        raise ValueError("The complete nine-participant, three-seed cohort must be frozen")
    for row in entries:
        folder = (release / row["directory"]).resolve()
        if not folder.is_relative_to(release):
            raise ValueError("Invalid artifact path")
        for name, expected_hash in [
            (row["weights"], row["weights_sha256"]),
            ("normalization.npz", row["normalization_sha256"]),
        ]:
            path = (folder / name).resolve()
            if not path.is_relative_to(release) or sha256(path) != expected_hash:
                raise ValueError("Frozen artifact hash mismatch")
        if not row["training_completed"] or row["pretrained_weights"]:
            raise ValueError("Expected completed training from random initialization")
    return freeze, selection
