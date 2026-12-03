"""Official ATCNet checkpoints, with the authors' exact BNCI input convention.

No new training or test-driven tuning. Recovered normalization uses session T
only. Published checkpoint evaluation is a reproduction, not a new blind test.
"""

from __future__ import annotations

import json
import threading
from functools import lru_cache

import numpy as np

from neurorun.common import ROOT, file_hash
from neurorun.data.dataset import RecordedRun
from neurorun.data.multisource import BNCI_CHANNELS, bnci_struct, source_config

MODELS = ROOT / "artifacts/models/v3"
REPORTS = ROOT / "reports/v3"
CLASSES = ["Left hand", "Right hand", "Feet", "Tongue"]
ACTIONS = ["left", "right", "jump", "duck"]
UPSTREAM_COMMIT = "65162fb359ea46a2f62c885a9987247ab491ee7a"
MODEL_LOCK = threading.RLock()


def four_config():
    cfg = source_config("bnci")
    cfg["project"]["version"] = "3.0"
    cfg["data"]["source"] = "bnci4"
    cfg["data"]["label_map"] = {f"T{i + 1}": i for i in range(4)}
    # Match upstream load_BCI2a_data: MAT position (not position-1) + [375:1500].
    # Relative to the actual cue this is [-0.496, 4.004) seconds.
    cfg["signal"]["epoch"].update(
        start_seconds=-0.496, end_seconds_exclusive=4.004, expected_samples=1125
    )
    cfg["game"].update(
        actions=4, obstacle_spawn_seconds_initial=5.0, obstacle_travel_seconds_initial=7.0
    )
    return cfg


def read_four(subject: int, run: int, session: str = "E"):
    if run not in range(1, 7):
        raise ValueError("BNCI run must be 1..6")
    blocks, checksum = bnci_struct(subject, session)
    block = blocks[run - 1]
    raw = np.asarray(block["X"], dtype=np.float64)[:, :22].T * 1e-6
    annotations = [
        {"onset": (int(position) - 1) / 250 + 2, "duration": 4.004, "code": f"T{int(label)}"}
        for position, label in zip(
            np.asarray(block["trial"]).ravel(), np.asarray(block["y"]).ravel(), strict=True
        )
    ]
    recording = RecordedRun(
        subject,
        run if session == "T" else run + 100,
        250,
        raw,
        annotations,
        BNCI_CHANNELS,
        checksum,
    )
    return recording, four_config()


def official_epochs(subject: int, session: str):
    """Unfiltered microvolt epochs and labels for offline evaluation only."""
    blocks, checksum = bnci_struct(subject, session)
    xs, ys, ids = [], [], []
    for run, block in enumerate(blocks, 1):
        raw = np.asarray(block["X"], dtype=np.float64)
        for index, (position, label) in enumerate(
            zip(np.asarray(block["trial"]).ravel(), np.asarray(block["y"]).ravel(), strict=True)
        ):
            start, end = int(position) + 375, int(position) + 1500
            epoch = raw[start:end, :22].T
            if epoch.shape != (22, 1125) or not np.isfinite(epoch).all():
                raise ValueError("Unexpected upstream input shape")
            xs.append(epoch)
            ys.append(int(label) - 1)
            ids.append(f"A{subject:02d}{session}R{run}T{index:02d}")
    return np.asarray(xs), np.asarray(ys), ids, checksum


@lru_cache(maxsize=2)
def load_model(subject: int):
    import os

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    try:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass  # TensorFlow has already been initialized by this process.
    from neurorun.vendor.atcnet.models import ATCNet_

    with MODEL_LOCK:
        model = ATCNet_(n_classes=4)
        model.load_weights(str(MODELS / f"atcnet_A{subject:02d}.h5"))

        @tf.function(input_signature=[tf.TensorSpec([None, 1, 22, 1125], tf.float32)])
        def infer(x):
            return model(x, training=False)

        infer(np.zeros((1, 1, 22, 1125), dtype=np.float32))
    return infer


class PretrainedBundle:
    uses_raw_window = True
    n_classes = 4
    source = "bnci4"

    def __init__(self, subject: int):
        if subject not in range(1, 10):
            raise ValueError("ATCNet supports participants A01..A09")
        self.subject = subject
        self.name = f"atcnet_pretrained_A{subject:02d}"
        path = MODELS / f"atcnet_A{subject:02d}.json"
        self.metadata = json.loads(path.read_text(encoding="utf-8"))
        self.hash = file_hash(MODELS / f"atcnet_A{subject:02d}.h5")
        if self.hash != self.metadata["weights_sha256"]:
            raise ValueError("ATCNet checkpoint hash mismatch")
        stats = MODELS / f"atcnet_A{subject:02d}_normalization.npz"
        if file_hash(stats) != self.metadata["normalization_sha256"]:
            raise ValueError("ATCNet normalization hash mismatch")
        with np.load(stats, allow_pickle=False) as values:
            self.mean = values["mean"]
            self.scale = values["scale"]
        self.threshold = self.metadata["threshold"]
        self.infer = load_model(subject)

    def predict_batch(self, microvolt_epochs):
        x = np.asarray(microvolt_epochs, dtype=np.float64)
        if x.ndim != 3 or x.shape[1:] != (22, 1125) or not np.isfinite(x).all():
            raise ValueError("ATCNet requires finite [trials, 22, 1125] microvolt samples")
        x = ((x - self.mean) / self.scale).astype(np.float32)[:, None]
        with MODEL_LOCK:
            return np.concatenate([self.infer(x[i : i + 32]).numpy() for i in range(0, len(x), 32)])

    def predict_raw(self, raw):
        raw = np.asarray(raw, dtype=np.float64)
        if raw.shape != (22, 1125) or not np.isfinite(raw).all():
            return {"quality": "invalid", "reason": "invalid_raw_window", "probabilities": None}
        p = self.predict_batch(raw[None] * 1e6)[0]
        quality = "valid" if np.std(raw, axis=-1).min() > 1e-12 else "invalid"
        label = int(p.argmax())
        return {
            "quality": quality,
            "probabilities": p.tolist(),
            "predicted_class": label,
            "imagery": CLASSES[label],
            "action": ACTIONS[label],
            "checkpoint_origin": "official published ATCNet weights",
        }
