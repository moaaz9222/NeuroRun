"""NeuroRun-MI: temporal/spectral attention experiments, initialized from scratch.

Design references and hypotheses: docs/NEUROCROSS_MI_PLAN.md. No upstream weights.
TensorFlow is imported lazily so data-integrity checks do not require a GPU.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

from neurorun.models.fusion import save_json, sha256, tensorflow_runtime

ARCHITECTURE = "NeuroRun-MI-v1"
CLASSES = ["Left hand", "Right hand", "Feet", "Tongue"]
CANDIDATES = ("cnn", "temporal", "spectral", "concat", "cross", "gated")
BANDS = ((4, 8), (8, 13), (13, 20), (20, 30), (30, 40))
FS = 250
SAMPLES = 1000


def check_epochs(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[1] != 22 or x.shape[2] not in (500, 1000) or not len(x):
        raise ValueError("Expected nonempty [N,22,500 or 1000] microvolt EEG")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite EEG")
    return x


def cue_sample(matlab_trial):
    """MATLAB trial is one-based fixation onset; the imagery cue follows 2 s later."""
    return int(matlab_trial) - 1 + 2 * FS


def read_epochs(data_dir, subject, session="T"):
    if subject not in range(1, 10) or session not in ("T", "E"):
        raise ValueError("Expected subject 1..9 and session T/E")
    path = Path(data_dir) / f"A{subject:02d}{session}.mat"
    blocks = [b for b in loadmat(path, simplify_cells=True)["data"] if np.asarray(b["trial"]).size]
    if len(blocks) != 6:
        raise ValueError("Expected six imagery runs")
    xs, ys, runs, ids, flags = [], [], [], [], []
    for run, block in enumerate(blocks, 1):
        if int(block["fs"]) != FS:
            raise ValueError("Expected 250 Hz")
        signal = np.asarray(block["X"])
        starts, labels = np.asarray(block["trial"]).ravel(), np.asarray(block["y"]).ravel()
        artifacts = np.asarray(block.get("artifacts", np.zeros(len(labels)))).ravel()
        if len(starts) != 48 or len(artifacts) != len(labels):
            raise ValueError("Invalid run metadata")
        for trial, (start, label) in enumerate(zip(starts, labels, strict=True)):
            cue = cue_sample(start)
            epoch = signal[cue : cue + SAMPLES, :22].T
            if epoch.shape != (22, SAMPLES):
                raise ValueError("Truncated epoch")
            xs.append(epoch)
            ys.append(int(label) - 1)
            runs.append(run)
            ids.append(f"A{subject:02d}{session}R{run}T{trial:02d}")
            flags.append(int(artifacts[trial]))
    x, y, runs = check_epochs(xs), np.asarray(ys), np.asarray(runs)
    for run in range(1, 7):
        if not np.array_equal(np.bincount(y[runs == run], minlength=4), [12] * 4):
            raise ValueError("Expected 12 trials per class in each run")
    return {
        "x": x,
        "y": y,
        "runs": runs,
        "ids": ids,
        "subjects": np.full(len(y), subject),
        "artifact_flags": np.asarray(flags),
        "source_sha256": sha256(path),
        "session": session,
    }


def load_development(data_dir, subjects):
    """Literal T access; a caller cannot substitute E as a development session."""
    parts = [read_epochs(data_dir, s, "T") for s in subjects]
    result = {
        k: np.concatenate([p[k] for p in parts])
        for k in ("x", "y", "runs", "subjects", "artifact_flags")
    }
    result["ids"] = sum([p["ids"] for p in parts], [])
    result["sources"] = {str(s): p["source_sha256"] for s, p in zip(subjects, parts, strict=True)}
    return result


def split_run(data, heldout):
    if heldout not in range(1, 7) or set(data["runs"]) != set(range(1, 7)):
        raise ValueError("Expected all six runs and a valid held-out run")
    return np.flatnonzero(data["runs"] != heldout), np.flatnonzero(data["runs"] == heldout)


def filter_bank(x):
    """Fixed order-4 SOS, zero-phase, odd reflection, padlen=27, within each epoch."""
    x = check_epochs(x).astype(np.float64)
    return np.stack(
        [
            sosfiltfilt(
                butter(4, band, fs=FS, btype="bandpass", output="sos"),
                x,
                axis=-1,
                padtype="odd",
                padlen=27,
            )
            for band in BANDS
        ],
        axis=-1,
    ).astype(np.float32)


class Normalizer:
    """Training-only channel statistics; spectral statistics are also band-specific."""

    def fit(self, epochs):
        x = check_epochs(epochs)
        self.mean = x.mean(axis=(0, 2), dtype=np.float64)[None, :, None]
        self.scale = np.maximum(x.std(axis=(0, 2), dtype=np.float64), 1e-6)[None, :, None]
        band = filter_bank(x)
        self.band_mean = band.mean(axis=(0, 2), dtype=np.float64)[None, :, None, :]
        self.band_scale = np.maximum(band.std(axis=(0, 2), dtype=np.float64), 1e-6)[
            None, :, None, :
        ]
        return self

    def transform(self, epochs, spectral=True):
        x = check_epochs(epochs)
        output = {
            "temporal": ((x - self.mean) / self.scale)
            .transpose(0, 2, 1)[..., None]
            .astype(np.float32)
        }
        if spectral:
            output["spectral"] = (
                ((filter_bank(x) - self.band_mean) / self.band_scale)
                .transpose(0, 2, 1, 3)
                .astype(np.float32)
            )
        return output

    def save(self, path):
        np.savez_compressed(
            path, **{k: getattr(self, k) for k in ("mean", "scale", "band_mean", "band_scale")}
        )

    @classmethod
    def load(cls, path):
        obj = cls()
        with np.load(path, allow_pickle=False) as values:
            for name, shape in {
                "mean": (1, 22, 1),
                "scale": (1, 22, 1),
                "band_mean": (1, 22, 1, 5),
                "band_scale": (1, 22, 1, 5),
            }.items():
                value = values[name]
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError("Invalid normalization artifact")
                if "scale" in name and np.any(value <= 0):
                    raise ValueError("Nonpositive normalization scale")
                setattr(obj, name, value)
        return obj


@lru_cache(maxsize=1)
def custom_layers():
    tf = tensorflow_runtime()

    @tf.keras.utils.register_keras_serializable(package="NeuroRunMI")
    class LocalLogVariance(tf.keras.layers.Layer):
        def __init__(self, window=125, stride=62, **kwargs):
            super().__init__(**kwargs)
            self.window, self.stride = window, stride

        def call(self, x):
            framed = tf.signal.frame(x, self.window, self.stride, axis=1)
            return tf.math.log(tf.clip_by_value(tf.math.reduce_variance(framed, axis=2), 1e-6, 1e6))

        def compute_output_shape(self, shape):
            return (shape[0], 1 + (shape[1] - self.window) // self.stride, *shape[2:])

        def get_config(self):
            return {**super().get_config(), "window": self.window, "stride": self.stride}

    @tf.keras.utils.register_keras_serializable(package="NeuroRunMI")
    class TokenPosition(tf.keras.layers.Layer):
        def __init__(self, times, bands=1, **kwargs):
            super().__init__(**kwargs)
            self.times, self.bands = list(times), bands

        def build(self, shape):
            width = int(shape[-1])
            phase = (
                np.asarray(self.times)[:, None]
                * 8
                / (10000 ** (2 * (np.arange(width) // 2) / width))
            )
            values = np.where(np.arange(width) % 2, np.cos(phase), np.sin(phase)).astype(np.float32)
            self.position = tf.constant(
                values[None] if self.bands == 1 else values[None, :, None, :]
            )
            if self.bands > 1:
                self.band_embedding = self.add_weight(
                    name="band_embedding", shape=(self.bands, width), initializer="glorot_uniform"
                )
            super().build(shape)

        def call(self, x):
            x = x + self.position
            return x if self.bands == 1 else x + self.band_embedding[None, None]

        def get_config(self):
            return {**super().get_config(), "times": self.times, "bands": self.bands}

    return LocalLogVariance, TokenPosition


def build_model(
    candidate="gated", seed=42, samples=1000, width=48, dropout=0.3, dilations=(1, 2, 4)
):
    if candidate not in CANDIDATES or samples not in (500, 1000) or width % 2:
        raise ValueError("Invalid architecture configuration")
    tf = tensorflow_runtime()
    tf.keras.utils.set_random_seed(seed)
    L = tf.keras.layers
    LocalLogVariance, TokenPosition = custom_layers()
    inputs, outputs = {}, {}
    temporal = spectral = None
    nt = samples // 8 // 4
    if candidate != "spectral":
        inputs["temporal"] = L.Input((samples, 22, 1), name="temporal")
        branches = [
            L.Conv2D(8, (k, 1), padding="same", use_bias=False, name=f"temporal_kernel_{k}")(
                inputs["temporal"]
            )
            for k in (16, 32, 64)
        ]
        x = L.Concatenate()(branches)
        x = L.BatchNormalization(momentum=0.9)(x)
        x = L.DepthwiseConv2D(
            (1, 22),
            depth_multiplier=2,
            use_bias=False,
            depthwise_constraint=tf.keras.constraints.max_norm(1.0, axis=(0, 1)),
        )(x)
        x = L.Activation("elu")(L.BatchNormalization(momentum=0.9)(x))
        x = L.Dropout(dropout)(L.AveragePooling2D((8, 1))(x))
        x = L.SeparableConv2D(width, (16, 1), padding="same", use_bias=False)(x)
        x = L.Activation("elu")(L.BatchNormalization(momentum=0.9)(x))
        x = L.Dropout(dropout)(L.AveragePooling2D((4, 1))(x))
        temporal = L.Reshape((nt, width))(x)
        temporal = TokenPosition(((np.arange(nt) * 32 + 15.5) / FS).tolist(), name="time_position")(
            temporal
        )
        if candidate != "cnn":
            z = L.LayerNormalization()(temporal)
            z = L.MultiHeadAttention(
                num_heads=2, key_dim=width // 2, dropout=dropout, name="self_attention"
            )(z, z)
            temporal = L.Add()([temporal, L.Dropout(dropout)(z)])
        outputs["aux_temporal"] = L.Dense(4, name="aux_temporal")(
            L.GlobalAveragePooling1D()(temporal)
        )

    if candidate not in ("cnn", "temporal"):
        inputs["spectral"] = L.Input((samples, 22, 5), name="spectral")
        z = L.DepthwiseConv2D(
            (1, 22),
            depth_multiplier=4,
            use_bias=False,
            depthwise_constraint=tf.keras.constraints.max_norm(1.0, axis=(0, 1)),
            name="band_spatial_filters",
        )(inputs["spectral"])
        z = L.Reshape((samples, 5, 4))(z)
        z = LocalLogVariance(name="local_band_log_variance")(z)
        ns = 1 + (samples - 125) // 62
        band_summary = L.GlobalAveragePooling1D()(L.Reshape((ns, 20))(z))
        outputs["aux_spectral"] = L.Dense(4, name="aux_spectral")(band_summary)
        z = L.Dense(width, activation="elu")(z)
        z = TokenPosition(
            ((np.arange(ns) * 62 + 62) / FS).tolist(), bands=5, name="spectral_position"
        )(z)
        spectral = L.Reshape((ns * 5, width), name="spectral_tokens")(z)

    if candidate == "spectral":
        representation = L.Dense(width, activation="elu")(band_summary)
    else:
        fused = temporal
        if candidate == "concat":
            repeated = L.RepeatVector(nt)(L.GlobalAveragePooling1D()(spectral))
            fused = L.Dense(width)(L.Concatenate()([temporal, repeated]))
        elif candidate in ("cross", "gated"):
            query, memory = L.LayerNormalization()(temporal), L.LayerNormalization()(spectral)
            update = L.MultiHeadAttention(
                num_heads=2, key_dim=width // 2, dropout=dropout, name="cross_attention"
            )(query, memory, memory)
            update = L.Dropout(dropout)(update)
            if candidate == "gated":
                gate = L.Dense(
                    width,
                    activation="sigmoid",
                    bias_initializer=tf.keras.initializers.Constant(-1.0),
                    name="spectral_gate",
                )(L.Concatenate()([temporal, update]))
                update = L.Multiply()([gate, update])
            fused = L.Add()([temporal, update])
        for dilation in dilations:
            residual = fused
            for index in range(2):
                fused = L.Conv1D(
                    width,
                    3,
                    dilation_rate=dilation,
                    padding="causal",
                    kernel_initializer="he_uniform",
                    name=f"tcn_d{dilation}_{index}",
                )(fused)
                fused = L.Activation("elu")(L.BatchNormalization(momentum=0.9)(fused))
                fused = L.Dropout(dropout)(fused)
            fused = L.Activation("elu")(L.Add()([residual, fused]))
        representation = L.GlobalAveragePooling1D()(fused)
    outputs["embedding"] = L.Dense(32, name="projection")(representation)
    outputs["logits"] = L.Dense(4, name="logits")(L.Dropout(dropout)(representation))
    return tf.keras.Model(inputs, outputs, name=f"NeuroRun_MI_{candidate}")


def selected_inputs(model, features):
    names = {tensor.name.split(":")[0] for tensor in model.inputs}
    return {k: features[k] for k in names}


def probabilities(model, features, batch_size=32):
    tf = tensorflow_runtime()
    features = selected_inputs(model, features)
    n = len(next(iter(features.values())))
    return np.concatenate(
        [
            tf.nn.softmax(
                model({k: v[i : i + batch_size] for k, v in features.items()}, training=False)[
                    "logits"
                ]
            ).numpy()
            for i in range(0, n, batch_size)
        ]
    )


def write_model_card(path, config, model):
    save_json(
        path,
        {
            "architecture": ARCHITECTURE,
            "config": config,
            "parameters": model.count_params(),
            "classes": CLASSES,
            "pretrained_weights": False,
            "input_units": "microvolts",
            "epoch": "[cue, cue+4s); MATLAB trial - 1 + 500 samples",
            "spectral_filter": "Within-epoch zero-phase SOS order=4; odd padlen=27",
            "bands_hz": BANDS,
            "tcn_receptive_field_tokens": 29,
            "interpretation": "Offline retrospective recorded EEG; no headset validation",
        },
    )
