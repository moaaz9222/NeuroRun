"""NeuroWaveFusion: project-designed temporal + DWT classifier, trained from scratch.

This module is also embedded verbatim in the self-contained Colab notebook.
It deliberately has no imports from neurorun, no upstream checkpoints, and no
session-E access during normalization, epoch selection, or final T refitting.
The architecture uses established EEG convolution and wavelet techniques;
it is an engineering design, not a claim of a new research architecture.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pywt
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

ARCHITECTURE = "NeuroWaveFusion-v2"
CLASSES = ["Left hand", "Right hand", "Feet", "Tongue"]
ACTIONS = ["left", "right", "jump", "duck"]
VARIANTS = ("temporal", "wavelet", "fusion")
WAVELET = "db4"
LEVEL = 5
BINS = 8
SOURCE = "bnci_fusion"
THRESHOLD = 0.4


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            value.update(chunk)
    return value.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_epochs(data_dir, subject, session):
    """All 288 trials, original 22 EEG channels; no EOG or artifact-based exclusions.

    Same 1125-sample timing as the ATCNet reproduction, so replay adapters agree.
    Labels and run groups are available only to offline training/evaluation.
    """
    if subject not in range(1, 10) or session not in ("T", "E"):
        raise ValueError("Expected participant 1..9 and session T/E")
    path = Path(data_dir) / f"A{subject:02d}{session}.mat"
    blocks = loadmat(path, simplify_cells=True)["data"]
    blocks = [block for block in blocks if np.asarray(block["trial"]).size]
    xs, ys, groups, ids = [], [], [], []
    if len(blocks) != 6:
        raise ValueError("Expected six imagery runs")
    for run, block in enumerate(blocks, 1):
        if int(block["fs"]) != 250:
            raise ValueError("Expected original 250 Hz signal")
        signal = np.asarray(block["X"], dtype=np.float64)
        for index, (position, label) in enumerate(
            zip(np.asarray(block["trial"]).ravel(), np.asarray(block["y"]).ravel(), strict=True)
        ):
            start = int(position) + 375
            epoch = signal[start : start + 1125, :22].T
            if epoch.shape != (22, 1125) or not np.isfinite(epoch).all():
                raise ValueError("Invalid input epoch")
            xs.append(epoch)
            ys.append(int(label) - 1)
            groups.append(run)
            ids.append(f"A{subject:02d}{session}R{run}T{index:02d}")
    x, y, groups = np.asarray(xs, dtype=np.float32), np.asarray(ys), np.asarray(groups)
    if len(y) != 288 or not np.array_equal(np.bincount(y, minlength=4), [72] * 4):
        raise ValueError("Expected all 288 balanced four-class trials")
    return x, y, groups, ids, sha256(path)


def development_split(groups):
    """Fixed run-wise split: T runs 1..5 train; T run 6 selects epochs."""
    groups = np.asarray(groups)
    if set(groups) != set(range(1, 7)):
        raise ValueError("Development split requires six T runs")
    train = np.flatnonzero(groups != 6)
    validation = np.flatnonzero(groups == 6)
    return train, validation


def check_epochs(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[1:] != (22, 1125) or len(x) == 0:
        raise ValueError("Expected nonempty [trials,22,1125] microvolt EEG")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite EEG")
    return x


def wavelet_features(normalized_epochs):
    """Log DWT energy in eight coefficient-time bins, order A5,D5,D4,D3,D2,D1.

    Coefficient bins correspond to approximate time intervals. Periodization
    uses only samples inside the available window, never future EEG samples.
    """
    x = check_epochs(normalized_epochs)
    coefficients = pywt.wavedec(x, WAVELET, mode="periodization", level=LEVEL, axis=-1)
    bands = []
    for coefficients_in_band in coefficients:
        intervals = np.array_split(coefficients_in_band, BINS, axis=-1)
        energy = [np.log(np.mean(interval**2, axis=-1) + 1e-8) for interval in intervals]
        bands.append(np.stack(energy, axis=1))
    return np.stack(bands, axis=1).astype(np.float32)  # [N,6,8,22]


def prepare_epochs(epochs):
    """Fixed common-average reference + 4..40 Hz filter inside each available window.

    Zero-phase filtering uses the complete past window, not samples beyond it.
    It is applied identically in training, evaluation, and replay; no fitted
    parameters or labels enter this transformation.
    """
    x = check_epochs(epochs).astype(np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    sos = butter(4, (4, 40), btype="bandpass", fs=250, output="sos")
    return sosfiltfilt(sos, x, axis=-1).astype(np.float32)


class FusionNormalizer:
    def fit(self, train_epochs):
        x = prepare_epochs(train_epochs)
        self.raw_mean = x.mean(axis=(0, 2), dtype=np.float64)[:, None]
        self.raw_scale = np.maximum(x.std(axis=(0, 2), dtype=np.float64)[:, None], 1e-6)
        features = wavelet_features(((x - self.raw_mean) / self.raw_scale).astype(np.float32))
        self.wavelet_mean = features.mean(axis=0, dtype=np.float64)
        self.wavelet_scale = np.maximum(features.std(axis=0, dtype=np.float64), 1e-6)
        return self

    def transform(self, epochs):
        x = prepare_epochs(epochs)
        temporal = ((x - self.raw_mean) / self.raw_scale).astype(np.float32)
        features = wavelet_features(temporal)
        return {
            "temporal": temporal[..., None],
            "wavelet": ((features - self.wavelet_mean) / self.wavelet_scale).astype(np.float32),
        }

    def save(self, path):
        np.savez_compressed(
            path,
            raw_mean=self.raw_mean,
            raw_scale=self.raw_scale,
            wavelet_mean=self.wavelet_mean,
            wavelet_scale=self.wavelet_scale,
        )

    @classmethod
    def load(cls, path):
        result = cls()
        shapes = {
            "raw_mean": (22, 1),
            "raw_scale": (22, 1),
            "wavelet_mean": (6, 8, 22),
            "wavelet_scale": (6, 8, 22),
        }
        with np.load(path, allow_pickle=False) as values:
            for name, shape in shapes.items():
                value = values[name]
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError("Invalid normalization artifact")
                if name.endswith("scale") and (value <= 0).any():
                    raise ValueError("Nonpositive normalization scale")
                setattr(result, name, value)
        return result


def tensorflow_runtime():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    try:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    return tf


def build_model(variant="fusion", seed=42):
    """Build random-initialized standard Keras layers; never loads pretrained weights."""
    if variant not in VARIANTS:
        raise ValueError("Unknown model variant")
    tf = tensorflow_runtime()
    tf.keras.utils.set_random_seed(seed)
    layer = tf.keras.layers
    regularizer = tf.keras.regularizers.l2(1e-3)
    inputs, branches = {}, []
    if variant in ("temporal", "fusion"):
        temporal = layer.Input((22, 1125, 1), name="temporal")
        inputs["temporal"] = temporal
        x = layer.GaussianNoise(0.05)(temporal)
        x = layer.Conv2D(8, (1, 64), padding="same", use_bias=False)(x)
        x = layer.BatchNormalization(momentum=0.9)(x)
        x = layer.DepthwiseConv2D(
            (22, 1),
            depth_multiplier=2,
            use_bias=False,
            depthwise_constraint=tf.keras.constraints.max_norm(1.0),
        )(x)
        x = layer.BatchNormalization(momentum=0.9)(x)
        x = layer.Activation("elu")(x)
        x = layer.AveragePooling2D((1, 8))(x)
        x = layer.Dropout(0.5)(x)
        x = layer.SeparableConv2D(16, (1, 16), padding="same", use_bias=False)(x)
        x = layer.BatchNormalization(momentum=0.9)(x)
        x = layer.Activation("elu")(x)
        x = layer.AveragePooling2D((1, 4))(x)
        x = layer.Flatten()(x)
        x = layer.Dense(16, activation="elu", kernel_regularizer=regularizer)(x)
        branches.append(layer.Dropout(0.5)(x))
    if variant in ("wavelet", "fusion"):
        wavelet = layer.Input((6, 8, 22), name="wavelet")
        inputs["wavelet"] = wavelet
        x = layer.Conv2D(8, (3, 3), padding="same", use_bias=False)(wavelet)
        x = layer.BatchNormalization(momentum=0.9)(x)
        x = layer.Activation("elu")(x)
        x = layer.AveragePooling2D((1, 2))(x)
        x = layer.Flatten()(x)
        x = layer.Dense(16, activation="elu", kernel_regularizer=regularizer)(x)
        branches.append(layer.Dropout(0.5)(x))
    x = layer.Concatenate()(branches) if len(branches) == 2 else branches[0]
    x = layer.Dense(16, activation="elu", kernel_regularizer=regularizer)(x)
    x = layer.Dropout(0.3)(x)
    output = layer.Dense(4, activation="softmax", name="imagery")(x)
    model = tf.keras.Model(inputs, output, name=f"NeuroWaveFusion_{variant}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
        jit_compile=False,
    )
    return model


def model_inputs(features, variant):
    names = ("temporal", "wavelet") if variant == "fusion" else (variant,)
    return {name: features[name] for name in names}


def weights_digest(model):
    value = hashlib.sha256()
    for weight in model.get_weights():
        value.update(np.asarray(weight).tobytes())
    return value.hexdigest()


def predict(model, features, variant, batch_size=32):
    selected = model_inputs(features, variant)
    n = len(next(iter(selected.values())))
    return np.concatenate(
        [
            model(
                {name: x[i : i + batch_size] for name, x in selected.items()}, training=False
            ).numpy()
            for i in range(0, n, batch_size)
        ]
    )


def train_loop(
    model,
    features,
    labels,
    variant,
    epochs,
    output,
    seed,
    validation=None,
    patience=35,
    batch_size=32,
    resume=True,
    learning_rates=None,
):
    """Mini-batch training without tf.data thread pools; checkpoint each completed epoch.

    Full .keras checkpoints retain optimizer state. Restarting resumes completed
    epochs, but exact dropout RNG continuation across devices is not guaranteed.
    Validation, when present, is T run 6 only. Final refit has no E validation.
    """
    tf = tensorflow_runtime()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    progress_path = output / "progress.json"
    last_path = output / "last.keras"
    selected = model_inputs(features, variant)
    progress = {
        "epoch": 0,
        "best_epoch": 1,
        "best_ba": -1.0,
        "best_loss": 1e9,
        "stale": 0,
        "lr_stale": 0,
        "lr_best_loss": 1e9,
        "history": [],
        "initial_weights_sha256": weights_digest(model),
    }
    if resume and progress_path.exists():
        progress = json.loads(progress_path.read_text())
        last_path = output / progress.get("checkpoint", "last.keras")
        if not last_path.exists():
            raise ValueError("Progress exists without its optimizer checkpoint")
        if weights_digest(model) != progress["initial_weights_sha256"]:
            raise ValueError("Resume random initialization differs from original experiment")
        model = tf.keras.models.load_model(last_path)
    started = time.perf_counter()
    for epoch in range(progress["epoch"], epochs):
        if validation is not None and progress["stale"] >= patience:
            break
        epoch_started = time.perf_counter()
        if learning_rates is not None:
            model.optimizer.learning_rate.assign(learning_rates[epoch])
        order = np.random.default_rng(seed + epoch).permutation(len(labels))
        model.reset_metrics()
        for offset in range(0, len(order), batch_size):
            indices = order[offset : offset + batch_size]
            metrics = model.train_on_batch(
                {name: x[indices] for name, x in selected.items()},
                labels[indices],
                return_dict=True,
            )
        row = {
            "epoch": epoch + 1,
            "loss": float(metrics["loss"]),
            "accuracy": float(metrics["accuracy"]),
            "learning_rate": float(model.optimizer.learning_rate.numpy()),
        }
        if validation is not None:
            val_features, val_labels = validation
            p = predict(model, val_features, variant)
            ba = float(balanced_accuracy_score(val_labels, p.argmax(axis=1)))
            loss = float(-np.log(np.maximum(p[np.arange(len(p)), val_labels], 1e-8)).mean())
            row.update(val_balanced_accuracy=ba, val_loss=loss)
            if ba > progress["best_ba"] + 1e-8 or (
                abs(ba - progress["best_ba"]) <= 1e-8 and loss < progress["best_loss"]
            ):
                progress.update(best_ba=ba, best_loss=loss, best_epoch=epoch + 1, stale=0)
                model.save_weights(output / "best.weights.h5")
            else:
                progress["stale"] += 1
            if loss < progress["lr_best_loss"] - 1e-4:
                progress.update(lr_best_loss=loss, lr_stale=0)
            else:
                progress["lr_stale"] += 1
            if progress["lr_stale"] >= 12:
                model.optimizer.learning_rate.assign(max(row["learning_rate"] * 0.5, 1e-5))
                progress["lr_stale"] = 0
        row["seconds"] = time.perf_counter() - epoch_started
        progress["history"].append(row)
        progress["epoch"] = epoch + 1
        temporary = output / "epoch.tmp.keras"
        model.save(temporary)
        checkpoint_name = f"epoch-{epoch + 1:04d}.keras"
        temporary.replace(output / checkpoint_name)
        progress["checkpoint"] = checkpoint_name
        save_json(progress_path, progress)
        # Retain the current and preceding checkpoints. The atomic JSON pointer
        # always names a complete model, even if power is lost between writes.
        obsolete = output / f"epoch-{epoch - 1:04d}.keras"
        if obsolete.exists():
            obsolete.unlink()
        with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(progress["history"][0]))
            writer.writeheader()
            writer.writerows(progress["history"])
        if epoch < 5 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            val_text = f"; T validation BA={row['val_balanced_accuracy']:.1%}" if validation else ""
            print(
                f"{variant} epoch {epoch + 1}/{epochs}; loss={row['loss']:.4f}"
                f"{val_text}; {row['seconds']:.2f}s",
                flush=True,
            )
    progress["this_invocation_seconds"] = time.perf_counter() - started
    save_json(progress_path, progress)
    return model, progress


def train_subject(data_dir, output_dir, subject, variant="fusion", epochs=200, seed=42):
    """T-only selection, then fresh random initialization and all-T refit."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    prefix = f"fusion_A{subject:02d}_{variant}"
    metadata_path = output / f"{prefix}.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata["epochs_max"] != epochs or metadata["seed"] != seed:
            raise ValueError("Completed model has different training settings")
        return metadata
    if (output / "bnci_fusion_evaluation.json").exists():
        raise ValueError("This experiment has already evaluated E; do not retune it")
    x, y, groups, _, checksum = read_epochs(data_dir, subject, "T")
    train, validation = development_split(groups)
    work = output / "training" / prefix
    work.mkdir(parents=True, exist_ok=True)
    protocol = {
        "architecture": ARCHITECTURE,
        "variant": variant,
        "subject": subject,
        "epochs_max": epochs,
        "seed": seed,
        "training_session": "T",
        "train_runs": [1, 2, 3, 4, 5],
        "validation_runs": [6],
        "normalization_selection_trials": len(train),
        "input_sha256": checksum,
        "code_sha256": sha256(__file__),
        "wavelet": WAVELET,
        "level": LEVEL,
        "bins": BINS,
        "threshold": THRESHOLD,
        "preprocessing": "Window-local CAR + fixed 4th-order 4..40 Hz SOS bandpass",
        "pretrained_weights": False,
        "refit": "Fresh initialization, all 288 T trials, T-selected epoch count",
    }
    protocol_path = work / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Existing experiment protocol differs; use a new output directory")
    save_json(protocol_path, protocol)
    normalizer = FusionNormalizer().fit(x[train])
    selection_features = normalizer.transform(x)
    train_features = {name: value[train] for name, value in selection_features.items()}
    val_features = {name: value[validation] for name, value in selection_features.items()}
    model = build_model(variant, seed + subject)
    _, selection = train_loop(
        model,
        train_features,
        y[train],
        variant,
        epochs,
        work / "selection",
        seed + subject,
        validation=(val_features, y[validation]),
    )
    selected_epochs = int(selection["best_epoch"])
    tensorflow_runtime().keras.backend.clear_session()
    # Refit scaler and model only after the epoch count is frozen from T validation.
    normalizer = FusionNormalizer().fit(x)
    final_features = normalizer.transform(x)
    model = build_model(variant, seed + subject)
    if weights_digest(model) != selection["initial_weights_sha256"]:
        raise ValueError("Refit initialization differs from the declared random seed")
    # Reuse the learning-rate schedule selected on T (without validation during refit).
    model, final = train_loop(
        model,
        final_features,
        y,
        variant,
        selected_epochs,
        work / "refit",
        seed + subject,
        learning_rates=[row["learning_rate"] for row in selection["history"][:selected_epochs]],
    )
    weights_path = output / f"{prefix}.weights.h5"
    stats_path = output / f"{prefix}_normalization.npz"
    model.save_weights(weights_path)
    normalizer.save(stats_path)
    tf = tensorflow_runtime()
    metadata = {
        **protocol,
        "source": SOURCE,
        "n_classes": 4,
        "name": prefix,
        "candidate": {"kind": "NeuroWaveFusion", "classifier": "from_scratch"},
        "classes": CLASSES,
        "actions": ACTIONS,
        "validation": {
            "balanced_accuracy": selection["best_ba"],
            "trials": 48,
            "run": 6,
            "epoch": selected_epochs,
        },
        "selected_epochs": selected_epochs,
        "refit_trials": len(y),
        "initial_weights_sha256": final["initial_weights_sha256"],
        "final_parameter_sha256": weights_digest(model),
        "weights_sha256": sha256(weights_path),
        "normalization_sha256": sha256(stats_path),
        "parameter_count": model.count_params(),
        "tensorflow_version": tf.__version__,
        "device": [device.name for device in tf.config.list_physical_devices()],
        "normalization_session": "T",
        "training_completed": True,
        "evaluation_status": "Trained from random initialization; E not yet evaluated",
        "architecture_note": "Project-designed combination of established techniques; "
        "research novelty not established",
        "threshold_origin": "fixed 40% demo operating point; not calibrated",
    }
    save_json(metadata_path, metadata)
    tensorflow_runtime().keras.backend.clear_session()
    print(
        f"A{subject:02d} {variant}: trained from scratch; selected {selected_epochs} epochs",
        flush=True,
    )
    return metadata


def freeze_registry(output_dir, subjects, variants):
    """Freeze every requested trained bundle before any E evaluation."""
    output = Path(output_dir)
    bundles = []
    for subject in subjects:
        for variant in variants:
            prefix = f"fusion_A{subject:02d}_{variant}"
            metadata = json.loads((output / f"{prefix}.json").read_text())
            for suffix, key in [
                (".weights.h5", "weights_sha256"),
                ("_normalization.npz", "normalization_sha256"),
            ]:
                if sha256(output / f"{prefix}{suffix}") != metadata[key]:
                    raise ValueError("Trained artifact hash mismatch")
            bundles.append(metadata)
    registry = {
        "source": SOURCE,
        "architecture": ARCHITECTURE,
        "subjects": list(subjects),
        "variants": list(variants),
        "bundles": bundles,
        "protocol": "All T training and selection completed before this E evaluation",
    }
    path = output / "bnci_fusion_registry.json"
    if path.exists() and json.loads(path.read_text()) != registry:
        raise ValueError("Frozen registry differs; create a separate experiment")
    save_json(path, registry)
    return registry


def evaluate_frozen(data_dir, output_dir):
    """Evaluate all frozen bundles. Prior published E results are already known."""
    output = Path(output_dir)
    destination = output / "bnci_fusion_evaluation.json"
    if destination.exists():
        return json.loads(destination.read_text())
    registry_path = output / "bnci_fusion_registry.json"
    registry = json.loads(registry_path.read_text())
    results, predictions = [], []
    for metadata in registry["bundles"]:
        subject, variant, prefix = metadata["subject"], metadata["variant"], metadata["name"]
        for suffix, key in [
            (".weights.h5", "weights_sha256"),
            ("_normalization.npz", "normalization_sha256"),
        ]:
            if sha256(output / f"{prefix}{suffix}") != metadata[key]:
                raise ValueError("Frozen model changed after registry creation")
        x, y, _, ids, checksum = read_epochs(data_dir, subject, "E")
        normalizer = FusionNormalizer.load(output / f"{prefix}_normalization.npz")
        model = build_model(variant, metadata["seed"] + subject)
        model.load_weights(output / f"{prefix}.weights.h5")
        p = predict(model, normalizer.transform(x), variant)
        labels = p.argmax(axis=1)
        accepted = p.max(axis=1) >= metadata["threshold"]
        row = {
            "subject": subject,
            "variant": variant,
            "candidate": metadata["candidate"],
            "trials": len(y),
            "accuracy": float(accuracy_score(y, labels)),
            "balanced_accuracy": float(balanced_accuracy_score(y, labels)),
            "macro_f1": float(f1_score(y, labels, average="macro")),
            "confusion_matrix": confusion_matrix(y, labels, labels=range(4)).tolist(),
            "coverage": float(accepted.mean()),
            "accepted_accuracy": float(accuracy_score(y[accepted], labels[accepted]))
            if accepted.any()
            else None,
            "validation_ba": metadata["validation"]["balanced_accuracy"],
            "weights_sha256": metadata["weights_sha256"],
            "source_sha256": checksum,
        }
        results.append(row)
        predictions.extend(
            {
                "subject": subject,
                "variant": variant,
                "trial_id": trial,
                "true_class": int(label),
                "predicted_class": int(predicted),
                "probabilities": probability.tolist(),
            }
            for trial, label, predicted, probability in zip(ids, y, labels, p, strict=True)
        )
        print(f"A{subject:02d} {variant}: E BA={row['balanced_accuracy']:.2%}", flush=True)
        tensorflow_runtime().keras.backend.clear_session()
    by_variant = {}
    for variant in registry["variants"]:
        rows = [row for row in results if row["variant"] == variant]
        by_variant[variant] = {
            "mean_balanced_accuracy": float(np.mean([row["balanced_accuracy"] for row in rows])),
            "median_balanced_accuracy": float(
                np.median([row["balanced_accuracy"] for row in rows])
            ),
            "participants": len(rows),
            "trials": sum(row["trials"] for row in rows),
            "per_subject": rows,
        }
    main_variant = "fusion" if "fusion" in by_variant else registry["variants"][0]
    report = {
        "source": SOURCE,
        "n_classes": 4,
        "classes": CLASSES,
        "actions": ACTIONS,
        "architecture": ARCHITECTURE,
        "main_variant": main_variant,
        **by_variant[main_variant],
        "by_variant": by_variant,
        "predictions": predictions,
        "registry_sha256": sha256(registry_path),
        "evaluation_status": "FROM-SCRATCH TRAINING; SEPARATE SESSION E EVALUATION",
        "evaluation_note": "Random initialization; all epoch selection and normalization "
        "used session T only. Session E benchmark results were previously observed "
        "for other models: this is a retrospective study, not a new blind benchmark. "
        "One participant is a pilot, not a nine-participant result.",
    }
    save_json(destination, report)
    return report
