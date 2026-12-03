"""Resumable, trial-aware training and metrics for NeuroRun-MI experiments."""

import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

from neurorun.models.fusion import save_json, sha256, tensorflow_runtime, weights_digest
from neurorun.models.neurocross import probabilities, selected_inputs


def metrics(y, p):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=np.float64)
    if p.shape != (len(y), 4) or not len(y) or not np.isfinite(p).all():
        raise ValueError("Invalid probability matrix")
    if np.any(p < 0) or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Probabilities must be nonnegative and normalized")
    p = p / p.sum(axis=1, keepdims=True)
    pred, truth = p.argmax(axis=1), np.eye(4)[y]
    cm = confusion_matrix(y, pred, labels=np.arange(4))
    tp, support = cm.diagonal(), cm.sum(axis=1)
    fp, fn = cm.sum(axis=0) - tp, support - tp
    tn = len(y) - tp - fp - fn
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, labels=range(4), zero_division=0
    )
    ece = 0.0
    confidence = p.max(axis=1)
    bins = np.minimum((confidence * 10).astype(int), 9)
    for b in range(10):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs((pred[mask] == y[mask]).mean() - confidence[mask].mean())
    return {
        "trials": len(y),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "f1_weighted": float(f1_score(y, pred, average="weighted")),
        "kappa": float(cohen_kappa_score(y, pred)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "log_loss": float(log_loss(y, p, labels=range(4))),
        "brier_multiclass_sum": float(np.mean(np.sum((p - truth) ** 2, axis=1))),
        "ece_10_bins": float(ece),
        "roc_auc_ovr_macro": float(roc_auc_score(truth, p, average="macro"))
        if np.all(support > 0)
        else None,
        "average_precision_ovr_macro": float(average_precision_score(truth, p, average="macro"))
        if np.all(support > 0)
        else None,
        "confusion_matrix": cm.tolist(),
        "per_class": [
            {
                "class": c,
                "support": int(support[c]),
                "precision": float(precision[c]),
                "recall": float(recall[c]),
                "f1": float(f1[c]),
                "specificity": float(tn[c] / max(tn[c] + fp[c], 1)),
                "tp": int(tp[c]),
                "fp": int(fp[c]),
                "fn": int(fn[c]),
                "tn": int(tn[c]),
            }
            for c in range(4)
        ],
    }


def trial_probabilities(model, features, labels, parent_ids):
    p = probabilities(model, features)
    unique = list(dict.fromkeys(parent_ids))
    grouped = {key: [] for key in unique}
    for index, key in enumerate(parent_ids):
        grouped[key].append(index)
    ys, ps = [], []
    for key, indices in grouped.items():
        if len(set(np.asarray(labels)[indices])) != 1:
            raise ValueError("A trial has conflicting labels")
        ys.append(int(labels[indices[0]]))
        ps.append(p[indices].mean(axis=0))
    return np.asarray(ys), np.asarray(ps), unique


def expanded_views(x, y, ids, subjects, samples):
    if samples == 1000:
        return x, y, list(ids), subjects
    if samples != 500:
        raise ValueError("Unsupported crop length")
    starts = (0, 125, 250, 375, 500)
    return (
        np.concatenate([x[..., start : start + 500] for start in starts]),
        np.tile(y, 5),
        list(ids) * 5,
        np.tile(subjects, 5),
    )


def epoch_indices(labels, subjects, parent_ids, seed):
    """One sampled view per original trial; interleave participant/class groups."""
    rng = np.random.default_rng(seed)
    parents = {}
    for index, key in enumerate(parent_ids):
        parents.setdefault(key, []).append(index)
    indices = np.asarray([rng.choice(values) for values in parents.values()])
    groups = {}
    for i in indices:
        groups.setdefault((int(subjects[i]), int(labels[i])), []).append(int(i))
    ordered = [list(rng.permutation(v)) for v in groups.values()]
    result = []
    for level in range(max(map(len, ordered))):
        for j in rng.permutation(len(ordered)):
            if level < len(ordered[j]):
                result.append(ordered[j][level])
    return np.asarray(result)


def augment(features, rng, enabled):
    if not enabled:
        return features
    n = len(next(iter(features.values())))
    gain = rng.uniform(0.9, 1.1, (n, 1, 1, 1)).astype(np.float32)
    keep = (rng.random((n, 1, 22, 1)) > 0.025).astype(np.float32)
    result = {k: (v * gain * keep).astype(np.float32) for k, v in features.items()}
    if "temporal" in result:
        result["temporal"] += rng.normal(0, 0.015, result["temporal"].shape).astype(np.float32)
    return result


def learning_rate(epoch, duration, peak):
    warmup = min(5, max(1, duration // 10))
    if epoch < warmup:
        return peak * (epoch + 1) / warmup
    phase = (epoch - warmup) / max(duration - warmup - 1, 1)
    return peak * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * phase)))


def supervised_contrastive(embeddings, labels, parents, temperature=0.1):
    tf = tensorflow_runtime()
    z = tf.math.l2_normalize(embeddings, axis=1)
    logits = tf.matmul(z, z, transpose_b=True) / temperature
    n = tf.shape(labels)[0]
    diagonal = tf.eye(n, dtype=tf.bool)
    logits = tf.where(diagonal, tf.constant(-1e9, logits.dtype), logits)
    log_prob = tf.nn.log_softmax(logits, axis=1)
    positive = tf.logical_and(
        tf.equal(labels[:, None], labels[None, :]), tf.not_equal(parents[:, None], parents[None, :])
    )
    counts = tf.reduce_sum(tf.cast(positive, tf.float32), axis=1)
    losses = -tf.reduce_sum(tf.where(positive, log_prob, 0.0), axis=1) / tf.maximum(counts, 1.0)
    valid = tf.cast(counts > 0, tf.float32)
    return tf.reduce_sum(losses * valid) / tf.maximum(tf.reduce_sum(valid), 1.0)


def fit(model, features, labels, parent_ids, subjects, output, config, seed, validation=None):
    """Optimizer checkpoints commit atomically before progress advances.

    NumPy augmentation and batch order replay exactly by epoch seed. TensorFlow
    dropout generator restoration is framework-dependent; bitwise replay is not claimed.
    """
    tf = tensorflow_runtime()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    features = selected_inputs(model, features)
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=config["learning_rate"], weight_decay=1e-4, global_clipnorm=1.0
    )
    optimizer.build(model.trainable_variables)
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer)
    manager = tf.train.CheckpointManager(checkpoint, str(output / "resume"), max_to_keep=2)
    progress_path = output / "progress.json"
    progress = {
        "epoch": 0,
        "best_epoch": 0,
        "best_ba": -1.0,
        "best_loss": 1e9,
        "stale": 0,
        "history": [],
        "initial_sha256": weights_digest(model),
        "resume_limit": "Dropout continuation may differ across framework/device versions",
    }
    if progress_path.exists():
        previous = json.loads(progress_path.read_text())
        if previous["initial_sha256"] != progress["initial_sha256"]:
            raise ValueError("Initialization changed; use a new experiment directory")
        progress = previous
        checkpoint.restore(str(output / progress["checkpoint"])).assert_existing_objects_matched()
    aux, contrast, consistency = [config.get(k, 0.0) for k in ("aux", "contrast", "consistency")]
    double_view = contrast > 0 or consistency > 0

    @tf.function(reduce_retracing=True)
    def step(batch, second, y, parents):
        with tf.GradientTape() as tape:
            result = model(batch, training=True)
            loss = tf.reduce_mean(
                tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=result["logits"])
            )
            if double_view:
                other = model(second, training=True)
                loss = 0.5 * (
                    loss
                    + tf.reduce_mean(
                        tf.nn.sparse_softmax_cross_entropy_with_logits(
                            labels=y, logits=other["logits"]
                        )
                    )
                )
                if contrast:
                    loss += contrast * supervised_contrastive(
                        tf.concat([result["embedding"], other["embedding"]], axis=0),
                        tf.concat([y, y], 0),
                        tf.concat([parents, parents], 0),
                    )
                if consistency:
                    lp, lq = tf.nn.log_softmax(result["logits"]), tf.nn.log_softmax(other["logits"])
                    loss += (
                        consistency
                        * 0.5
                        * tf.reduce_mean(
                            tf.reduce_sum((tf.exp(lp) - tf.exp(lq)) * (lp - lq), axis=1)
                        )
                    )
            if aux:
                supervised_views = [result, other] if double_view else [result]
                for view in supervised_views:
                    for key in ("aux_temporal", "aux_spectral"):
                        if key in view:
                            loss += (
                                aux
                                / len(supervised_views)
                                * tf.reduce_mean(
                                    tf.nn.sparse_softmax_cross_entropy_with_logits(
                                        labels=y, logits=view[key]
                                    )
                                )
                            )
            if model.losses:
                loss += tf.add_n(model.losses)
        gradients = tape.gradient(loss, model.trainable_variables)
        pairs = [
            (g, v)
            for g, v in zip(gradients, model.trainable_variables, strict=True)
            if g is not None
        ]
        tf.debugging.assert_all_finite(loss, "Nonfinite training loss")
        for g, _ in pairs:
            tf.debugging.assert_all_finite(g, "Nonfinite gradient")
        optimizer.apply_gradients(pairs)
        correct = tf.reduce_mean(
            tf.cast(tf.equal(tf.argmax(result["logits"], 1, output_type=tf.int32), y), tf.float32)
        )
        return loss, correct

    unique = {key: i for i, key in enumerate(dict.fromkeys(parent_ids))}
    numeric_parents = np.asarray([unique[key] for key in parent_ids], dtype=np.int32)
    labels = np.asarray(labels, dtype=np.int32)
    for epoch in range(progress["epoch"], config["epochs"]):
        if validation and progress["stale"] >= config["patience"]:
            break
        started = time.perf_counter()
        lr = learning_rate(
            epoch, config.get("schedule_epochs", config["epochs"]), config["learning_rate"]
        )
        optimizer.learning_rate.assign(lr)
        order = epoch_indices(labels, subjects, parent_ids, seed + epoch)
        rng = np.random.default_rng(seed * 100003 + epoch)
        losses, correct, counts = [], [], []
        for start in range(0, len(order), config["batch_size"]):
            indices = order[start : start + config["batch_size"]]
            batch = {k: v[indices] for k, v in features.items()}
            first = augment(batch, rng, config.get("augmentation", False))
            second = augment(batch, rng, True) if double_view else first
            loss, accuracy = step(first, second, labels[indices], numeric_parents[indices])
            losses.append(float(loss))
            correct.append(float(accuracy))
            counts.append(len(indices))
        row = {
            "epoch": epoch + 1,
            "loss": float(np.average(losses, weights=counts)),
            "accuracy": float(np.average(correct, weights=counts)),
            "learning_rate": lr,
        }
        if validation:
            ys, p, _ = trial_probabilities(model, validation[0], validation[1], validation[2])
            ba = float(balanced_accuracy_score(ys, p.argmax(axis=1)))
            ce = float(log_loss(ys, p, labels=range(4)))
            row.update(val_balanced_accuracy=ba, val_loss=ce)
            better = ba > progress["best_ba"] + 1e-8 or (
                abs(ba - progress["best_ba"]) < 1e-8 and ce < progress["best_loss"]
            )
        else:
            ba, ce, better = 0.0, row["loss"], True
        if better:
            best_name = f"best-{epoch + 1:04d}.weights.h5"
            temporary = output / "best.tmp.weights.h5"
            model.save_weights(temporary)
            temporary.replace(output / best_name)
            old_best = progress.get("best_weights")
            progress.update(
                best_ba=ba, best_loss=ce, best_epoch=epoch + 1, stale=0, best_weights=best_name
            )
        else:
            old_best = None
            progress["stale"] += 1
        saved = manager.save(checkpoint_number=epoch + 1)
        progress["checkpoint"] = str(Path(saved).relative_to(output))
        row["seconds"] = time.perf_counter() - started
        progress["history"].append(row)
        progress["epoch"] = epoch + 1
        progress["optimizer_iterations"] = int(optimizer.iterations.numpy())
        save_json(progress_path, progress)
        if old_best and old_best != progress["best_weights"]:
            (output / old_best).unlink(missing_ok=True)
        if epoch < 3 or (epoch + 1) % 10 == 0 or better:
            validation_text = f"val={row['val_balanced_accuracy']:.1%}" if validation else "refit"
            print(
                f"{output.name} epoch={epoch + 1} loss={row['loss']:.4f} "
                f"train={row['accuracy']:.1%} {validation_text} "
                f"seconds={row['seconds']:.2f}",
                flush=True,
            )
    model.load_weights(output / progress["best_weights"])
    progress["best_weights_sha256"] = sha256(output / progress["best_weights"])
    save_json(progress_path, progress)
    return model, progress
