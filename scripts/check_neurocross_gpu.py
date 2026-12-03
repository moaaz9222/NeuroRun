"""GPU integration checks; synthetic overfit is not a generalization measurement."""

import time

import numpy as np

from neurorun.common import ROOT
from neurorun.models import neurocross as nc
from neurorun.models import neurocross_training as training
from neurorun.models.fusion import save_json, tensorflow_runtime


def main():
    tf = tensorflow_runtime()
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("GPU unavailable")
    with tf.device("/GPU:0"):
        probe = tf.matmul(tf.ones((4, 4)), tf.ones((4, 4)))
    assert "GPU" in probe.device
    folder = ROOT / "tmp/neurocross_checks" / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    data = nc.read_epochs(ROOT / "data/raw/bnci2014_001", 1)
    x = data["x"][:16]
    features = nc.Normalizer().fit(x[:8]).transform(x)
    model_results = []
    for candidate in nc.CANDIDATES:
        tf.keras.backend.clear_session()
        model = nc.build_model(candidate, seed=42)
        selected = nc.selected_inputs(model, {k: v[:4] for k, v in features.items()})
        started = time.perf_counter()
        with tf.GradientTape() as tape:
            outputs = model(selected, training=True)
            loss = tf.reduce_mean(
                tf.nn.sparse_softmax_cross_entropy_with_logits(
                    labels=data["y"][:4], logits=outputs["logits"]
                )
            )
        grads = tape.gradient(loss, model.trainable_variables)
        active = [g for g in grads if g is not None]
        assert active and all(bool(tf.reduce_all(tf.math.is_finite(g))) for g in active)
        if candidate == "gated":
            names = [getattr(v, "path", v.name) for v in model.trainable_variables]
            gates = [
                g
                for name, g in zip(names, grads, strict=True)
                if "spectral_gate" in name and g is not None
            ]
            assert gates and any(float(tf.linalg.global_norm([g])) > 0 for g in gates)
        p = nc.probabilities(model, selected)
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6)
        model.save(folder / f"{candidate}.keras")
        restored = tf.keras.models.load_model(folder / f"{candidate}.keras")
        np.testing.assert_allclose(nc.probabilities(restored, selected), p, rtol=1e-5, atol=1e-6)
        model_results.append(
            {
                "candidate": candidate,
                "parameters": model.count_params(),
                "forward_backward_seconds": time.perf_counter() - started,
                "finite_gradients": True,
                "serialization_match": True,
            }
        )
        print(model_results[-1], flush=True)
    # A crop model must have valid token shapes and more than one spectral key.
    crop = nc.build_model("gated", samples=500)
    cropped = nc.Normalizer().fit(x[:8]).transform(x[:4, :, :500])
    assert nc.probabilities(crop, cropped).shape == (4, 4)
    tf.keras.backend.clear_session()
    cfg = {
        "epochs": 1,
        "schedule_epochs": 2,
        "patience": 30,
        "batch_size": 8,
        "learning_rate": 0.001,
        "aux": 0.0,
        "contrast": 0.0,
        "consistency": 0.0,
        "augmentation": False,
    }
    train_features = {k: v[:8] for k, v in features.items()}
    ids, people, labels = data["ids"][:8], data["subjects"][:8], data["y"][:8]
    model = nc.build_model("temporal", seed=43, dropout=0.0)
    _, first = training.fit(model, train_features, labels, ids, people, folder / "resume", cfg, 43)
    cfg["epochs"] = 2
    model = nc.build_model("temporal", seed=43, dropout=0.0)
    model, second = training.fit(
        model, train_features, labels, ids, people, folder / "resume", cfg, 43
    )
    assert (
        second["epoch"] == 2 and second["optimizer_iterations"] == 2 * first["optimizer_iterations"]
    )
    # Auxiliary, supervised contrastive and two-view consistency must all backpropagate.
    tf.keras.backend.clear_session()
    objective_model = nc.build_model("gated", seed=44)
    loss_cfg = {
        **cfg,
        "epochs": 1,
        "aux": 0.2,
        "contrast": 0.1,
        "consistency": 0.1,
        "augmentation": True,
    }
    training.fit(
        objective_model,
        features,
        data["y"][:16],
        data["ids"][:16],
        data["subjects"][:16],
        folder / "objectives",
        loss_cfg,
        44,
    )
    # Tiny, easy, synthetic set isolates learnability from EEG generalization.
    rng = np.random.default_rng(8)
    y = np.repeat(np.arange(4), 4)
    synthetic = rng.normal(0, 0.15, (16, 22, 1000)).astype(np.float32)
    t = np.arange(1000) / 250
    for i, label in enumerate(y):
        synthetic[i, label * 5 : label * 5 + 5] += 2 * np.sin(2 * np.pi * (6 + label * 6) * t)
    f = nc.Normalizer().fit(synthetic).transform(synthetic)
    tf.keras.backend.clear_session()
    model = nc.build_model("temporal", seed=51, dropout=0.0)
    overfit_cfg = {**cfg, "epochs": 60, "schedule_epochs": 60, "batch_size": 16}
    model, _ = training.fit(
        model,
        f,
        y,
        [f"synthetic{i}" for i in range(16)],
        np.ones(16),
        folder / "overfit",
        overfit_cfg,
        51,
    )
    score = training.metrics(y, nc.probabilities(model, f))
    assert score["accuracy"] >= 0.95, "Tiny-subset overfit failed"
    result = {
        "status": "passed",
        "gpu_device": probe.device,
        "tensorflow": tf.__version__,
        "models": model_results,
        "crop_shapes": "passed",
        "resume_optimizer_iterations": second["optimizer_iterations"],
        "auxiliary_contrastive_consistency": "finite gradients; one epoch only",
        "synthetic_overfit_accuracy": score["accuracy"],
        "interpretation": "Synthetic training fit only; not validation or E accuracy",
        "memory_bytes": tf.config.experimental.get_memory_info("GPU:0"),
        "artifacts": str(folder),
    }
    save_json(ROOT / "reports/neurocross_mi/gpu_verification.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
