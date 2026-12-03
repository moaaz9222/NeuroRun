"""Short actual optimizer/resume/serialization test; no session E is read."""

import json

import numpy as np

from neurorun.common import ROOT
from neurorun.models.fusion import (
    FusionNormalizer,
    build_model,
    predict,
    read_epochs,
    save_json,
    tensorflow_runtime,
    train_loop,
    weights_digest,
)

output = ROOT / "tmp/fusion_optimizer_check_compact"
if (output / "progress.json").exists():
    raise RuntimeError("Use a new directory for this one-time training check")
x, y, _, _, _ = read_epochs(ROOT / "data/raw/bnci2014_001", 1, "T")
features = FusionNormalizer().fit(x[:12]).transform(x[:16])
train = {name: values[:12] for name, values in features.items()}
validation = {name: values[12:] for name, values in features.items()}
model = build_model(seed=123)
initial = weights_digest(model)
model, progress = train_loop(
    model, train, y[:12], "fusion", 2, output, 123, validation=(validation, y[12:16]), batch_size=4
)
assert initial != weights_digest(model)
p = predict(model, validation, "fusion")
restored = tensorflow_runtime().keras.models.load_model(output / progress["checkpoint"])
np.testing.assert_allclose(p, predict(restored, validation, "fusion"), atol=1e-6)
model, progress = train_loop(
    build_model(seed=123),
    train,
    y[:12],
    "fusion",
    3,
    output,
    123,
    validation=(validation, y[12:16]),
    batch_size=4,
)
assert progress["epoch"] == 3 and len(progress["history"]) == 3
tf = tensorflow_runtime()
result = {
    "optimizer_changed_parameters": True,
    "serialized_prediction_parity": True,
    "resume_preserved_completed_epochs": True,
    "session_E_accessed": False,
    "parameters": model.count_params(),
    "gpu": str(tf.config.list_physical_devices("GPU")),
    "epoch_seconds": [row["seconds"] for row in progress["history"]],
}
save_json(ROOT / "reports/fusion/optimizer_check.json", result)
print(json.dumps(result, indent=2))
