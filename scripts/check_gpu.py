"""Verify an actual GPU computation before allowing the training run."""

import json
import time

from neurorun.common import ROOT
from neurorun.models.fusion import save_json, tensorflow_runtime

tf = tensorflow_runtime()
gpus = tf.config.list_physical_devices("GPU")
if not gpus:
    raise RuntimeError("No TensorFlow GPU: refusing silent CPU training")
started = time.perf_counter()
with tf.device("/GPU:0"):
    x = tf.random.normal((512, 512))
    y = tf.matmul(x, x)
    value = float(tf.reduce_sum(y).numpy())
if "GPU" not in y.device:
    raise RuntimeError("Computation fell back to CPU")
result = {
    "tensorflow": tf.__version__,
    "gpu": [tf.config.experimental.get_device_details(g) for g in gpus],
    "matrix_device": y.device,
    "matrix_sum": value,
    "check_seconds": time.perf_counter() - started,
    "build_info": tf.sysconfig.get_build_info(),
}
save_json(ROOT / "reports/fusion/gpu_check.json", result)
print(json.dumps(result, indent=2), flush=True)
