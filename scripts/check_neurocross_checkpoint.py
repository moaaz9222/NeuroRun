"""Read and validate an interrupted checkpoint on CPU before GPU recovery."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

from neurorun.common import ROOT
from neurorun.models.fusion import save_json, sha256, tensorflow_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", type=Path, default=ROOT / "artifacts/experiments/neurocross_mi/run_v1"
    )
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    state = json.loads((experiment / "job_status.json").read_text(encoding="utf-8"))
    directory = (experiment / state["current_job"]).resolve()
    if not directory.is_relative_to(experiment):
        raise ValueError("Job path escapes the experiment")
    progress = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
    prefix = (directory / progress["checkpoint"]).resolve()
    weights = (directory / progress["best_weights"]).resolve()
    if not prefix.is_relative_to(directory) or not weights.is_relative_to(directory):
        raise ValueError("Checkpoint path escapes its job")
    files = [Path(str(prefix) + suffix) for suffix in (".index", ".data-00000-of-00001")]
    files += [weights, directory / "normalization.npz"]
    if any(not path.is_file() or path.stat().st_size == 0 for path in files):
        raise ValueError("A committed checkpoint artifact is missing or empty")

    # The checkpoint reader returns host arrays. Use the verified WSL runtime's
    # normal GPU visibility; forcing CUDA_VISIBLE_DEVICES=-1 aborts enumeration here.
    print("Loading verified TensorFlow runtime for host checkpoint reads.", flush=True)
    tf = tensorflow_runtime()
    print(f"Opening committed checkpoint: {progress['checkpoint']}", flush=True)
    reader = tf.train.load_checkpoint(str(prefix))
    tensor_names = reader.get_variable_to_shape_map()
    print(f"Checkpoint index contains {len(tensor_names)} tensors.", flush=True)
    iterations = []
    for name in tensor_names:
        value = np.asarray(reader.get_tensor(name))
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise ValueError(f"Nonfinite checkpoint tensor: {name}")
        if "/_iterations/" in name or "/iterations/" in name:
            iterations.append(int(value))
    if iterations != [progress["optimizer_iterations"]]:
        raise ValueError("Optimizer iterations differ from committed progress")

    print(
        "Checkpoint tensors and optimizer counter passed; opening selected HDF5 weights.",
        flush=True,
    )
    weight_datasets = []
    with h5py.File(weights, "r") as stream:

        def inspect(name, value):
            if isinstance(value, h5py.Dataset):
                tensor = np.asarray(value[()])
                if np.issubdtype(tensor.dtype, np.number) and not np.isfinite(tensor).all():
                    raise ValueError(f"Nonfinite selected weight: {name}")
                weight_datasets.append(name)

        stream.visititems(inspect)
    if not weight_datasets:
        raise ValueError("Selected weights contain no tensor datasets")
    with np.load(directory / "normalization.npz", allow_pickle=False) as normalizer:
        expected_shapes = {
            "mean": (1, 22, 1),
            "scale": (1, 22, 1),
            "band_mean": (1, 22, 1, 5),
            "band_scale": (1, 22, 1, 5),
        }
        if set(normalizer.files) != set(expected_shapes):
            raise ValueError("Unexpected normalization keys")
        for name, shape in expected_shapes.items():
            value = normalizer[name]
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid normalization tensor: {name}")
            if "scale" in name and not (value > 0).all():
                raise ValueError(f"Nonpositive normalization scale: {name}")

    output = {
        "status": "passed",
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "job": state["current_job"],
        "epoch": progress["epoch"],
        "optimizer_iterations": progress["optimizer_iterations"],
        "checkpoint": progress["checkpoint"],
        "checkpoint_tensors_read": len(tensor_names),
        "selected_weight_datasets_read": len(weight_datasets),
        "E_read": False,
        "files": [
            {"path": str(path.relative_to(directory)), "sha256": sha256(path)} for path in files
        ],
    }
    save_json(ROOT / "reports/neurocross_mi/checkpoint_verification.json", output)
    print(
        f"Checkpoint passed: epoch {output['epoch']}, optimizer iterations "
        f"{output['optimizer_iterations']}, {len(tensor_names)} tensors read on CPU."
    )


if __name__ == "__main__":
    main()
