"""Train the project-designed four-class network from random initialization."""

import argparse
import json
import time
from pathlib import Path

from neurorun.common import ROOT
from neurorun.models.fusion import (
    VARIANTS,
    evaluate_frozen,
    freeze_registry,
    save_json,
    tensorflow_runtime,
    train_subject,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+", type=int, default=list(range(1, 10)))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=["fusion"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/bnci2014_001")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/models/fusion_v2")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.subjects)) != len(args.subjects):
        parser.error("Positive epoch count and unique participants required")
    tf = tensorflow_runtime()
    devices = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow {tf.__version__}; GPU: {devices}", flush=True)
    if args.require_gpu and not devices:
        raise RuntimeError("GPU required but unavailable; refusing silent CPU fallback")
    args.output.mkdir(parents=True, exist_ok=True)
    status = {
        "state": "training",
        "subjects": args.subjects,
        "variants": args.variants,
        "epochs_max": args.epochs,
        "completed": [],
        "device": str(devices),
    }
    started = time.perf_counter()
    save_json(args.output / "job_status.json", status)
    try:
        for subject in args.subjects:
            for variant in args.variants:
                status.update(current_subject=subject, current_variant=variant)
                save_json(args.output / "job_status.json", status)
                metadata = train_subject(
                    args.data_dir,
                    args.output,
                    subject,
                    variant,
                    args.epochs,
                    args.seed,
                )
                status["completed"].append(
                    {
                        "subject": subject,
                        "variant": variant,
                        "selected_epochs": metadata["selected_epochs"],
                        "validation_ba": metadata["validation"]["balanced_accuracy"],
                    }
                )
                save_json(args.output / "job_status.json", status)
        freeze_registry(args.output, args.subjects, args.variants)
        if args.evaluate:
            status["state"] = "evaluating"
            save_json(args.output / "job_status.json", status)
            report = evaluate_frozen(args.data_dir, args.output)
            status["evaluation_ba"] = report["mean_balanced_accuracy"]
        status.update(state="complete", seconds=time.perf_counter() - started)
    except BaseException as error:
        status.update(state="interrupted", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save_json(args.output / "job_status.json", status)
    print(json.dumps(status, indent=2), flush=True)


if __name__ == "__main__":
    main()
