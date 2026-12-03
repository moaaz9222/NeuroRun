"""NeuroRun-MI: T-only screening, pooled adaptation, confirmation and frozen refit."""

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np

from neurorun.common import ROOT
from neurorun.models import neurocross as nc
from neurorun.models import neurocross_training as training
from neurorun.models.fusion import save_json, sha256, tensorflow_runtime


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def immutable_json(path, value):
    # JSON represents tuples as arrays; normalize before comparing a resumed run.
    value = json.loads(json.dumps(value, allow_nan=False))
    if path.exists() and read_json(path) != value:
        raise ValueError(f"Immutable experiment inputs changed: {path}; use a new directory")
    if not path.exists():
        save_json(path, value)


def rank(records):
    groups = {}
    for row in records:
        groups.setdefault((row["candidate"], row["recipe"]), []).append(row)
    ranking = []
    for (candidate, recipe), rows in groups.items():
        people = sorted({r["subject"] for r in rows})
        person_ba = [
            np.mean([r["metrics"]["balanced_accuracy"] for r in rows if r["subject"] == s])
            for s in people
        ]
        person_f1 = [
            np.mean([r["metrics"]["f1_macro"] for r in rows if r["subject"] == s]) for s in people
        ]
        ranking.append(
            {
                "candidate": candidate,
                "recipe": recipe,
                "participants": people,
                "jobs": len(rows),
                "mean_participant_ba": float(np.mean(person_ba)),
                "mean_participant_f1": float(np.mean(person_f1)),
                "parameters": rows[0]["parameters"],
                "per_participant_ba": dict(
                    zip(map(str, people), map(float, person_ba), strict=True)
                ),
            }
        )
    return sorted(
        ranking,
        key=lambda r: (-r["mean_participant_ba"], -r["mean_participant_f1"], r["parameters"]),
    )


class Experiment:
    def __init__(self, args):
        self.args, self.root = args, args.output.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.tf = tensorflow_runtime()
        devices = self.tf.config.list_physical_devices("GPU")
        if args.require_gpu and not devices:
            raise RuntimeError("GPU required; CPU fallback is disabled")
        with self.tf.device("/GPU:0" if devices else "/CPU:0"):
            probe = self.tf.matmul(self.tf.ones((32, 32)), self.tf.ones((32, 32)))
        if args.require_gpu and "GPU" not in probe.device:
            raise RuntimeError("Actual GPU execution probe failed")
        self.protocol = read_json(ROOT / "configs/neurocross_mi/protocol.json")
        self.data = nc.load_development(args.data_dir, list(range(1, 10)))
        self.runtime = {
            "tensorflow": self.tf.__version__,
            "device": probe.device,
            "gpu": [self.tf.config.experimental.get_device_details(d) for d in devices],
            "build": self.tf.sysconfig.get_build_info(),
        }
        self.provenance = {
            "protocol": self.protocol,
            "T_sources": self.data["sources"],
            "runtime": self.runtime,
            "code_sha256": {
                "model": sha256(nc.__file__),
                "training": sha256(training.__file__),
                "runner": sha256(__file__),
            },
            "weights_origin": "random initialization; no external weights",
        }
        immutable_json(self.root / "provenance.json", self.provenance)
        self.status = {
            "state": "running",
            "stage": args.stage,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pid": os.getpid(),
            "completed_jobs_this_invocation": 0,
            "E_read": False,
        }
        save_json(self.root / "job_status.json", self.status)

    def prepare(self, indices, normalizer, samples):
        d = self.data
        x, y, ids, people = training.expanded_views(
            d["x"][indices],
            d["y"][indices],
            [d["ids"][i] for i in indices],
            d["subjects"][indices],
            samples,
        )
        return normalizer.transform(x), y, ids, people

    def config(self, recipe, shared=False, epochs=None):
        cfg = dict(self.protocol["training"])
        if recipe == "pooled" and not shared:
            cfg.update(self.protocol["adaptation"])
        if recipe == "augmented":
            cfg["augmentation"] = True
        if recipe == "auxiliary":
            cfg["aux"] = 0.2
        if recipe == "contrastive":
            cfg.update(augmentation=True, contrast=0.1)
        if recipe == "consistent":
            cfg.update(augmentation=True, consistency=0.1)
        if epochs is not None:
            cfg["epochs"] = epochs
        return cfg

    def run_job(self, candidate, recipe, subject, heldout, seed):
        shared = subject == 0
        if shared and recipe != "pooled":
            raise ValueError("Shared model requires pooled recipe")
        key = (
            Path("jobs")
            / candidate
            / recipe
            / f"seed{seed}"
            / f"run{heldout}"
            / ("shared" if shared else f"A{subject:02d}")
        )
        out = self.root / key
        out.mkdir(parents=True, exist_ok=True)
        result_path = out / "result.json"
        if result_path.exists():
            saved = read_json(result_path)
            if (
                sha256(out / saved["weights"]) != saved["weights_sha256"]
                or sha256(out / "normalization.npz") != saved["normalization_sha256"]
            ):
                raise ValueError("Completed artifact hash mismatch")
            return saved
        pooled_source = None
        if recipe == "pooled" and not shared:
            pooled_source = self.run_job(candidate, recipe, 0, heldout, seed)
        train, val = nc.split_run(self.data, heldout)
        if not shared:
            train = train[self.data["subjects"][train] == subject]
            val = val[self.data["subjects"][val] == subject]
        train_ids, val_ids = (
            [self.data["ids"][i] for i in train],
            [self.data["ids"][i] for i in val],
        )
        immutable_json(
            out / "split.json",
            {
                "session": "T",
                "train_ids": train_ids,
                "validation_ids": val_ids,
                "shared_excludes_run_for_every_participant": heldout
                if recipe == "pooled"
                else None,
            },
        )
        if pooled_source:
            source_dir = self.root / pooled_source["job_path"]
            normalizer = nc.Normalizer.load(source_dir / "normalization.npz")
        else:
            normalizer = nc.Normalizer().fit(self.data["x"][train])
        normalizer.save(out / "normalization.npz")
        samples = 500 if recipe == "crops" else 1000
        tr, vy = self.prepare(train, normalizer, samples), self.prepare(val, normalizer, samples)
        self.tf.keras.backend.clear_session()
        model_config = {"candidate": candidate, "seed": seed + subject, "samples": samples}
        model = nc.build_model(**model_config)
        if pooled_source:
            model.load_weights(source_dir / pooled_source["weights"])
        cfg = self.config(recipe, shared=shared)
        immutable_json(
            out / "configuration.json",
            {
                "model": model_config,
                "training": cfg,
                "shared_source": pooled_source["weights_sha256"] if pooled_source else None,
            },
        )
        nc.write_model_card(out / "model.json", model_config, model)
        self.status.update(current_job=str(key), state="training")
        save_json(self.root / "job_status.json", self.status)
        print(
            f"START {key}: {len(train)} original train trials, {len(val)} validation; "
            f"parameters={model.count_params()}",
            flush=True,
        )
        model, progress = training.fit(
            model,
            tr[0],
            tr[1],
            tr[2],
            tr[3],
            out,
            cfg,
            seed + subject,
            validation=(vy[0], vy[1], vy[2]),
        )
        ys, p, ids = training.trial_probabilities(model, vy[0], vy[1], vy[2])
        score = training.metrics(ys, p)
        result = {
            "candidate": candidate,
            "recipe": recipe,
            "subject": subject,
            "heldout_run": heldout,
            "seed": seed,
            "job_path": str(key),
            "model_config": model_config,
            "training_config": cfg,
            "parameters": model.count_params(),
            "best_epoch": progress["best_epoch"],
            "epochs_run": progress["epoch"],
            "seconds": sum(r["seconds"] for r in progress["history"]),
            "weights": progress["best_weights"],
            "weights_sha256": progress["best_weights_sha256"],
            "normalization_sha256": sha256(out / "normalization.npz"),
            "metrics": score,
            "predictions": [
                {"trial_id": key, "true_class": int(y), "probabilities": prob.tolist()}
                for key, y, prob in zip(ids, ys, p, strict=True)
            ],
        }
        save_json(result_path, result)
        self.status["completed_jobs_this_invocation"] += 1
        save_json(self.root / "job_status.json", self.status)
        del model, tr, vy
        self.tf.keras.backend.clear_session()
        gc.collect()
        return result

    def round(self, name, specs, subjects, runs, seeds):
        immutable_json(
            self.root / f"{name}_manifest.json",
            {"specs": specs, "subjects": subjects, "runs": runs, "seeds": seeds},
        )
        records = []
        self.status["stage"] = name
        for seed in seeds:
            for heldout in runs:
                for candidate, recipe in specs:
                    for subject in subjects:
                        records.append(self.run_job(candidate, recipe, subject, heldout, seed))
                        save_json(
                            self.root / f"{name}_progress.json",
                            {"completed": len(records), "ranking": rank(records)},
                        )
        ranking = rank(records)
        save_json(
            self.root / f"{name}_summary.json",
            {
                "status": "T-validation complete; no E evaluated",
                "ranking": ranking,
                "jobs": [
                    {
                        k: r[k]
                        for k in (
                            "candidate",
                            "recipe",
                            "subject",
                            "seed",
                            "heldout_run",
                            "job_path",
                            "best_epoch",
                            "metrics",
                        )
                    }
                    for r in records
                ],
            },
        )
        return ranking

    def pilot(self):
        return self.round("pilot", [(c, "personal") for c in nc.CANDIDATES], [1, 2, 3], [6], [42])

    def campaign(self):
        pilot = self.pilot()
        specs = [(r["candidate"], "personal") for r in pilot[:2]]
        screen = self.round("screen", specs, list(range(1, 10)), [4, 5, 6], [42])
        best = screen[0]["candidate"]
        # Loss/augmentation pilots are separate, paired changes to the same architecture.
        recipes = ["personal", "augmented", "contrastive", "consistent", "crops"]
        if best in ("concat", "cross", "gated"):
            recipes.append("auxiliary")
        recipe_pilot = self.round(
            "recipe_pilot", [(best, r) for r in recipes], [1, 2, 3], [6], [42]
        )
        chosen = recipe_pilot[0]["recipe"]
        pool_specs = list(dict.fromkeys(specs + [(best, "pooled"), (best, chosen)]))
        adaptation = self.round("adaptation", pool_specs, list(range(1, 10)), [4, 5, 6], [42])
        finalists = [(r["candidate"], r["recipe"]) for r in adaptation[:2]]
        confirmation = self.round(
            "confirmation", finalists, list(range(1, 10)), [4, 5, 6], [42, 2026, 2027]
        )
        winner = confirmation[0]
        self.refit(winner)

    def refit(self, winner):
        candidate, recipe = winner["candidate"], winner["recipe"]
        release = self.root / "release"
        release.mkdir(exist_ok=True)
        jobs = [
            read_json(p)
            for p in (self.root / "jobs" / candidate / recipe).glob("seed*/run*/A*/result.json")
        ]
        epochs = {
            str(s): int(
                np.floor(np.median([r["best_epoch"] for r in jobs if r["subject"] == s]) + 0.5)
            )
            for s in range(1, 10)
        }
        shared_epochs = None
        if recipe == "pooled":
            shared = [
                read_json(p)["best_epoch"]
                for p in (self.root / "jobs" / candidate / recipe).glob(
                    "seed*/run*/shared/result.json"
                )
            ]
            shared_epochs = int(np.floor(np.median(shared) + 0.5))
        immutable_json(
            release / "selection.json",
            {
                "candidate": candidate,
                "recipe": recipe,
                "epochs": epochs,
                "shared_epochs": shared_epochs,
                "seeds": [42, 2026, 2027],
                "T_confirmation": winner,
                "default_seed": 42,
            },
        )
        entries = []
        for seed in (42, 2026, 2027):
            pool_out = release / f"seed{seed}" / "shared"
            shared_norm = nc.Normalizer().fit(self.data["x"]) if recipe == "pooled" else None
            for subject in [0] + list(range(1, 10)) if recipe == "pooled" else range(1, 10):
                out = pool_out if subject == 0 else release / f"seed{seed}" / f"A{subject:02d}"
                out.mkdir(parents=True, exist_ok=True)
                metadata = out / "bundle.json"
                if metadata.exists():
                    entry = read_json(metadata)
                    if sha256(out / entry["weights"]) != entry["weights_sha256"]:
                        raise ValueError("Refit weights changed")
                    if subject:
                        entries.append(entry)
                    continue
                indices = (
                    np.arange(len(self.data["y"]))
                    if subject == 0
                    else np.flatnonzero(self.data["subjects"] == subject)
                )
                normalizer = (
                    shared_norm
                    if recipe == "pooled"
                    else nc.Normalizer().fit(self.data["x"][indices])
                )
                normalizer.save(out / "normalization.npz")
                samples = 500 if recipe == "crops" else 1000
                values = self.prepare(indices, normalizer, samples)
                self.tf.keras.backend.clear_session()
                model_config = {"candidate": candidate, "seed": seed + subject, "samples": samples}
                model = nc.build_model(**model_config)
                if recipe == "pooled" and subject:
                    shared_meta = read_json(pool_out / "bundle.json")
                    model.load_weights(pool_out / shared_meta["weights"])
                cfg = self.config(
                    recipe,
                    shared=subject == 0,
                    epochs=shared_epochs if subject == 0 else epochs[str(subject)],
                )
                self.status.update(stage="refit", current_job=str(out.relative_to(self.root)))
                save_json(self.root / "job_status.json", self.status)
                model, progress = training.fit(
                    model, values[0], values[1], values[2], values[3], out, cfg, seed + subject
                )
                entry = {
                    "subject": subject,
                    "seed": seed,
                    "candidate": candidate,
                    "recipe": recipe,
                    "model_config": model_config,
                    "epochs": cfg["epochs"],
                    "parameters": model.count_params(),
                    "directory": str(out.relative_to(release)),
                    "weights": progress["best_weights"],
                    "weights_sha256": progress["best_weights_sha256"],
                    "normalization_sha256": sha256(out / "normalization.npz"),
                    "training_completed": True,
                    "pretrained_weights": False,
                    "classes": nc.CLASSES,
                }
                save_json(metadata, entry)
                if subject:
                    entries.append(entry)
                del values, model
                gc.collect()
        freeze = {
            "status": "All 27 participant/seed bundles frozen before E scoring",
            "models": entries,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "provenance_sha256": sha256(self.root / "provenance.json"),
            "selection_sha256": sha256(release / "selection.json"),
        }
        if not (release / "freeze.json").exists():
            save_json(release / "freeze.json", freeze)
        self.status.update(state="frozen", stage="ready_for_evaluation", models=len(entries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["pilot", "campaign"], default="pilot")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/bnci2014_001")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/experiments/neurocross_mi/run_v1"
    )
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    exp = Experiment(args)
    try:
        if args.stage == "campaign":
            exp.campaign()
        else:
            exp.pilot()
            exp.status.update(state="pilot_complete", stage="pilot")
    except BaseException as exc:
        exp.status.update(state="interrupted", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_json(exp.root / "job_status.json", exp.status)


if __name__ == "__main__":
    main()
