"""Generate measured results tables and scientific plots after frozen evaluation."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from neurorun.common import ROOT


def report(experiment):
    value = json.loads((experiment / "evaluation.json").read_text())
    dest = ROOT / "reports/neurocross_mi" / experiment.name
    dest.mkdir(parents=True, exist_ok=True)
    rows = value["per_participant_per_seed"]
    scalar_keys = [k for k, v in rows[0]["metrics"].items() if isinstance(v, (int, float))]
    with (dest / "participant_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["subject", "seed"] + scalar_keys)
        writer.writeheader()
        writer.writerows(
            {
                "subject": r["subject"],
                "seed": r["seed"],
                **{k: r["metrics"][k] for k in scalar_keys},
            }
            for r in rows
        )
    lines = [
        "# NeuroRun-MI measured results",
        "",
        value["evaluation_status"],
        "",
        f"Architecture: **{value['candidate']}**. Training recipe: **{value['recipe']}**.",
        "",
        "Mean participant balanced accuracy across all predefined seeds: "
        f"**{value['mean_participant_ba_across_seeds']:.2%}**.",
        "All 2,592 trials per seed are included. "
        "Seeds are repetitions, not additional independent participants.",
        "",
        "| Seed | Mean participant BA | Mean participant F1 | "
        "Pooled macro precision | Pooled macro recall | Pooled macro F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in value["seeds"]:
        m = row["pooled"]
        lines.append(
            f"| {row['seed']} | {row['mean_participant_ba']:.2%} | "
            f"{row['mean_participant_f1']:.2%} | {m['precision_macro']:.2%} | "
            f"{m['recall_macro']:.2%} | {m['f1_macro']:.2%} |"
        )
    lines += [
        "",
        f"70% target met: **{value['primary_target_met']}**. "
        f"80% stretch target met: **{value['stretch_target_met']}**.",
        "",
        "Detailed trial probabilities, all confusion matrices, calibration metrics, "
        "and artifact flags are saved in the experiment's evaluation.json.",
        "",
        "Published ATCNet checkpoints are a historical reproduction reference; "
        "this model was trained here from random initialization.",
    ]
    (dest / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    people = np.arange(1, 10)
    scores = np.asarray(
        [[r["metrics"]["balanced_accuracy"] for r in rows if r["subject"] == s] for s in people]
    )
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    ax.bar(
        people, scores.mean(axis=1) * 100, yerr=scores.std(axis=1) * 100, color="#176b87", capsize=4
    )
    ax.axhline(70, color="#b36b00", linestyle="--", label="70% target")
    ax.set(xlabel="Participant", ylabel="Balanced accuracy (%)", xticks=people, ylim=(0, 100))
    ax.legend()
    fig.savefig(dest / "participant_accuracy.png", dpi=220)
    plt.close(fig)
    default = next(r for r in value["seeds"] if r["seed"] == value["default_seed"])
    cm = np.asarray(default["pooled"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4.5), layout="constrained")
    ax.imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    labels = ["Left", "Right", "Feet", "Tongue"]
    ax.set(
        xticks=range(4),
        yticks=range(4),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="True",
    )
    fig.savefig(dest / "confusion_matrix.png", dpi=220)
    plt.close(fig)
    print(dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", type=Path, default=ROOT / "artifacts/experiments/neurocross_mi/run_v1"
    )
    report(parser.parse_args().experiment)
