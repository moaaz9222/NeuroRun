"""Build the model card, ablation tables and scientific figures from verified artifacts."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from neurorun.common import ROOT
from neurorun.models.fusion import sha256
from neurorun.models.neurocross_release import verify_release


def read(path):
    return json.loads(path.read_text())


def save(fig, dest, name):
    fig.savefig(dest / f"{name}.png", dpi=250, bbox_inches="tight")
    fig.savefig(dest / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def architecture(dest):
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    stages = [
        "Completed imagery window\n22 EEG channels × 1,000 samples; 250 Hz; 4 s",
        "T-fitted channel normalization\nShared statistics inherited by participant adaptation",
        "Parallel temporal convolutions\n8 filters each; kernels 16, 32, 64 → 24 features",
        "Spatial depthwise convolution + pooling\n22-channel spatial kernel; D = 2; pool 8 then 4",
        "Separable convolution + temporal positions\n31 tokens × 48 features; "
        "physical-time encoding",
        "Two-head temporal self-attention\nLayer normalization; residual addition; dropout 0.3",
        "Residual causal TCN\nDilations 1/2/4; two kernel-3 convolutions per block",
        "Global temporal average + dropout\nFour logits → softmax: left, right, feet, tongue",
    ]
    for i, label in enumerate(stages):
        y = 0.955 - i * 0.118
        ax.add_patch(
            FancyBboxPatch(
                (0.06, y - 0.083),
                0.88,
                0.083,
                boxstyle="round,pad=0.008",
                facecolor="#e7f1f6",
                edgecolor="#176b87",
                linewidth=1.2,
            )
        )
        ax.text(0.5, y - 0.041, label, ha="center", va="center", fontsize=13)
        if i < len(stages) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (0.5, y - 0.092),
                    (0.5, y - 0.110),
                    arrowstyle="-|>",
                    mutation_scale=12,
                    color="#176b87",
                )
            )
    ax.text(
        0.5,
        -0.018,
        "59,880 parameters; temporal EEG; trained from scratch",
        ha="center",
        va="top",
        fontsize=12,
        color="#176b87",
    )
    save(fig, dest, "nc_architecture")


def figures(experiment, dest, value):
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 11, "legend.fontsize": 10})
    architecture(dest)
    pilot, recipes = (
        read(experiment / "pilot_summary.json"),
        read(experiment / "recipe_pilot_summary.json"),
    )
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 6), layout="constrained")
    for ax, source, title in zip(
        axes,
        (pilot, recipes),
        ("Architecture pilot: A01–A03, T run 6", "Recipe pilot: temporal backbone"),
        strict=True,
    ):
        rows = source["ranking"]
        labels = [r["candidate"] if ax is axes[0] else r["recipe"] for r in rows]
        ax.barh(labels, [r["mean_participant_ba"] * 100 for r in rows], color="#176b87")
        ax.invert_yaxis()
        ax.set(xlim=(0, 100), xlabel="T-validation balanced accuracy (%)", title=title)
    save(fig, dest, "nc_development_ablations")
    confirmation = read(experiment / "confirmation_summary.json")["ranking"]
    fig, ax = plt.subplots(figsize=(4.8, 3.6), layout="constrained")
    people = np.arange(1, 10)
    for offset, recipe, color in ((-0.18, "personal", "#8599aa"), (0.18, "pooled", "#176b87")):
        row = next(r for r in confirmation if r["recipe"] == recipe)
        ax.bar(
            people + offset,
            [row["per_participant_ba"][str(s)] * 100 for s in people],
            width=0.35,
            label=recipe,
            color=color,
        )
    ax.set(xticks=people, xlabel="Participant", ylabel="T-validation BA (%)", ylim=(0, 100))
    ax.legend()
    save(fig, dest, "nc_confirmation")
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 5.1), layout="constrained")
    for seed in (42, 2026, 2027):
        history = read(experiment / f"release/seed{seed}/shared/progress.json")["history"]
        epochs = [r["epoch"] for r in history]
        axes[0].plot(epochs, [r["loss"] for r in history], label=str(seed))
        axes[1].plot(epochs, [r["accuracy"] * 100 for r in history], label=str(seed))
    axes[0].set(
        ylabel="All-T shared training loss",
        title="Fixed 97-epoch shared refit\nTraining data only; no validation selection",
    )
    axes[1].set(xlabel="Epoch", ylabel="Training accuracy (%)", ylim=(0, 100))
    axes[0].legend(title="Seed")
    save(fig, dest, "nc_refit_training")
    default = next(r for r in value["seeds"] if r["seed"] == value["default_seed"])
    labels = ("Left", "Right", "Feet", "Tongue")
    per_class = default["pooled"]["per_class"]
    fig, ax = plt.subplots(figsize=(4.8, 3.6), layout="constrained")
    for i, metric in enumerate(("precision", "recall", "f1")):
        ax.bar(
            np.arange(4) + (i - 1) * 0.25,
            [r[metric] * 100 for r in per_class],
            width=0.24,
            label=metric,
        )
    ax.set(
        xticks=range(4),
        xticklabels=labels,
        ylabel="Score (%)",
        ylim=(0, 100),
        title="All 2,592 E trials; seed 42",
    )
    ax.legend()
    save(fig, dest, "nc_class_metrics")
    rows = [r for r in value["predictions"] if r["seed"] == value["default_seed"]]
    p = np.asarray([r["probabilities"] for r in rows])
    p /= p.sum(axis=1, keepdims=True)
    confidence, correct = p.max(axis=1), p.argmax(axis=1) == [r["true_class"] for r in rows]
    bins = np.minimum((confidence * 10).astype(int), 9)
    centers, reliability, counts = [], [], []
    for i in range(10):
        mask = bins == i
        if mask.any():
            centers.append(float(confidence[mask].mean()))
            reliability.append(float(correct[mask].mean()))
            counts.append(int(mask.sum()))
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 5.6), layout="constrained")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    axes[0].plot(centers, reliability, "o-", color="#176b87")
    axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", ylabel="Observed accuracy")
    axes[1].bar(centers, counts, width=0.07, color="#176b87")
    axes[1].set(xlim=(0, 1), xlabel="Mean confidence", ylabel="E trial count")
    save(fig, dest, "nc_calibration")
    scores = np.asarray(
        [
            [
                next(
                    r["metrics"]["balanced_accuracy"]
                    for r in value["per_participant_per_seed"]
                    if r["subject"] == s and r["seed"] == seed
                )
                * 100
                for s in range(1, 10)
            ]
            for seed in (42, 2026, 2027)
        ]
    )
    fig, ax = plt.subplots(figsize=(6.2, 2.7), layout="constrained")
    display = ax.imshow(scores, vmin=25, vmax=100, cmap="Blues", aspect="auto")
    for i in range(3):
        for j in range(9):
            ax.text(
                j,
                i,
                f"{scores[i, j]:.1f}",
                ha="center",
                va="center",
                color="white" if scores[i, j] > 65 else "black",
                fontsize=12,
            )
    ax.set(
        xticks=range(9),
        xticklabels=[f"A{s:02d}" for s in range(1, 10)],
        yticks=range(3),
        yticklabels=(42, 2026, 2027),
        ylabel="Seed",
        title="E balanced accuracy (%)",
    )
    fig.colorbar(display, ax=ax)
    save(fig, dest, "nc_seed_participant")
    fig, ax = plt.subplots(figsize=(4.8, 3.6), layout="constrained")
    ax.bar(people, scores.mean(axis=0), yerr=scores.std(axis=0), color="#176b87", capsize=3)
    ax.axhline(70, color="#b36b00", linestyle="--", label="70% target")
    ax.set(xticks=people, xlabel="Participant", ylabel="E balanced accuracy (%)", ylim=(0, 100))
    ax.legend()
    save(fig, dest, "participant_accuracy")
    cm = np.asarray(default["pooled"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.8, 4.5), layout="constrained")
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
                fontsize=13,
            )
    ax.set(
        xticks=range(4),
        yticks=range(4),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="True",
    )
    save(fig, dest, "confusion_matrix")


def report(experiment):
    verify_release(experiment / "release")
    value, selection = (
        read(experiment / "evaluation.json"),
        read(experiment / "release/selection.json"),
    )
    audit = read(ROOT / "reports/neurocross_mi/evaluation_audit.json")
    if audit["status"] != "passed" or audit["evaluation_sha256"] != sha256(
        experiment / "evaluation.json"
    ):
        raise ValueError("Detailed reporting requires the passed audit of this exact evaluation")
    dest = ROOT / "reports/neurocross_mi" / experiment.name
    dest.mkdir(parents=True, exist_ok=True)
    ablations = []
    for stage in ("pilot", "screen", "recipe_pilot", "adaptation", "confirmation"):
        for row in read(experiment / f"{stage}_summary.json")["ranking"]:
            ablations.append(
                {
                    "stage": stage,
                    "candidate": row["candidate"],
                    "recipe": row["recipe"],
                    "participants": len(row["participants"]),
                    "participant_fits": row["jobs"],
                    "parameters": row["parameters"],
                    "T_balanced_accuracy": row["mean_participant_ba"],
                    "T_macro_f1": row["mean_participant_f1"],
                }
            )
    with (dest / "ablations.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ablations[0]))
        writer.writeheader()
        writer.writerows(ablations)
    ci = value["participant_bootstrap_95_ci_for_seed_mean"]
    mean_f1 = np.mean([r["mean_participant_f1"] for r in value["seeds"]])
    lines = [
        "# NeuroRun-MI model card",
        "",
        "## Intended use and evidence",
        "",
        "Offline four-command motor-imagery EEG research and recorded-signal replay. "
        "Classifier weights were trained here from random initialization. No external "
        "checkpoints initialize this model.",
        "",
        "## Selected architecture",
        "",
        "Temporal multi-scale convolution (kernels 16/32/64), learned 22-channel "
        "spatial filtering, "
        "31 temporal tokens of width 48, fixed time encoding, two-head "
        "self-attention, and residual TCN "
        "blocks with dilations 1/2/4. Global average pooling and a four-logit "
        "classifier complete the network. "
        "The serialized multi-output graph has 59,880 parameters, including "
        "auxiliary/projection heads that are unused by inference and remain unoptimized "
        "in this ordinary-classification recipe. The classifier path receives the training loss.",
        "",
        "The selected network uses temporal EEG. Cross-attention, gated fusion and "
        "the spectral-only "
        "network were screened but did not win T-only selection. Spectral filtering "
        "remains in the adapter's "
        "current normalization path and is included in measured replay cost.",
        "",
        "## Input and training",
        "",
        "22 channels in original BNCI order; 250 Hz; exactly 1,000 microvolt "
        "samples beginning at the imagery cue. "
        "MATLAB fixation index converts to zero-based index plus 500 samples. "
        "Training-only channel statistics "
        "are fitted across original T trials and time. Final pooled refit uses all "
        "2,592 T trials; each "
        "participant adapts on its 288 T trials while preserving shared "
        "normalization. No E normalization is fitted.",
        "",
        f"Shared refit: {selection['shared_epochs']} fixed epochs per seed. "
        "Adaptation epochs A01–A09: "
        + ", ".join(str(selection["epochs"][str(s)]) for s in range(1, 10))
        + ".",
        "",
        "AdamW, batch size 32, weight decay 0.0001, global gradient norm clipping at 1, "
        "Learning-rate warm-up is min(5, max(1, epochs // 10)) epochs, followed by "
        "cosine decay to 5% of the base rate. "
        "Shared base rate 0.001; adaptation 0.0001; dropout 0.3. Development "
        "checkpoints use T-validation "
        "balanced accuracy with cross-entropy tie breaking; final refit uses fixed "
        "T-selected durations and last weights.",
        "",
        "## Measured retrospective E benchmark",
        "",
        "Mean participant balanced accuracy across predefined seeds: "
        f"**{value['mean_participant_ba_across_seeds']:.2%}** "
        f"(participant bootstrap 95% interval **{ci[0]:.2%}–{ci[1]:.2%}**). "
        f"Mean participant macro F1: **{mean_f1:.2%}**.",
        "",
        "All nine participants and all 2,592 E trials per seed are included. "
        "Seeds 42, 2026 and 2027 are repeated models on the same people and trials. "
        "Deployment seed 42 was fixed before E scoring. Original expert artifact "
        "flags remain in the prediction records.",
        "",
        "## Verification and latency",
        "",
        "The independent audit verified 27 final participant/seed artifacts, three shared refits, "
        "original source hashes, fixed epochs, every E label/flag, "
        "confusion-derived scores, calibration "
        "and the participant bootstrap aggregate. Trial probabilities and complete "
        "metrics are in evaluation.json.",
    ]
    for device in ("cpu", "gpu"):
        path = ROOT / f"reports/neurocross_mi/replay_verification_{device}.json"
        if path.exists():
            latency = read(path)
            if latency["evaluation_sha256"] == sha256(experiment / "evaluation.json"):
                lines += [
                    "",
                    f"{device.upper()} ({latency['tensorflow']}): "
                    f"decision tick p50/p95 **{latency['decision_tick_ms_p50']:.2f}/"
                    f"{latency['decision_tick_ms_p95']:.2f} ms**. "
                    "Verified all 2,592 default-seed E predictions and 432 sequential replay "
                    "windows.",
                ]
        else:
            lines += ["", f"{device.upper()} replay/latency verification remains pending."]
    lines += [
        "",
        "Four seconds of signal acquisition precede inference. Compute timing "
        "excludes acquisition, "
        "loading, network transfer and browser rendering. Replay maps "
        "left/right/feet/tongue to left/right/jump/duck. "
        "The 0.25 acceptance threshold does not change scientific all-trial argmax metrics.",
        "",
        "## Limitations and attribution",
        "",
        "This is retrospective T-only selection because earlier project work already observed E. "
        "Participants occur in training and evaluation across sessions, so this is "
        "not unseen-person evaluation. "
        "No live EEG acquisition or prospective closed-loop human study was performed. "
        "Within-window zero-phase filter-bank processing is offline; causal TCN "
        "layers alone do not establish "
        "a continuously causal system. Attention weights are not verified "
        "physiological explanations.",
        "",
        "ATCNet published checkpoints and older NeuroWaveFusion variants remain "
        "historical references "
        "under their original epoch/preprocessing contracts. The current pilot and "
        "recipe results are development "
        "ablations, not separate E comparisons or evidence that more complicated "
        "attention always helps.",
        "",
        "Reproduction instructions: docs/NEUROCROSS_REPRODUCIBILITY.md. "
        "Immutable protocol, runtime and source/weight hashes are retained in the experiment. "
        "The implementation combines established CNN, attention, TCN and "
        "participant-adaptation methods; "
        "the model name alone is not a claim of a new neural operation.",
    ]
    costs_path = ROOT / "reports/neurocross_mi/training_costs.json"
    if costs_path.exists():
        costs = read(costs_path)
        lines += [
            "",
            "## Recorded computational cost",
            "",
            f"{costs['fits']} distinct fits and {costs['committed_epochs']:,} committed epochs. "
            f"Their recorded epoch timers sum to **{costs['recorded_epoch_hours']:.2f} hours**. "
            "This excludes pauses, setup/preprocessing and uncommitted work lost in interruptions.",
            "",
            "A separate six-architecture GPU integration check measured 642 MiB at peak. "
            "The complete training campaign's peak GPU memory was not continuously recorded.",
        ]
    (dest / "MODEL_CARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ablation_lines = [
        "# NeuroRun-MI development ablations",
        "",
        "These are T-validation results selected during development, not final E accuracies.",
        "",
        "| Stage | Candidate | Recipe | People | Fits | BA | Macro F1 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    ablation_lines.extend(
        f"| {r['stage']} | {r['candidate']} | {r['recipe']} | {r['participants']} | "
        f"{r['participant_fits']} | {r['T_balanced_accuracy']:.2%} | {r['T_macro_f1']:.2%} |"
        for r in ablations
    )
    ablation_lines += [
        "",
        "Only comparisons within the same stage share its cohort/folds/budget. "
        "The pilot uses A01–A03/run 6/seed 42. Screening and adaptation use all nine people, "
        "runs 4–6, seed 42. Confirmation repeats both temporal finalists over all three seeds. "
        "Auxiliary branch loss was not a real-data recipe comparison for the temporal finalists. "
        "A no-TCN ablation, wavelet alternative, bidirectional cross-attention, "
        "external pretraining, "
        "controlled ATCNet retraining and ensembles were not evaluated by this campaign.",
    ]
    (dest / "ABLATIONS.md").write_text("\n".join(ablation_lines) + "\n", encoding="utf-8")
    figures(experiment, dest, value)
    print(f"Model card, ablations and seven scientific figure pairs: {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", type=Path, default=ROOT / "artifacts/experiments/neurocross_mi/run_v1"
    )
    report(parser.parse_args().experiment.resolve())
