"""Prepare a separate manuscript revision using only completed, audited new results."""

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np

from neurorun.common import ROOT
from neurorun.models.fusion import sha256


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(title, header, rows):
    lines = [f":::table {title}", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(str(v) for v in row) + " |" for row in rows)
    return "\n".join(lines)


def current_pipeline(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    labels = [
        "Recorded EEG + cue timing",
        "Dataset-specific input adapter",
        "Four-class decoder\nNeuroRun-MI / ATCNet / NeuroWaveFusion",
        "Four-class probability vector",
        "All-trial E evaluation + replay policy",
    ]
    for i, label in enumerate(labels):
        y = 0.95 - i * 0.185
        ax.add_patch(
            FancyBboxPatch(
                (0.02, y - 0.14),
                0.96,
                0.14,
                boxstyle="round,pad=0.006",
                facecolor="#edf2f7",
                edgecolor="#245b85",
                linewidth=1.2,
            )
        )
        ax.text(0.5, y - 0.07, label, ha="center", va="center", fontsize=9.5)
        if i < 4:
            ax.add_patch(
                FancyArrowPatch(
                    (0.5, y - 0.151),
                    (0.5, y - 0.177),
                    arrowstyle="-|>",
                    mutation_scale=9,
                    color="#245b85",
                )
            )
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def prepare(experiment):
    value = read(experiment / "evaluation.json")
    audit = read(ROOT / "reports/neurocross_mi/evaluation_audit.json")
    cpu = read(ROOT / "reports/neurocross_mi/replay_verification_cpu.json")
    gpu = read(ROOT / "reports/neurocross_mi/replay_verification_gpu.json")
    digest = sha256(experiment / "evaluation.json")
    for evidence in (audit, cpu, gpu):
        if evidence["status"] != "passed" or evidence["evaluation_sha256"] != digest:
            raise ValueError("Paper revision requires audited evaluation and CPU/GPU replay parity")
    previous = ROOT / "output/paper"
    dest = ROOT / "output/paper_neurocross_mi_run_v1"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("figures", "equations"):
        shutil.copytree(previous / name, dest / name, dirs_exist_ok=True)
    for name in ("verified_doi_references.json", "scientific_statistics.json"):
        shutil.copy2(previous / name, dest / name)
    report = ROOT / "reports/neurocross_mi" / experiment.name
    for source in report.glob("nc_*.png"):
        shutil.copy2(source, dest / "figures" / source.name)
    for source, name in (
        ("participant_accuracy.png", "nc_E_participants.png"),
        ("confusion_matrix.png", "nc_E_confusion.png"),
    ):
        shutil.copy2(report / source, dest / "figures" / name)
    original = (previous / "NeuroRun_Manuscript.md").read_text(encoding="utf-8")
    first_figure = re.search(r"^:::figure (\S+)", original, re.M).group(1)
    current_pipeline(dest / "figures" / f"{first_figure}.png")
    mean = value["mean_participant_ba_across_seeds"]
    f1 = float(np.mean([r["mean_participant_f1"] for r in value["seeds"]]))
    ci = value["participant_bootstrap_95_ci_for_seed_mean"]
    default = next(r for r in value["seeds"] if r["seed"] == 42)
    m = default["pooled"]
    abstract = (
        "Motor-imagery EEG decoding varies across participants and sessions, making reproducible "
        "development and complete-cohort evaluation essential. NeuroRun combines an "
        "ATCNet published-checkpoint "
        "reproduction and an earlier wavelet-CNN branch study with a new, locally "
        "trained temporal-attention "
        "model using pooled training followed by participant adaptation. The new "
        "study screens six architectures, "
        "compares five training recipes, and confirms two finalists over three "
        "predefined seeds using training-session "
        "data only. The selected 59,880-parameter temporal self-attention and "
        "dilated-convolution model is refitted "
        "on all training records, and all 27 participant/seed models are frozen "
        "before evaluation. On all 2,592 "
        "BCI Competition IV-2a E trials per seed, mean participant balanced accuracy "
        f"is {mean:.2%}, with mean participant macro F1 {f1:.2%} "
        f"and a participant bootstrap 95% interval of {ci[0]:.2%}-{ci[1]:.2%}. "
        "The historical ATCNet reproduction scores 81.10%, while earlier "
        "NeuroWaveFusion, temporal-only and "
        "wavelet-only models score 56.52%, 57.25% and 52.43% under their original "
        "input contracts. CPU and GPU "
        "checks verify every deployment-seed evaluation prediction and 432 "
        "sequential replay windows per runtime. "
        "Scientific diagrams, ablations, calibration and per-class metrics document "
        "the result. The work is a "
        "retrospective within-participant cross-session benchmark, not an "
        "unseen-person or live-hardware study."
    )
    title = (
        "# NeuroRun: Reproducible Four-Class EEG Decoding with Temporal Attention "
        "and Participant Adaptation"
    )
    source = re.sub(r"^# .+$", title, original, count=1, flags=re.M)
    source = re.sub(
        r"(:::abstract\n).*?(\n\n:::keywords)",
        lambda match: match[1] + abstract + match[2],
        source,
        count=1,
        flags=re.S,
    )
    source = source.replace(
        "## I. INTRODUCTION\n\n",
        "## I. INTRODUCTION\n\nThis revised study preserves the initial reproduction "
        "and wavelet-CNN "
        "experiments as historical evidence and adds a completed pooled "
        "temporal-attention experiment. "
        "Sections III-XII document the initial protocols; Section XIII gives the "
        "new cue-aligned protocol, "
        "development campaign, three-seed frozen evaluation and verified "
        "deployment. Historical and new "
        "metrics retain their own window and preprocessing contracts.\n\n",
        1,
    )
    blocks = [
        "## XIII. POOLED TEMPORAL-ATTENTION STUDY",
        "### A. Study design and the revised input contract",
        "The improvement campaign begins from random initialization and preserves "
        "all older outputs. "
        "It uses the same nine BNCI participants and four imagery labels, but "
        "extracts exactly 1,000 samples "
        "from cue onset through four seconds. If p is the MATLAB fixation position, "
        "the Python start index "
        "is p-1+500. The temporal classifier receives the original 22 EEG channels "
        "in microvolts, normalized "
        "with training-only channel means and standard deviations. It does not "
        "apply the earlier fusion "
        "model's common-average reference or fixed broad-band preprocessing. The "
        "adapter's shared feature "
        "transform still computes a five-band representation, although the selected "
        "temporal network does "
        "not consume that representation. This work is included in replay computation timing.",
        "All six T runs are available. Development holds out runs 4, 5 and 6 in "
        "separate folds, each leaving "
        "240 participant trials for training and 48 for validation. For a pooled "
        "source fit, the held-out "
        "run is excluded for every participant, yielding 2,160 training and 432 "
        "validation trials. A participant "
        "then adapts the shared model using its own 240 training trials and retains "
        "the shared normalization. "
        "This exclusion prevents other participants' held-out recordings from "
        "entering shared source training. "
        "The held-out T folds are reused for checkpoint selection and campaign "
        "comparisons, so their scores "
        "are development evidence rather than independent final-test estimates.",
        "### B. Selected temporal architecture and screened alternatives",
        "The temporal encoder concatenates three eight-filter convolutions with "
        "kernels of 16, 32 and "
        "64 samples. A depthwise convolution spans all 22 channels with multiplier "
        "two, followed by ELU, "
        "batch normalization, temporal pooling and a separable convolution. Pooling "
        "factors eight and four "
        "produce 31 tokens, each of width 48. Fixed physical-time positional "
        "encoding and normalized "
        "two-head self-attention support interaction among temporal tokens. "
        "Residual addition preserves "
        "the encoded signal. These are established convolution and attention "
        "operations [@eegnet; @attention].",
        "Three residual TCN blocks use dilations one, two and four, with two causal "
        "kernel-three convolutions "
        "per block. Their token receptive field is 29 positions. Global average "
        "pooling and dropout precede "
        "four class logits. A softmax converts logits to probabilities. The "
        "serialized multi-output graph "
        "has 59,880 parameters, including auxiliary/projection heads that remain "
        "unoptimized and unused by inference in the selected ordinary-classification recipe. "
        "Causal temporal convolutions do not make the "
        "complete system continuously "
        "causal: self-attention covers a completed input window, and the unused "
        "filter-bank transform applies "
        "zero-phase within-window filtering [@tcn].",
        ":::figure nc_architecture | Selected NeuroRun-MI temporal architecture. "
        "Shapes and operations "
        "describe the implemented graph; the spectral branch is not an input to the "
        "selected model.",
        "The architecture pilot compares CNN/TCN without attention, temporal "
        "self-attention, spectral-only "
        "log-variance features, simple temporal-spectral fusion, cross-attention "
        "fusion and gated cross-attention. "
        "The spectral designs use fourth-order SOS zero-phase filters for 4-8, "
        "8-13, 13-20, 20-30 and 30-40 Hz. "
        "Local log variance uses 125-sample windows with stride 62. Cross-attention "
        "uses temporal queries "
        "and spectral keys/values; the gated candidate scales the residual spectral "
        "update using a learned "
        "sigmoid. The temporal design won the bounded T-only comparison. This "
        "result does not establish "
        "that cross-attention is generally ineffective, only that the tested "
        "designs did not improve selection "
        "under this campaign's cohorts, splits and training budgets.",
        "### C. Bounded campaign and T-only model selection",
        "A total of 222 distinct development fits complete the campaign. Pilot "
        "comparisons use A01-A03, "
        "T run six and seed 42; two architectures advance to all nine participants "
        "and T runs four to six. "
        "A paired training-recipe pilot compares ordinary cross-entropy, mild "
        "augmentation, supervised "
        "contrastive learning, two-view consistency and five overlapping two-second "
        "crops. The crop recipe "
        "samples one view per original trial per epoch and averages crop "
        "probabilities at trial level; "
        "overlapping views are not counted as independent new EEG trials. Ordinary "
        "classification remains "
        "the selected temporal recipe. Auxiliary branch supervision is implemented "
        "and numerically checked, "
        "but is not a completed real-data ablation for the temporal finalists.",
        ":::figure nc_development_ablations | Architecture and training-recipe "
        "pilot scores. Both are "
        "selected T-validation results on three participants, not E results or "
        "statistically independent "
        "evidence of a universal architectural ranking.",
    ]
    costs_path = ROOT / "reports/neurocross_mi/training_costs.json"
    if costs_path.exists():
        costs = read(costs_path)
        blocks.append(
            f"The completed campaign contains {costs['fits']} distinct fits and "
            f"{costs['committed_epochs']:,} committed epochs. Recorded epoch timers sum to "
            f"{costs['recorded_epoch_hours']:.2f} hours, excluding pauses, setup/preprocessing "
            "and uncommitted work lost during interruptions. Training used the Quadro P3200 "
            "and TensorFlow 2.17.1. A separate six-architecture GPU integration check measured "
            "642 MiB at peak; a full-campaign peak memory measurement was not continuously logged."
        )
    pilot = read(experiment / "pilot_summary.json")["ranking"]
    blocks.append(
        table(
            "Architecture pilot: A01-A03, T run 6, seed 42",
            ["Candidate", "Params", "BA %", "F1 %"],
            [
                [
                    r["candidate"],
                    r["parameters"],
                    f"{r['mean_participant_ba'] * 100:.2f}",
                    f"{r['mean_participant_f1'] * 100:.2f}",
                ]
                for r in pilot
            ],
        )
    )
    blocks += [
        "Pooled temporal training followed by adaptation and participant-only "
        "temporal training advance "
        "to confirmation across all nine people, three held-out T runs and seeds "
        "42, 2026 and 2027. "
        "Pooled adaptation reaches 79.42% mean participant balanced accuracy and "
        "79.21% mean participant "
        "macro F1, compared with 75.95% and 75.82% for participant-only training. "
        "The development BA "
        "difference is 3.47 percentage points; eight participants improve and A07 "
        "declines. All people "
        "remain in the mean. The best pooled development seed scores 80.56%, but "
        "selection and reporting "
        "retain the predefined three-seed aggregate rather than replacing it with "
        "that favorable seed.",
        ":::figure nc_confirmation | Paired T-validation confirmation means across "
        "all three folds and "
        "three seeds. These selected checkpoint scores determine the recipe before "
        "final E evaluation.",
        "### D. Fixed all-T refit, frozen provenance and recovery",
        "The selected recipe refits three shared models on all 2,592 T trials for 97 epochs each. "
        "Participant adaptations use all 288 T trials, with fixed epoch counts 34, 17, 31, 16, 26, "
        "24, 30, 27 and 32 for A01-A09. These durations are rounded medians of "
        "T-selected best epochs. "
        "There is no early stopping, checkpoint selection or normalization fitting "
        "using E. All 27 final "
        "participant/seed models and their checksums enter a complete-cohort freeze "
        "before the separate "
        "evaluation program reads its first E recording.",
        "Optimization uses AdamW, batch size 32, weight decay 0.0001 and gradient "
        "norm clipping at one. "
        "The shared learning-rate peak is 0.001; adaptation uses 0.0001. Warm-up lasts "
        "min(5,max(1,epochs//10)) epochs, followed by cosine decay to 5% of the "
        "base rate. Dropout is "
        "0.3. Original-trial sampling interleaves participant/class groups. "
        "TensorFlow model and optimizer "
        "checkpoints preserve committed epochs. Interrupted laptop sessions resume "
        "only after checkpoint "
        "tensors, optimizer iterations and immutable source/protocol hashes have "
        "been verified. Exact "
        "dropout continuation across framework/device versions is not claimed.",
        ":::figure nc_refit_training | Shared all-T refit trajectories for the three fixed seeds. "
        "These are training curves and do not establish generalization accuracy.",
        "### E. Complete retrospective E results and uncertainty",
        "Mean participant balanced accuracy across the predefined seeds "
        f"is {mean:.2%}; mean participant "
        f"macro F1 is {f1:.2%}. The participant bootstrap 95% interval for the seed-averaged BA is "
        f"{ci[0]:.2%}-{ci[1]:.2%}. Bootstrap resampling uses nine participant means, "
        "rather than treating "
        "the seeds as additional independent people. Every seed evaluates all 2,592 E trials. "
        "The total 7,776 prediction rows are repeated predictions of the same "
        "original trials, not an "
        "expanded evaluation dataset. Every expert artifact flag is retained "
        "without excluding difficult trials.",
    ]
    blocks.append(
        table(
            "New E results across all predefined seeds",
            ["Seed", "Mean BA %", "Mean F1 %", "Pooled F1 %"],
            [
                [
                    r["seed"],
                    f"{r['mean_participant_ba'] * 100:.2f}",
                    f"{r['mean_participant_f1'] * 100:.2f}",
                    f"{r['pooled']['f1_macro'] * 100:.2f}",
                ]
                for r in value["seeds"]
            ],
        )
    )
    blocks += [
        ":::figure nc_E_participants | Participant E balanced accuracy averaged "
        "across three seeds; "
        "error bars are population standard deviations across model seeds. They are not confidence "
        "intervals or variability across independently recruited participants.",
        ":::figure nc_seed_participant | Every participant/seed E balanced "
        "accuracy. Complete display "
        "preserves difficult participants and seed variability.",
    ]
    metric_names = [
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "kappa",
        "mcc",
        "roc_auc_ovr_macro",
        "average_precision_ovr_macro",
        "log_loss",
        "brier_multiclass_sum",
        "ece_10_bins",
        "specificity_macro",
        "npv_macro",
    ]
    blocks.append(
        table(
            "Fixed seed-42 E aggregate metrics; proportions unless indicated",
            ["Metric", "Value"],
            [[name.replace("_", " "), f"{m[name]:.4f}"] for name in metric_names],
        )
    )
    blocks.append(
        table(
            "Seed-42 pooled per-class E metrics",
            ["Class", "P %", "R %", "F1 %", "n"],
            [
                [
                    label,
                    f"{r['precision'] * 100:.2f}",
                    f"{r['recall'] * 100:.2f}",
                    f"{r['f1'] * 100:.2f}",
                    r["support"],
                ]
                for label, r in zip(
                    ("Left", "Right", "Feet", "Tongue"), m["per_class"], strict=True
                )
            ],
        )
    )
    blocks += [
        ":::figure nc_E_confusion | Complete seed-42 E confusion matrix. Rows are "
        "true labels and columns "
        "are predictions. The deployment seed was fixed before evaluation.",
        ":::figure nc_class_metrics | Class-wise precision, recall and F1 for all "
        "seed-42 E trials. "
        "These pooled scores are distinct from the mean of participant-specific macro F1 scores.",
        ":::figure nc_calibration | Seed-42 reliability plot and confidence-bin "
        "support. Confidence is "
        "the maximum normalized class probability; expected calibration error uses ten fixed bins. "
        "Softmax confidence does not guarantee correctness [@calibration].",
        f"The primary 70% target is {'met' if mean >= 0.7 else 'not met'}, "
        f"and the 80% stretch target is {'met' if mean >= 0.8 else 'not met'}. "
        "These conclusions use the three-seed complete-cohort mean. "
        "The historical ATCNet checkpoint reproduction remains 81.10%, and earlier "
        "locally trained fusion "
        "remains 56.52%. Differences against these historical models do not isolate "
        "an architectural cause "
        "because the new epoch convention, preprocessing and training procedure "
        "differ. A controlled "
        "ATCNet retraining under the new protocol was not performed.",
        "### F. Independent verification and deployment timing",
        "An independent audit recomputes confusion-derived accuracy, balanced "
        "accuracy, precision, recall, "
        "F1, specificity, negative predictive value, kappa and MCC from stored "
        "probabilities. It also "
        "checks calibration, every original E label and artifact flag, frozen "
        "weights, normalization "
        "inheritance, fixed refit epochs and the bootstrap aggregate. The "
        "development audit separately "
        "verifies all 222 completed fits without reading E. Source and artifact "
        "hashes link both audits "
        "to the exact experiment rather than to a later unrecorded model revision.",
        "CPU inference on Windows TensorFlow 2.20.0 and GPU inference on WSL "
        "TensorFlow 2.17.1 reproduce "
        "all 2,592 default-seed E predictions per runtime. Sequential replay "
        "verifies all 48 windows from "
        "the first E run for every participant, giving 432 replay windows per "
        "runtime. Replacing source "
        "annotation labels leaves probabilities and commands unchanged. The replay "
        "consumes only samples "
        "up to each completed window and maps left hand, right hand, feet and "
        "tongue to left, right, jump "
        "and duck. Signal accumulation requires four seconds; this delay is "
        "reported separately from computation.",
    ]
    blocks.append(
        table(
            "Measured replay decision-tick computation; acquisition excluded",
            ["Runtime", "p50 ms", "p95 ms"],
            [
                [name, f"{r['decision_tick_ms_p50']:.2f}", f"{r['decision_tick_ms_p95']:.2f}"]
                for name, r in (("CPU", cpu), ("GPU", gpu))
            ],
        )
    )
    blocks += [
        "Decision-tick timing includes consumed-sample filtering, buffers, quality "
        "checks, the current "
        "normalization/filter-bank transform, inference, policy and a game step. It "
        "excludes signal "
        "acquisition, loading, network transfer and rendering. The benchmark holds "
        "game time fixed to "
        "retain every trial; it is a computation/parity check, not a closed-loop "
        "human usability study.",
        "### G. Interpretation and untested extensions",
        "The completed study supports the selected pooled temporal recipe under a retrospective "
        "within-participant cross-session benchmark. Every participant contributes "
        "T records to shared "
        "training, so the results do not establish generalization to previously unseen people. "
        "No newly acquired hardware recordings or prospective online participants are included. "
        "Attention, TCN, filter-bank and adaptation operations are established "
        "methods; evidence here "
        "concerns their implemented combination and bounded comparisons, not a "
        "novel neural principle.",
        "A no-TCN ablation, alternative wavelet representation, bidirectional "
        "cross-attention, external "
        "pretraining, controlled ATCNet retraining and seed ensembles remain untested extensions. "
        "Future work should preserve an external or prospective evaluation protocol "
        "instead of repeatedly "
        "choosing models using this already observed E benchmark [@moabb; @smalln; @rules].",
    ]
    conclusion = (
        "## XIV. CONCLUSION\n\nNeuroRun provides a reproducible motor-imagery EEG "
        "study with preserved "
        "ATCNet and wavelet-CNN historical evidence and a completed locally trained "
        "pooled temporal-attention "
        "model. Across all nine BCI IV-2a participants and three fixed seeds, "
        f"the new model achieves {mean:.2%} mean participant balanced accuracy "
        f"and {f1:.2%} mean participant macro F1 on every E trial. "
        "T-only model selection, fixed final refit, complete-cohort freezing, "
        "independent metric audits, "
        "and CPU/GPU replay parity make the result traceable to the stored code and weights.\n\n"
        "The findings apply to retrospective within-participant cross-session "
        "decoding without new EEG "
        "hardware acquisition. Historical checkpoint comparisons retain their "
        "original input contracts; "
        "the new model does not establish unseen-person performance, clinical "
        "utility or a live closed-loop "
        "result. The next scientific step is a controlled external or prospective "
        "evaluation of the selected "
        "recipe and its untested architectural extensions."
    )
    source = re.sub(
        r"## XIII\. CONCLUSION\n.*?(?=\n\n### Data, code, and attribution)",
        lambda _: "\n\n".join(blocks) + "\n\n" + conclusion,
        source,
        count=1,
        flags=re.S,
    )
    source = source.replace(
        "Brain-computer interface, motor imagery, EEG, ATCNet, temporal convolutional network, "
        "discrete wavelet transform, feature fusion, reproducibility.",
        "Brain-computer interface, motor imagery, EEG, temporal attention, participant adaptation, "
        "ATCNet, wavelet analysis, reproducibility.",
    )
    (dest / "NeuroRun_Manuscript.md").write_text(source, encoding="utf-8")
    (dest / "revision_evidence.json").write_text(
        json.dumps(
            {
                "evaluation_sha256": digest,
                "previous_manuscript_sha256": sha256(previous / "NeuroRun_Manuscript.md"),
                "previous_pdf_sha256": sha256(ROOT / "output/pdf/NeuroRun_Research_Paper.pdf"),
                "script_sha256": sha256(__file__),
                "models": 27,
                "E_trials_per_seed": 2592,
                "mean_participant_ba_across_seeds": mean,
                "mean_participant_macro_f1_across_seeds": f1,
            },
            indent=2,
        )
        + "\n"
    )
    print(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", type=Path, default=ROOT / "artifacts/experiments/neurocross_mi/run_v1"
    )
    prepare(parser.parse_args().experiment.resolve())
