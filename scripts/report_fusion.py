"""Plot measured training curves and branch comparisons without changing models."""

import json

import matplotlib
import numpy as np

from neurorun.common import ROOT
from neurorun.models.fusion_bundle import MODELS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

out = ROOT / "reports/fusion"
out.mkdir(parents=True, exist_ok=True)
report = json.loads((MODELS / "bnci_fusion_evaluation.json").read_text())
registry = json.loads((MODELS / "bnci_fusion_registry.json").read_text())
rows = sorted(report["per_subject"], key=lambda row: row["subject"])
fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout="constrained")
for ax, row in zip(axes.ravel(), rows, strict=False):
    subject = row["subject"]
    path = MODELS / f"training/fusion_A{subject:02d}_fusion/selection/progress.json"
    progress = json.loads(path.read_text())
    history = progress["history"]
    ax.plot(
        [r["epoch"] for r in history],
        [r["val_balanced_accuracy"] * 100 for r in history],
        color="#8165cc",
    )
    ax.axvline(progress["best_epoch"], color="#dd995c", linestyle="--")
    ax.axhline(25, color="#b0a5bd", linestyle=":")
    ax.set(
        title=f"A{subject:02d}: T validation only", xlabel="Epoch", ylabel="Balanced accuracy (%)"
    )
    ax.set_ylim(0, 100)
for ax in axes.ravel()[len(rows) :]:
    ax.set_visible(False)
fig.savefig(out / "training_curves.png", dpi=160)
plt.close(fig)
pilot = json.loads(
    (MODELS / "training/fusion_A01_fusion/selection/progress.json").read_text()
)
fig, ax = plt.subplots(figsize=(8, 2.6), layout="constrained")
ax.plot(
    [r["epoch"] for r in pilot["history"]],
    [r["val_balanced_accuracy"] * 100 for r in pilot["history"]],
    color="#8165cc",
    label="A01: T run 6 validation",
)
ax.axvline(pilot["best_epoch"], color="#dd995c", linestyle="--", label="Selected epoch")
ax.axhline(25, color="#b0a5bd", linestyle=":", label="Four-class chance")
ax.set(xlabel="Epoch", ylabel="Balanced accuracy (%)", ylim=(0, 100))
ax.legend(loc="lower right", fontsize=8)
fig.savefig(out / "pilot_T_curve.png", dpi=180)
plt.close(fig)
variants = list(report["by_variant"])
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
bars = ax.bar(
    variants,
    [report["by_variant"][v]["mean_balanced_accuracy"] * 100 for v in variants],
    color=["#8165cc", "#55aba5", "#dd995c"][: len(variants)],
)
ax.bar_label(bars, fmt="%.2f%%", padding=4)
ax.axhline(25, color="#b0a5bd", linestyle=":", label="Four-class chance")
ax.set(
    ylim=(0, 100),
    ylabel="Mean participant balanced accuracy (%)",
    title="Session E: same participants, fixed T-only selection",
)
ax.legend()
fig.savefig(out / "branch_comparison.png", dpi=160)
plt.close(fig)
matrix = np.sum([r["confusion_matrix"] for r in rows], axis=0)
fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
ax.imshow(matrix / matrix.sum(axis=1, keepdims=True), cmap="Purples", vmin=0, vmax=1)
labels = ["Left", "Right", "Feet", "Tongue"]
ax.set_xticks(range(4), labels)
ax.set_yticks(range(4), labels)
ax.set(xlabel="Predicted class", ylabel="Recorded class", title="NeuroWaveFusion: all E trials")
for i in range(4):
    for j in range(4):
        ax.text(
            j,
            i,
            str(matrix[i, j]),
            ha="center",
            va="center",
            color="white" if matrix[i, j] / matrix[i].sum() > 0.5 else "#352543",
        )
fig.savefig(out / "confusion_matrix.png", dpi=160)
plt.close(fig)
own = sorted(
    [m for m in registry["bundles"] if m["variant"] == "fusion"],
    key=lambda metadata: metadata["subject"],
)
devices = [m["device"] for m in own]
lines = [
    "# نتائج NeuroWaveFusion المتدرّب من الصفر",
    "",
    f"متوسط الدقة المتوازنة للأربع فئات: **{report['mean_balanced_accuracy']:.2%}**.",
    f"المشاركون: {report['participants']}؛ تجارب E: {report['trials']}.",
    "",
    "| الفرع | متوسط الدقة المتوازنة |",
    "|---|---|",
    *[f"| {v} | {report['by_variant'][v]['mean_balanced_accuracy']:.2%} |" for v in variants],
    "",
    "الأوزان بدأت عشوائيًا، والاختيار والتطبيع من T فقط. نتائج E للـbenchmark",
    "كانت معروفة من موديلات سابقة، لذلك لا ندّعي اختبارًا أعمى جديدًا.",
    "",
    "| المشارك | دقة E | تحقق T | epochs المختارة |",
    "|---|---|---|---|",
    *[
        f"| A{m['subject']:02d} | {r['balanced_accuracy']:.2%} | "
        f"{m['validation']['balanced_accuracy']:.2%} | {m['selected_epochs']} |"
        for m, r in zip(own, rows, strict=True)
    ],
    "",
    "راجع ملفات metadata لمعرفة جهاز التدريب لكل مشارك؛ لا نفترض استخدام GPU لكل الموديلات.",
    "",
    "![منحنيات تحقق T](training_curves.png)",
    "![مقارنة الفروع](branch_comparison.png)",
    "![مصفوفة التصنيف](confusion_matrix.png)",
]
(out / "RESULTS_AR.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Measured plots and Arabic summary created: {out}")
