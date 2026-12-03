"""Plot current T-validation histories without reading any E recording."""

import json

import matplotlib

from neurorun.common import ROOT
from neurorun.models.fusion_bundle import MODELS

assert not (MODELS / "bnci_fusion_evaluation.json").exists(), (
    "Use final result plots after E evaluation"
)
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, axes = plt.subplots(3, 3, figsize=(12, 8), layout="constrained")
trained = 0
for subject, ax in enumerate(axes.ravel(), start=1):
    for variant, color in [("fusion", "#8165cc"), ("temporal", "#55aba5"), ("wavelet", "#dd995c")]:
        path = MODELS / f"training/fusion_A{subject:02d}_{variant}/selection/progress.json"
        if (MODELS / f"fusion_A{subject:02d}_{variant}.json").exists():
            trained += 1
        if path.exists():
            progress = json.loads(path.read_text())
            ax.plot(
                [r["epoch"] for r in progress["history"]],
                [r["val_balanced_accuracy"] * 100 for r in progress["history"]],
                label=variant,
                color=color,
                linewidth=1.4,
            )
    ax.axhline(25, color="#b0a5bd", linestyle=":", linewidth=1)
    ax.set(title=f"A{subject:02d}: T validation", xlabel="Epoch", ylabel="Balanced accuracy (%)")
    ax.set_ylim(0, 100)
    if ax.lines and ax.lines[0].get_label() in {"fusion", "temporal", "wavelet"}:
        ax.legend(fontsize=8, loc="lower right")
    else:
        ax.text(0.5, 0.5, "Training pending", transform=ax.transAxes, ha="center", color="#857b93")
fig.suptitle(
    f"T-only selection: {trained}/27 final bundles saved - E has not been evaluated",
    fontsize=13,
)
destination = ROOT / "reports/fusion/training_progress.png"
fig.savefig(destination, dpi=150)
plt.close(fig)
print(destination)
