# ============================================================
# C2 - Cutout
# 4 variants
# ============================================================

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "results" / "C2_Cutout"
RESULT_DIR = (ROOT / "results" / "Report_Visualization" / "C2_Cutout")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Models
MODELS = {
    "ResNet50": "resnet50",
    "Swin": "swin",
    "ViT": "vit",
}

MODEL_NAMES = {
    "ResNet50": "ResNet50",
    "Swin": "Swin Tiny",
    "ViT": "ViT-B/16",
}

# Augmentation methods
METHODS = {
    "Cutout": "cutout",
    "ColorJitter + Cutout": "colorjitter_cutout",
    "Flip + Cutout": "flip_cutout",
    "ColorJitter + Flip + Cutout": "colorjitter_flip_cutout",
}

COLORS = {
    "Cutout": "#9333EA",
    "ColorJitter + Cutout": "#2563EB",
    "Flip + Cutout": "#EA580C",
    "ColorJitter + Flip + Cutout": "#16A34A",
}

# Read training history
def load_history(model, method):
    prefix = MODELS[model]
    suffix = METHODS[method]
    path = (
        DATA_DIR / model
        / f"c2_{prefix}_{suffix}"
        / "training_history.csv"
    )

    with open(path, encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    return sorted(
        rows,
        key=lambda row: int(row["epoch"])
    )


# Figure settings
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
})

fig, axes = plt.subplots(
    3, 2,
    figsize=(8, 9),
    sharex=True
)

max_epoch = 0

# Create plots
for i, model in enumerate(MODELS):
    for method in METHODS:
        history = load_history(model, method)
        epochs = [
            int(row["epoch"]) for row in history
        ]

        accuracy = [
            float(row["val_plain_accuracy"])
            for row in history
        ]

        loss = [
            float(row["val_plain_loss"])
            for row in history
        ]

        max_epoch = max(max_epoch, max(epochs))

        # Validation accuracy
        axes[i, 0].plot(
            epochs,
            accuracy,
            color=COLORS[method],
            marker="o",
            markersize=3,
            linewidth=1.5
        )

        # Validation loss
        axes[i, 1].plot(
            epochs,
            loss,
            color=COLORS[method],
            marker="o",
            markersize=3,
            linewidth=1.5
        )

    axes[i, 0].set_title(f"{MODEL_NAMES[model]} - Accuracy")
    axes[i, 1].set_title(f"{MODEL_NAMES[model]} - Loss")
    axes[i, 0].set_ylabel("Accuracy (%)")
    axes[i, 1].set_ylabel("Loss")
    axes[i, 0].set_ylim(0, 100)
    axes[i, 1].set_ylim(bottom=0)

    for ax in axes[i]:
        ax.grid(True, alpha=0.25)

# Use the same loss scale in all three loss plots, so they can be compared
max_loss = max(
    ax.get_ylim()[1] for ax in axes[:, 1]
)
for ax in axes[:, 1]:
    ax.set_ylim(0, max_loss)

# Epoch axis
for ax in axes.flat:
    ax.set_xlim(1, max_epoch + 0.3)
    ax.set_xticks(range(1, max_epoch + 1, 2))

axes[2, 0].set_xlabel("Epoch")
axes[2, 1].set_xlabel("Epoch")

# Shared legend
legend_handles = [
    Line2D(
        [0], [0],
        color=COLORS[method],
        marker="o",
        linewidth=1.5,
        label=method
    )
    for method in METHODS
]

fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=2,
    frameon=False
)

fig.tight_layout(rect=[0, 0.08, 1, 1])

# Save figure
fig.savefig(
    RESULT_DIR / "c2_cutout_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    RESULT_DIR / "c2_cutout_comparison.pdf",
    bbox_inches="tight"
)

plt.close(fig)

print("C2 visualization completed.")
print(f"Results saved in: {RESULT_DIR}")