
# ============================================================
# B - BASELINE VISUALIZATION
# Random vs. Pretrained Weights
# ============================================================

import csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ============================================================
# SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "results" / "B_Baseline"

RESULT_DIR = (
    ROOT / "results" / "Report_Visualization" / "B_Baseline"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "ResNet50": "#2563EB",
    "Swin": "#EA580C",
    "ViT": "#16A34A"
}

MODELS = {
    "ResNet50": "resnet50",
    "Swin": "swin_tiny",
    "ViT": "vit_b16"
}

STYLES = {
    "pretrained": "-",
    "random": "--"
}

METRICS = [
    ("train_accuracy", "Training Accuracy", "Accuracy (%)"),
    ("val_accuracy", "Validation Accuracy", "Accuracy (%)"),
    ("train_loss", "Training Loss", "Loss"),
    ("val_loss", "Validation Loss", "Loss")
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False
})


# ============================================================
# LOAD RAW DATA
# ============================================================

results = {}

for model, prefix in MODELS.items():

    for initialization in ["pretrained", "random"]:

        file_path = (
            DATA_DIR
            / model
            / f"{prefix}_{initialization}_baseline"
            / "training_history.csv"
        )

        with open(file_path, "r", newline="", encoding="utf-8-sig") as file:

            rows = list(csv.DictReader(file))

        rows.sort(key=lambda row: int(row["epoch"]))

        results[(model, initialization)] = rows

        print(f"Loaded: {model} - {initialization}")
        print(f"Epochs: {len(rows)}")


# ============================================================
# LEGEND
# ============================================================

legend_elements = [

    Line2D(
        [0], [0],
        color=COLORS["ResNet50"],
        linewidth=2,
        label="ResNet50"
    ),

    Line2D(
        [0], [0],
        color=COLORS["Swin"],
        linewidth=2,
        label="Swin"
    ),

    Line2D(
        [0], [0],
        color=COLORS["ViT"],
        linewidth=2,
        label="ViT"
    ),

    Line2D(
        [0], [0],
        color="black",
        linestyle="-",
        label="Pretrained"
    ),

    Line2D(
        [0], [0],
        color="black",
        linestyle="--",
        label="Random"
    )
]


# ============================================================
# PLOT FUNCTION
# ============================================================

def plot_metric(ax, metric, title, ylabel):

    for (model, initialization), rows in results.items():

        epochs = [int(row["epoch"]) for row in rows]

        values = [float(row[metric]) for row in rows]

        ax.plot(
            epochs,
            values,
            color=COLORS[model],
            linestyle=STYLES[initialization],
            linewidth=1.8,
            marker="o",
            markersize=2.5
        )

    ax.set_title(title, fontweight="bold")

    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)

    ax.set_xlim(1, 20)
    ax.set_xticks([1, 5, 10, 15, 20])

    ax.grid(
        True,
        linestyle="--",
        alpha=0.25
    )

    if "accuracy" in metric:

        ax.set_ylim(0, 100)

    else:

        ax.set_ylim(bottom=0)


# ============================================================
# SAVE INDIVIDUAL FIGURES
# ============================================================

for metric, title, ylabel in METRICS:

    fig, ax = plt.subplots(figsize=(7, 4.5))

    plot_metric(ax, metric, title, ylabel)

    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=5,
        frameon=False
    )

    fig.tight_layout(rect=[0, 0.08, 1, 1])

    filename = title.lower().replace(" ", "_")

    fig.savefig(
        RESULT_DIR / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        RESULT_DIR / f"{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# COMBINED FIGURE
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(10, 7)
)

for ax, (metric, title, ylabel) in zip(
    axes.flat,
    METRICS
):

    plot_metric(ax, metric, title, ylabel)

fig.legend(
    handles=legend_elements,
    loc="lower center",
    ncol=5,
    frameon=False
)

fig.tight_layout(rect=[0, 0.06, 1, 1])

fig.savefig(
    RESULT_DIR / "baseline_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    RESULT_DIR / "baseline_comparison.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FINISHED
# ============================================================

print("=" * 60)
print("BASELINE VISUALIZATION COMPLETED")
print("=" * 60)
print(f"Results saved to: {RESULT_DIR}")
