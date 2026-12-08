# ============================================================
# BEST HYPERPARAMETER CONFIGURATIONS - TRAINING CURVES
# ============================================================

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


# Paths
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    ROOT / "results" / "D_Hyperparameter_Tuning"
)

RESULT_DIR = (
    ROOT / "results" / "Report_Visualization"
    / "D_Hyperparameter_Tuning"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# Models and colors
MODELS = {
    "ResNet50": "ResNet50",
    "Swin Tiny": "Swin",
    "ViT-B/16": "ViT"
}

COLORS = {
    "ResNet50": "#2563EB",
    "Swin Tiny": "#EA580C",
    "ViT-B/16": "#16A34A"
}


# Load training history for the best trial
def load_best_history(model_folder):

    folder = DATA_DIR / model_folder

    config_path = folder / "best_config.json"
    history_path = folder / "training_history.csv"

    # Load best configuration
    with open(config_path, "r") as file:

        config = json.load(file)

    best_trial = config["trial_id"]

    best_epoch = int(
        config.get("best_epoch", config.get("epoch"))
    )

    # Load training history
    with open(history_path, "r", newline="") as file:

        history = list(csv.DictReader(file))

    # Select only the best hyperparameter trial
    history = [
        row for row in history
        if row["trial_id"] == best_trial
    ]

    history.sort(key=lambda row: int(row["epoch"]))

    if not history:

        raise RuntimeError(
            f"No training history found for {best_trial}"
        )

    epochs = [int(row["epoch"]) for row in history]

    if len(epochs) != len(set(epochs)):

        raise RuntimeError(
            f"Duplicate epochs found for {best_trial}"
        )

    if best_epoch not in epochs:

        raise RuntimeError(
            f"Best epoch missing for {best_trial}"
        )

    return history, best_epoch, config


# Figure layout
fig, axes = plt.subplots(
    2, 2,
    figsize=(8, 6),
    sharex=True
)

METRICS = [
    ("train_accuracy", "Training Accuracy", "Accuracy (%)"),
    ("val_plain_accuracy", "Validation Accuracy", "Accuracy (%)"),
    ("train_loss", "Training Loss", "Loss"),
    ("val_plain_loss", "Validation Loss", "Loss")
]

max_epoch = 0


# Plot best trial for each model
for model_name, model_folder in MODELS.items():

    history, best_epoch, config = load_best_history(
        model_folder
    )

    epochs = [
        int(row["epoch"]) for row in history
    ]

    max_epoch = max(max_epoch, max(epochs))

    print()
    print("Model:", model_name)
    print("Trial:", config["trial_id"])
    print("Learning rate:", config["learning_rate"])
    print("Batch size:", config["batch_size"])
    print("Epochs:", epochs)
    print("Best epoch:", best_epoch)

    for ax, (metric, title, ylabel) in zip(
        axes.flat, METRICS
    ):

        values = [
            float(row[metric]) for row in history
        ]

        ax.plot(
            epochs,
            values,
            color=COLORS[model_name],
            marker="o",
            markersize=4,
            linewidth=1.8,
            label=model_name
        )

        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=10)

        ax.grid(alpha=0.25)

        if "accuracy" in metric:

            ax.set_ylim(0, 100)

        else:

            ax.set_ylim(bottom=0)


# Epoch labels
for ax in axes.flat:

    ax.set_xticks(range(1, max_epoch + 1))

    ax.tick_params(labelsize=9)

for ax in axes[1]:

    ax.set_xlabel("Epoch", fontsize=10)


# Shared legend
handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=3,
    fontsize=10,
    frameon=False
)

fig.tight_layout(rect=[0, 0.07, 1, 1])


# Save figures
for extension in ["png", "pdf"]:

    output_path = (
        RESULT_DIR /
        f"d_best_training_curves.{extension}"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("Saved:", output_path)

plt.close(fig)

print()
print("TRAINING CURVES COMPLETED")


