import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# Paths
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "results" / "D_Hyperparameter_Tuning"

RESULT_DIR = (
    ROOT / "results" / "Report_Visualization"
    / "D_Hyperparameter_Tuning"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# Models and hyperparameters
MODELS = {
    "ResNet50": "ResNet50",
    "Swin Tiny": "Swin",
    "ViT-B/16": "ViT"
}

LEARNING_RATES = [
    1e-5,
    5e-5,
    1e-4,
    5e-4,
    1e-3
]

BATCH_SIZES = [8, 16, 32]

LR_LABELS = [
    "1e-5",
    "5e-5",
    "1e-4",
    "5e-4",
    "1e-3"
]


# Read tuning results
def load_results(model_folder):

    csv_path = (
        DATA_DIR / model_folder / "tuning_results.csv"
    )

    accuracy = np.full((5, 3), np.nan)
    loss = np.full((5, 3), np.nan)

    seen = set()

    with open(csv_path, newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            lr = float(row["learning_rate"])
            batch = int(row["batch_size"])

            i = LEARNING_RATES.index(lr)
            j = BATCH_SIZES.index(batch)

            if (lr, batch) in seen:
                raise ValueError(
                    f"Duplicate configuration in {model_folder}"
                )

            seen.add((lr, batch))

            accuracy[i, j] = float(
                row["val_plain_accuracy"]
            )

            loss[i, j] = float(
                row["val_plain_loss"]
            )

    if (
        len(seen) != 15
        or not np.isfinite(accuracy).all()
        or not np.isfinite(loss).all()
    ):
        raise ValueError(
            f"Incomplete results for {model_folder}"
        )

    return accuracy, loss


# Load all models
results = {}

for model_name, folder in MODELS.items():

    results[model_name] = load_results(folder)

    print(f"{model_name}: 15 configurations loaded")


# Shared color scales
all_accuracy = np.concatenate([
    values[0].flatten()
    for values in results.values()
])

all_loss = np.concatenate([
    values[1].flatten()
    for values in results.values()
])

accuracy_min = all_accuracy.min()
accuracy_max = all_accuracy.max()

loss_min = all_loss.min()
loss_max = all_loss.max()


# Create heatmap
def draw_heatmap(
    ax, data, title, cmap, vmin, vmax, decimals
):

    image = ax.imshow(
        data,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        aspect="auto"
    )

    ax.set_title(title, fontsize=11)

    ax.set_xticks(range(len(BATCH_SIZES)))
    ax.set_xticklabels(BATCH_SIZES)

    ax.set_yticks(range(len(LEARNING_RATES)))
    ax.set_yticklabels(LR_LABELS)

    ax.set_xlabel("Batch size")
    ax.set_ylabel("Learning rate")

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):

            value = data[i, j]

            red, green, blue, _ = image.cmap(
                image.norm(value)
            )

            brightness = (
                0.299 * red
                + 0.587 * green
                + 0.114 * blue
            )

            text_color = (
                "white" if brightness < 0.5 else "black"
            )

            ax.text(
                j,
                i,
                f"{value:.{decimals}f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9
            )

    return image


# Create combined figure
fig, axes = plt.subplots(
    3,
    2,
    figsize=(8, 9),
    constrained_layout=True
)

for i, (model_name, values) in enumerate(results.items()):

    accuracy, loss = values

    accuracy_image = draw_heatmap(
        axes[i, 0],
        accuracy,
        f"{model_name} - Accuracy",
        "RdYlGn",
        accuracy_min,
        accuracy_max,
        2
    )

    loss_image = draw_heatmap(
        axes[i, 1],
        loss,
        f"{model_name} - Loss",
        "RdYlGn_r",
        loss_min,
        loss_max,
        3
    )


# Shared colorbars
fig.colorbar(
    accuracy_image,
    ax=axes[:, 0],
    label="Validation accuracy (%)",
    shrink=0.85
)

fig.colorbar(
    loss_image,
    ax=axes[:, 1],
    label="Validation loss",
    shrink=0.85
)


# Save figure
fig.savefig(
    RESULT_DIR / "d_hyperparameter_heatmaps.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    RESULT_DIR / "d_hyperparameter_heatmaps.pdf",
    bbox_inches="tight"
)

plt.close(fig)

print("\nHeatmaps saved to:")
print(RESULT_DIR)
