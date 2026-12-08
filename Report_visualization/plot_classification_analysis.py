import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# Paths
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    ROOT / "results" / "Testing"
    / "Classification_Analysis"
)

RESULT_DIR = (
    ROOT / "results" / "Report_Visualization"
    / "Classification_Analysis"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# Models
MODELS = {
    "ResNet50": "ResNet50",
    "Swin Tiny": "Swin",
    "ViT-B/16": "ViT"
}

TOP_N = 10


# Load recall values
recall_data = {}

for model_name, file_name in MODELS.items():

    csv_path = DATA_DIR / f"{file_name}_class_metrics.csv"

    with open(csv_path, newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        recall_data[model_name] = {
            row["class"]: float(row["recall"]) * 100
            for row in reader
        }


# Check that all models contain the same classes
classes = list(recall_data["ResNet50"].keys())

for model_name in MODELS:

    if set(recall_data[model_name]) != set(classes):
        raise ValueError(
            f"Class mismatch for {model_name}"
        )

if len(classes) != 37:
    raise ValueError("Expected 37 classes")


# Calculate average recall for each breed
average_recall = {
    breed: np.mean([
        recall_data[model][breed]
        for model in MODELS
    ])
    for breed in classes
}


# Select the 10 most challenging breeds
selected_classes = sorted(
    classes,
    key=lambda breed: average_recall[breed]
)[:TOP_N]


# Create heatmap data
heatmap_data = np.array([
    [
        recall_data[model][breed]
        for model in MODELS
    ]
    for breed in selected_classes
])


# Create figure
fig, ax = plt.subplots(figsize=(6.5, 4.5))

heatmap = ax.imshow(
    heatmap_data,
    cmap="RdYlGn",
    vmin=0,
    vmax=100,
    aspect="auto"
)


# Axis labels
ax.set_xticks(range(len(MODELS)))
ax.set_xticklabels(MODELS.keys(), fontsize=10)

ax.set_yticks(range(TOP_N))
ax.set_yticklabels(selected_classes, fontsize=9)

ax.xaxis.tick_top()

ax.tick_params(axis="both", length=0)


# Display recall values
for i in range(TOP_N):

    for j in range(len(MODELS)):

        value = heatmap_data[i, j]

        rgba = heatmap.cmap(heatmap.norm(value))

        brightness = (
            0.299 * rgba[0]
            + 0.587 * rgba[1]
            + 0.114 * rgba[2]
        )

        text_color = (
            "black" if brightness > 0.5 else "white"
        )

        ax.text(
            j,
            i,
            f"{value:.1f}",
            ha="center",
            va="center",
            fontsize=10,
            color=text_color
        )


# Cell borders
ax.set_xticks(
    np.arange(-0.5, len(MODELS), 1),
    minor=True
)

ax.set_yticks(
    np.arange(-0.5, TOP_N, 1),
    minor=True
)

ax.grid(
    which="minor",
    color="white",
    linewidth=1.5
)

ax.tick_params(which="minor", length=0)


# Colorbar
colorbar = fig.colorbar(
    heatmap,
    ax=ax,
    fraction=0.046,
    pad=0.04
)

colorbar.set_label("Recall (%)", fontsize=10)


# Save figures
fig.tight_layout()

fig.savefig(
    RESULT_DIR / "breed_recall_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    RESULT_DIR / "breed_recall_heatmap.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# Print selected classes
print("\n10 classes with lowest average recall:\n")

for breed in selected_classes:

    print(
        f"{breed}: "
        f"{average_recall[breed]:.2f}%"
    )

print(f"\nFigures saved to:\n{RESULT_DIR}")
