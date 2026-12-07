
# ============================================================
# GENERATE TEST RESULTS README
# ============================================================

# Import libraries
import csv
from pathlib import Path

# File path
ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results" / "Testing"
CSV_PATH = RESULT_DIR / "test_results.csv"
README_PATH = RESULT_DIR / "README.md"

# Read the test results
with open(CSV_PATH, "r", encoding="utf-8", newline="") as file:
    results = list(csv.DictReader(file))

# Fixed order of rows and columns in the tables
MODELS = ["ResNet50", "Swin", "ViT"]
METHODS = [
    "Random",
    "Pretrained",
    "ColorJitter",
    "Flip",
    "Cutout",
    "ColorJitter + Flip",
    "ColorJitter + Cutout",
    "Flip + Cutout",
    "ColorJitter + Flip + Cutout"
]

# Organize the results
data = {
    (row["model"], row["method"]): row
    for row in results
}

# Sanity check: 3 models x 9 methods = 27 unique results
if len(results) != 27 or len(data) != 27:
    raise ValueError("Expected 27 unique test results.")

for model in MODELS:
    for method in METHODS:
        if (model, method) not in data:
            raise ValueError(f"Missing result: {model}, {method}")

# Generate markdown table - best value per model is bold
def create_table(metric, decimals, higher_is_better):
    best = {}
    for model in MODELS:
        values = [
            float(data[(model, method)][metric])
            for method in METHODS
        ]
        best[model] = (
            max(values) if higher_is_better else min(values)
        )

    lines = [
        "| Method | ResNet50 | Swin | ViT |",
        "|---|---:|---:|---:|"
    ]

    for method in METHODS:
        label = method
        if method in ["Random", "Pretrained"]:
            label += " baseline"

        row = [label]
        for model in MODELS:
            value = float(data[(model, method)][metric])
            formatted = f"{value:.{decimals}f}"
            if value == best[model]:
                formatted = f"**{formatted}**"
            row.append(formatted)

        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


# Main README text
content = f"""# Test Results

All {len(results)} models were evaluated on the Oxford-IIIT Pet test dataset containing 3,669 images.

## Test Accuracy (%)

{create_table("test_accuracy", 2, True)}

## Test Loss

{create_table("test_loss", 4, False)}

Bold values indicate the best observed result for each model.

## Visualization

![Test Accuracy Comparison](test_comparison.png)

## Original Data

- [Complete test results (CSV)](test_results.csv)
- [Test evaluation code](../../Testing/test_all_models.py)

Values in the tables are rounded for readability.
The original CSV file retains full numerical precision.

This README is automatically generated from the original CSV file.
"""

# Overall ranking of all runs by test accuracy
ranked_results = sorted(
    results,
    key=lambda row: float(row["test_accuracy"]),
    reverse=True
)

ranking_lines = [
    "## Overall Ranking",
    "",
    "All experiments ranked by test accuracy.",
    "",
    "| Rank | Model | Method | Best Epoch | Test Accuracy (%) | Test Loss | Test Time (s) |",
    "|---:|---|---|---:|---:|---:|---:|"
]

for rank, row in enumerate(ranked_results, start=1):

    model = row["model"]
    method = row["method"]
    epoch = row["best_epoch"]
    accuracy = float(row["test_accuracy"])
    loss = float(row["test_loss"])
    test_time = float(row["time_seconds"])

    ranking_lines.append(
        f"| {rank} | {model} | {method} | {epoch} | "
        f"{accuracy:.2f} | {loss:.4f} | {test_time:.1f} |"
    )

content += "\n\n" + "\n".join(ranking_lines) + "\n"

# Save README
README_PATH.write_text(content, encoding="utf-8")

# Print status
print("=" * 60)
print("README GENERATED")
print("=" * 60)
print("Results read:", len(results))
print("README saved to:", README_PATH)
print("Original CSV remains unchanged.")
print("=" * 60)
