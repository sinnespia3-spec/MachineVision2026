# ============================================================
# CLASSIFICATION ANALYSIS
# Hyperparameter Tuned Models
# Oxford-IIIT Pet Dataset
# ============================================================

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet
from torchvision.models import resnet50, swin_t, vit_b_16


# Settings
NUM_CLASSES = 37
BATCH_SIZE = 16
DEVICE = torch.device("cpu")

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "results" / "D_Hyperparameter_Tuning"

RESULT_DIR = (
    ROOT / "results" / "Testing" / "Classification_Analysis"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = ["ResNet50", "Swin", "ViT"]


# Test data - no augmentation
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_dataset = OxfordIIITPet(
    root=str(ROOT / "data"),
    split="test",
    target_types="category",
    transform=test_transform,
    download=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

class_names = test_dataset.classes


# Create model architecture
def create_model(model_name):

    if model_name == "ResNet50":

        model = resnet50(weights=None)
        model.fc = nn.Linear(
            model.fc.in_features, NUM_CLASSES
        )

    elif model_name == "Swin":

        model = swin_t(weights=None)
        model.head = nn.Linear(
            model.head.in_features, NUM_CLASSES
        )

    elif model_name == "ViT":

        model = vit_b_16(weights=None)
        model.heads.head = nn.Linear(
            model.heads.head.in_features, NUM_CLASSES
        )

    else:
        raise ValueError(model_name)

    return model.to(DEVICE)


# Evaluate model and collect predictions
def evaluate(model):

    model.eval()

    actual = []
    predicted = []
    confidence = []

    with torch.inference_mode():

        for index, (images, labels) in enumerate(
            test_loader, start=1
        ):

            images = images.to(DEVICE)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs, dim=1
            )

            scores, predictions = probabilities.max(dim=1)

            actual.extend(labels.tolist())
            predicted.extend(predictions.cpu().tolist())
            confidence.extend(scores.cpu().tolist())

            if index % 20 == 0 or index == len(test_loader):

                progress = 100 * len(actual) / len(test_dataset)

                print(
                    f"Progress: {progress:.1f}%",
                    flush=True
                )

    return (
        np.array(actual),
        np.array(predicted),
        np.array(confidence)
    )


# Calculate confusion matrix
def create_confusion_matrix(actual, predicted):

    matrix = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=int
    )

    np.add.at(matrix, (actual, predicted), 1)

    return matrix


# Calculate classification metrics
def calculate_metrics(matrix):

    true_positive = np.diag(matrix).astype(float)

    predicted_total = matrix.sum(axis=0)
    actual_total = matrix.sum(axis=1)

    precision = np.divide(
        true_positive,
        predicted_total,
        out=np.zeros(NUM_CLASSES),
        where=predicted_total != 0
    )

    recall = np.divide(
        true_positive,
        actual_total,
        out=np.zeros(NUM_CLASSES),
        where=actual_total != 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(NUM_CLASSES),
        where=(precision + recall) != 0
    )

    return precision, recall, f1


# Save confusion matrix figure
def plot_confusion_matrix(matrix, model_name):

    row_totals = matrix.sum(axis=1, keepdims=True)

    normalized = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix, dtype=float),
        where=row_totals != 0
    )

    fig, ax = plt.subplots(figsize=(14, 12))

    image = ax.imshow(
        normalized * 100,
        cmap="Blues",
        vmin=0,
        vmax=100
    )

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))

    ax.set_xticklabels(
        class_names,
        rotation=90,
        fontsize=7
    )

    ax.set_yticklabels(
        class_names,
        fontsize=7
    )

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"{model_name} - Confusion Matrix")

    fig.colorbar(image, ax=ax, label="Percentage (%)")

    plt.tight_layout()

    for extension in ["png", "pdf"]:

        fig.savefig(
            RESULT_DIR /
            f"{model_name}_confusion_matrix.{extension}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)


# Save examples of incorrect predictions
def plot_errors(actual, predicted, confidence, model_name):

    wrong_indices = np.where(actual != predicted)[0]

    if len(wrong_indices) == 0:
        return

    # Select up to six incorrect predictions
    # with the highest model confidence
    sorted_indices = wrong_indices[
        np.argsort(confidence[wrong_indices])[::-1]
    ]

    selected = sorted_indices[:6]

    fig, axes = plt.subplots(2, 3, figsize=(10, 7))

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    for ax in axes.flat:
        ax.axis("off")

    for ax, index in zip(axes.flat, selected):

        image, _ = test_dataset[int(index)]

        # Reverse normalization for visualization
        image = image * std + mean
        image = image.clamp(0, 1)
        image = image.permute(1, 2, 0).numpy()

        ax.imshow(image)

        ax.set_title(
            f"True: {class_names[actual[index]]}\n"
            f"Pred: {class_names[predicted[index]]}\n"
            f"Confidence: {confidence[index] * 100:.1f}%",
            fontsize=9
        )

    fig.suptitle(f"{model_name} - Incorrect Predictions")

    plt.tight_layout()

    for extension in ["png", "pdf"]:

        fig.savefig(
            RESULT_DIR /
            f"{model_name}_incorrect_predictions.{extension}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)


# Save CSV file
def save_csv(path, rows):

    if not rows:
        return

    with open(path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


# Summary results
summary = []

SUMMARY_PATH = RESULT_DIR / "classification_summary.csv"

# Resume completed models
if SUMMARY_PATH.exists():

    with open(
        SUMMARY_PATH, "r", newline="", encoding="utf-8"
    ) as file:

        summary = list(csv.DictReader(file))

completed = {row["model"] for row in summary}


# Test each tuned model
for model_name in MODEL_NAMES:

    if model_name in completed:

        print(f"Skipping completed: {model_name}")
        continue

    print()
    print("=" * 60)
    print("CLASSIFICATION ANALYSIS:", model_name)
    print("=" * 60)

    checkpoint_path = (
        MODEL_DIR / model_name / "best_model.pth"
    )

    model = create_model(model_name)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    if "model_state_dict" in checkpoint:

        state_dict = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:

        state_dict = checkpoint["state_dict"]

    else:

        state_dict = checkpoint

    model.load_state_dict(state_dict)

    del checkpoint
    del state_dict

    # Collect predictions
    actual, predicted, confidence = evaluate(model)

    # Calculate metrics
    matrix = create_confusion_matrix(actual, predicted)

    precision, recall, f1 = calculate_metrics(matrix)

    accuracy = np.mean(actual == predicted)

    # Save raw confusion matrix
    np.savetxt(
        RESULT_DIR / f"{model_name}_confusion_matrix.csv",
        matrix,
        delimiter=",",
        fmt="%d"
    )

    # Save predictions for future analysis
    prediction_rows = []

    for index in range(len(actual)):

        prediction_rows.append({
            "image_index": index,
            "true_class": class_names[actual[index]],
            "predicted_class": class_names[predicted[index]],
            "confidence": float(confidence[index]),
            "correct": int(actual[index] == predicted[index])
        })

    save_csv(
        RESULT_DIR / f"{model_name}_predictions.csv",
        prediction_rows
    )

    # Save metrics for each class
    class_rows = []

    for index, class_name in enumerate(class_names):

        class_rows.append({
            "class": class_name,
            "support": int(matrix[index].sum()),
            "correct": int(matrix[index, index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1_score": float(f1[index])
        })

    class_rows.sort(key=lambda row: row["recall"])

    save_csv(
        RESULT_DIR / f"{model_name}_class_metrics.csv",
        class_rows
    )

    # Create figures
    plot_confusion_matrix(matrix, model_name)

    plot_errors(
        actual,
        predicted,
        confidence,
        model_name
    )

    # Save overall metrics
    summary.append({
        "model": model_name,
        "test_accuracy": float(accuracy * 100),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "correct_predictions": int((actual == predicted).sum()),
        "incorrect_predictions": int((actual != predicted).sum())
    })

    save_csv(SUMMARY_PATH, summary)

    completed.add(model_name)

    print()
    print(f"Accuracy:        {accuracy * 100:.2f}%")
    print(f"Macro Precision: {precision.mean():.4f}")
    print(f"Macro Recall:    {recall.mean():.4f}")
    print(f"Macro F1:        {f1.mean():.4f}")

    print()
    print("Five classes with lowest recall:")

    for row in class_rows[:5]:

        print(
            f"{row['class']}: "
            f"{row['recall'] * 100:.2f}%"
        )

    print(f"Completed: {len(completed)}/3")

    del model


print()
print("=" * 60)
print("CLASSIFICATION ANALYSIS COMPLETED")
print("Results saved to:", RESULT_DIR)
print("=" * 60) 