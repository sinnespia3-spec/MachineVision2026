# ============================================================
# TEST ALL MODELS
# Oxford-IIIT Pet Dataset
# Baseline and Data Augmentation Experiments
# ============================================================

# Import libraries
import csv, time
from pathlib import Path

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
RESULT_DIR = ROOT / "results" / "Testing"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = RESULT_DIR / "test_results.csv"
FIGURE_PATH = RESULT_DIR / "test_comparison.png"

# Result folders to search: baselines, augmentation, Cutout
EXPERIMENT_FOLDERS = [
    "B_Baseline",
    "C1_Data_Augmentation",
    "C2_Cutout"
]
MODEL_NAMES = ["ResNet50", "Swin", "ViT"]

METHODS = {
    "random": "Random",
    "pretrained": "Pretrained",
    "colorjitter": "ColorJitter",
    "flip": "Flip",
    "cutout": "Cutout",
    "colorjitter_flip": "ColorJitter + Flip",
    "colorjitter_cutout": "ColorJitter + Cutout",
    "flip_cutout": "Flip + Cutout",
    "colorjitter_flip_cutout": "ColorJitter + Flip + Cutout"
}



# Test data: only resize and normalize, no random augmentation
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


# Model architecture - create models without downloading new weights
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
        raise ValueError(f"Unknown model: {model_name}")

    return model.to(DEVICE)


# Experiment name
def get_method(experiment):

    # Match the longest method names first
    for key in sorted(METHODS, key=len, reverse=True):

        if experiment.endswith("_" + key):
            return METHODS[key]

        if experiment.endswith("_" + key + "_baseline"):
            return METHODS[key]

    return experiment


# Find saved models
checkpoints = []

for folder in EXPERIMENT_FOLDERS:
    for model_name in MODEL_NAMES:
        model_folder = ROOT / "results" / folder / model_name

        for path in sorted(model_folder.glob("*/best_model.pth")):
            checkpoints.append({
                "task": folder,
                "model": model_name,
                "experiment": path.parent.name,
                "method": get_method(path.parent.name),
                "path": path
            })


# Sanity check: 6 baselines + 9 (C1) + 12 (C2) = 27 models
if len(checkpoints) != 27:
    raise RuntimeError(
        f"Expected 27 models, found {len(checkpoints)}"
    )

criterion = nn.CrossEntropyLoss()

# Test function
def evaluate(model):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    # Disable gradient calculations during testing
    with torch.inference_mode():

        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    test_loss = total_loss / total
    test_accuracy = 100.0 * correct / total

    return test_loss, test_accuracy


# Load pervious test results - avoid testing completed models again
results = []
if CSV_PATH.exists():
    with open(CSV_PATH, "r", newline="") as file:
        results = list(csv.DictReader(file))

completed = {
    (row["task"], row["model"], row["experiment"])
    for row in results
}


# Save results
FIELDNAMES = [
    "task",
    "model",
    "experiment",
    "method",
    "best_epoch",
    "test_loss",
    "test_accuracy",
    "time_seconds"
]


def save_results():

    # Save to a temporary before replacing
    temp_path = CSV_PATH.with_suffix(".tmp")
    with open(temp_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES
        )

        writer.writeheader()
        writer.writerows(results)

    temp_path.replace(CSV_PATH)


# Print settings
print("=" * 60)
print("TEST ALL MODELS")
print("=" * 60)
print("Device:", DEVICE)
print("Test images:", len(test_dataset))
print("Models found:", len(checkpoints))
print("Already completed:", len(completed))
print("=" * 60)


# Test all models that is not finished yet
for index, item in enumerate(checkpoints, start=1):
    key = (
        item["task"],
        item["model"],
        item["experiment"]
    )

    if key in completed:
        print(f"Skipping completed: {item['experiment']}")
        continue

    print()
    print(f"Model {index}/{len(checkpoints)}")
    print("Testing:", item["experiment"])

    start_time = time.time()

    # Create the correct model architecture
    model = create_model(item["model"])

    # Only load trusted local checkpoints
    checkpoint = torch.load(
        item["path"],
        map_location=DEVICE,
        weights_only=False
    )

    # Support different checkpoint formats
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        best_epoch = checkpoint.get("epoch", "")

    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        best_epoch = checkpoint.get("epoch", "")

    else:
        state_dict = checkpoint
        best_epoch = ""

    model.load_state_dict(state_dict)

    del checkpoint
    del state_dict

    # Evaluate on the independent test dataset
    test_loss, test_accuracy = evaluate(model)
    elapsed_time = time.time() - start_time

    # Save results after each completed model
    results.append({
        "task": item["task"],
        "model": item["model"],
        "experiment": item["experiment"],
        "method": item["method"],
        "best_epoch": best_epoch,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "time_seconds": elapsed_time
    })

    save_results()
    completed.add(key)

    print(f"Test loss:     {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.2f}%")
    print(f"Time:          {elapsed_time:.1f} seconds")
    print(f"Completed:     {len(completed)}/27")

    del model


# Visualize test results - grouped bars, one group per method, one bar per model
method_names = list(METHODS.values())

fig, ax = plt.subplots(figsize=(15, 7))
x = list(range(len(method_names)))
width = 0.25

for i, model_name in enumerate(MODEL_NAMES):
    accuracies = []

    for method in method_names:
        matching = [
            row for row in results
            if row["model"] == model_name
            and row["method"] == method
        ]

        if len(matching) != 1:
            raise RuntimeError(
                f"Expected one result for {model_name}: {method}"
            )

        accuracies.append(
            float(matching[0]["test_accuracy"])
        )

    # Shift each model's bars left/center/right of the group position
    positions = [
        value + (i - 1) * width
        for value in x
    ]
    ax.bar(
        positions,
        accuracies,
        width=width,
        label=model_name
    )

ax.set_title("Test Accuracy Comparison")
ax.set_ylabel("Test Accuracy (%)")
ax.set_xticks(x)
ax.set_xticklabels(method_names, rotation=30, ha="right")
ax.set_ylim(0, 100)
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(FIGURE_PATH, dpi=200)
plt.close(fig)

print()
print("=" * 60)
print("TESTING COMPLETED")
print("Results saved to:", CSV_PATH)
print("Figure saved to:", FIGURE_PATH)
print("=" * 60)