# ============================================================
# TEST HYPERPARAMETER TUNED MODELS
# Oxford-IIIT Pet Dataset
# ============================================================

import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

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

RESULT_DIR = ROOT / "results" / "Testing"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = RESULT_DIR / "tuned_test_results.csv"

MODEL_NAMES = ["ResNet50", "Swin", "ViT"]


# Test data - no random augmentation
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
        raise ValueError(f"Unknown model: {model_name}")

    return model.to(DEVICE)


# Check that all required files exist
for model_name in MODEL_NAMES:

    model_folder = MODEL_DIR / model_name

    for filename in ["best_model.pth", "best_config.json"]:

        path = model_folder / filename

        if not path.is_file():
            raise FileNotFoundError(path)


# Loss function
criterion = nn.CrossEntropyLoss()


# Test function
def evaluate(model):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():

        for batch_index, (images, labels) in enumerate(
            test_loader, start=1
        ):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            # Print testing progress
            if (
                batch_index % 20 == 0
                or batch_index == len(test_loader)
            ):

                progress = 100.0 * total / len(test_dataset)

                print(
                    f"Progress: {total}/{len(test_dataset)} "
                    f"images ({progress:.1f}%)",
                    flush=True
                )

    test_loss = total_loss / total
    test_accuracy = 100.0 * correct / total

    return test_loss, test_accuracy


# Load previous results to avoid repeated testing
results = []

if CSV_PATH.exists():

    with open(CSV_PATH, "r", newline="") as file:
        results = list(csv.DictReader(file))

completed = {
    row["model"] for row in results
}


# CSV columns
FIELDNAMES = [
    "task",
    "model",
    "experiment",
    "method",
    "trial_id",
    "learning_rate",
    "batch_size",
    "weight_decay",
    "best_epoch",
    "val_plain_loss",
    "val_plain_accuracy",
    "test_loss",
    "test_accuracy",
    "time_seconds"
]


# Save results after each completed model
def save_results():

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
print("TEST HYPERPARAMETER TUNED MODELS")
print("=" * 60)
print("Device:", DEVICE)
print("Test images:", len(test_dataset))
print("Test batch size:", BATCH_SIZE)
print("Models found:", len(MODEL_NAMES))
print("Already completed:", len(completed))
print("=" * 60)


# Test all three tuned models
for index, model_name in enumerate(
    MODEL_NAMES, start=1
):

    if model_name in completed:

        print(f"Skipping completed: {model_name}")
        continue

    print()
    print("=" * 60)
    print(f"Model {index}/{len(MODEL_NAMES)}")
    print("Testing:", model_name)
    print("=" * 60)

    model_folder = MODEL_DIR / model_name

    checkpoint_path = model_folder / "best_model.pth"
    config_path = model_folder / "best_config.json"

    # Load best hyperparameter configuration
    with open(config_path, "r") as file:
        config = json.load(file)

    best_epoch = config.get(
        "best_epoch", config.get("epoch")
    )

    print("Learning rate:", config["learning_rate"])
    print("Training batch size:", config["batch_size"])
    print("Weight decay:", config["weight_decay"])
    print("Best epoch:", best_epoch)
    print("Validation accuracy:", config["val_plain_accuracy"])
    print("Validation loss:", config["val_plain_loss"])
    print()

    start_time = time.time()

    # Create model
    model = create_model(model_name)

    # Load trusted local checkpoint
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    # Support different checkpoint formats
    if "model_state_dict" in checkpoint:

        state_dict = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:

        state_dict = checkpoint["state_dict"]

    else:

        state_dict = checkpoint

    # Check checkpoint epoch if available
    checkpoint_epoch = checkpoint.get("epoch")

    if (
        checkpoint_epoch is not None
        and best_epoch is not None
        and int(checkpoint_epoch) != int(best_epoch)
    ):

        raise RuntimeError(
            f"Checkpoint epoch mismatch for {model_name}"
        )

    model.load_state_dict(state_dict)

    del checkpoint
    del state_dict

    # Evaluate model on independent test data
    test_loss, test_accuracy = evaluate(model)

    elapsed_time = time.time() - start_time

    # Store results
    results.append({
        "task": "D_Hyperparameter_Tuning",
        "model": model_name,
        "experiment": model_folder.name,
        "method": "Hyperparameter Tuning",
        "trial_id": config["trial_id"],
        "learning_rate": config["learning_rate"],
        "batch_size": config["batch_size"],
        "weight_decay": config["weight_decay"],
        "best_epoch": best_epoch,
        "val_plain_loss": config["val_plain_loss"],
        "val_plain_accuracy": config["val_plain_accuracy"],
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "time_seconds": elapsed_time
    })

    save_results()

    completed.add(model_name)

    print()
    print(f"Test loss:     {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.2f}%")
    print(f"Time:          {elapsed_time:.1f} seconds")
    print(f"Completed:     {len(completed)}/3")

    del model


# Final summary
print()
print("=" * 60)
print("TESTING COMPLETED")
print("=" * 60)

for row in results:

    print(
        f"{row['model']}: "
        f"Accuracy = {float(row['test_accuracy']):.2f}% | "
        f"Loss = {float(row['test_loss']):.4f}"
    )

print()
print("Results saved to:", CSV_PATH)
print("=" * 60)