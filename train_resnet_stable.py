
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet
from torchvision.models import resnet50, ResNet50_Weights
from tqdm.auto import tqdm


# ============================================================
# 1. SETTINGS
# ============================================================

SEED = 42
EPOCHS = 20
PATIENCE = 5
BATCH_SIZE = 16
LR = 0.0001
WEIGHT_DECAY = 0.0001

DEVICE = torch.device("cpu")

OUT = Path("results/resnet50_stable_training")
OUT.mkdir(parents=True, exist_ok=True)

HISTORY = OUT / "training_history.csv"
CHECKPOINT = OUT / "last_checkpoint.pth"
BEST = OUT / "best_model.pth"

SETTINGS = (
    EPOCHS,
    PATIENCE,
    BATCH_SIZE,
    LR,
    WEIGHT_DECAY
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# 2. CUTOUT AUGMENTATION
# ============================================================

class Cutout:
    def __init__(self, size=32):
        self.size = size

    def __call__(self, image):
        image = image.clone()

        _, h, w = image.shape

        y = random.randint(0, h - 1)
        x = random.randint(0, w - 1)

        half = self.size // 2

        y1 = max(0, y - half)
        y2 = min(h, y + half)

        x1 = max(0, x - half)
        x2 = min(w, x + half)

        image[:, y1:y2, x1:x2] = 0

        return image


# ============================================================
# 3. IMAGE TRANSFORMS
# ============================================================

normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    normalize,
    Cutout(size=32)
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    normalize
])


# ============================================================
# 4. LOAD DATASET
# ============================================================

train_data = OxfordIIITPet(
    root="./data",
    split="trainval",
    target_types="category",
    transform=train_transform,
    download=False
)

val_data = OxfordIIITPet(
    root="./data",
    split="trainval",
    target_types="category",
    transform=val_transform,
    download=False
)

# Same split as baseline experiments
generator = torch.Generator().manual_seed(SEED)

indices = torch.randperm(
    len(train_data),
    generator=generator
).tolist()

train_indices = indices[:2576]
val_indices = indices[2576:]

train_set = Subset(train_data, train_indices)
val_set = Subset(val_data, val_indices)

train_loader = DataLoader(
    train_set,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_set,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# 5. CREATE MODEL
# ============================================================

if CHECKPOINT.exists():

    print("Checkpoint found. Loading model without download.")

    model = resnet50(weights=None)

else:

    print("Loading pretrained ResNet50 weights...")

    model = resnet50(
        weights=ResNet50_Weights.DEFAULT
    )

# Replace original 1000-class head with 37-class head
model.fc = nn.Linear(
    model.fc.in_features,
    37
)

model = model.to(DEVICE)


# ============================================================
# 6. LOSS FUNCTION AND OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# 7. CHECKPOINT / RESUME
# ============================================================

start_epoch = 0
best_loss = float("inf")
bad_epochs = 0

if CHECKPOINT.exists():

    print("Loading previous checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    if checkpoint["settings"] != SETTINGS:
        raise ValueError(
            "Training settings have changed."
        )

    model.load_state_dict(
        checkpoint["model"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer"]
    )

    start_epoch = checkpoint["epoch"]
    best_loss = checkpoint["best_loss"]
    bad_epochs = checkpoint["bad_epochs"]

    random.setstate(
        checkpoint["python_rng"]
    )

    np.random.set_state(
        checkpoint["numpy_rng"]
    )

    torch.set_rng_state(
        checkpoint["torch_rng"]
    )

    if not HISTORY.exists():
        raise FileNotFoundError(
            "Checkpoint exists, but training history is missing."
        )

    with open(
        HISTORY,
        "r",
        newline="",
        encoding="utf-8"
    ) as f:
        rows = list(csv.reader(f))

    if not rows:
        raise ValueError("Training history is empty.")

    completed = [
        row for row in rows[1:]
        if row and int(row[0]) <= start_epoch
    ]

    if len(completed) != start_epoch:
        raise ValueError(
            "Training history does not match checkpoint."
        )

    # Remove any CSV rows beyond the saved checkpoint
    with open(
        HISTORY,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)
        writer.writerow(rows[0])
        writer.writerows(completed)

    print(f"Resuming from epoch {start_epoch + 1}")

else:

    if HISTORY.exists() or BEST.exists():
        raise FileExistsError(
            "Existing results found without a checkpoint. "
            "Check the results folder before starting."
        )

    with open(
        HISTORY,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
            "time_seconds"
        ])


# ============================================================
# 8. TRAINING / VALIDATION FUNCTION
# ============================================================

def run_epoch(loader, training):

    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    context = (
        torch.enable_grad()
        if training
        else torch.no_grad()
    )

    with context:

        for images, labels in tqdm(
            loader,
            desc="Training" if training else "Validation",
            unit="batch"
        ):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if training:
                optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            if training:
                loss.backward()
                optimizer.step()

            total_loss += (
                loss.item() * images.size(0)
            )

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    average_loss = total_loss / total
    accuracy = 100 * correct / total

    return average_loss, accuracy


# ============================================================
# 9. TRAINING INFORMATION
# ============================================================

print("\n========== RESNET50 STABLE TRAINING ==========")
print("Device:", DEVICE)
print("Model: ResNet50 Pretrained")
print("Training images:", len(train_set))
print("Validation images:", len(val_set))
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LR)
print("Weight decay:", WEIGHT_DECAY)
print("Maximum epochs:", EPOCHS)
print("Early stopping patience:", PATIENCE)
print("Augmentation: Flip, Rotation, Cutout")
print("Starting epoch:", start_epoch + 1)
print("Results folder:", OUT)
print("=============================================")


# ============================================================
# 10. TRAINING LOOP
# ============================================================

completed_epochs = start_epoch

try:

    if start_epoch >= EPOCHS:
        print("All epochs already completed.")

    elif bad_epochs >= PATIENCE:
        print("Early stopping was already activated.")

    else:

        for epoch in range(start_epoch, EPOCHS):

            start_time = time.time()

            # TRAINING
            train_loss, train_acc = run_epoch(
                train_loader,
                training=True
            )

            # VALIDATION
            val_loss, val_acc = run_epoch(
                val_loader,
                training=False
            )

            elapsed = time.time() - start_time

            # SAVE BEST MODEL
            if val_loss < best_loss:

                best_loss = val_loss
                bad_epochs = 0

                best_data = {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "val_loss": val_loss,
                    "val_accuracy": val_acc
                }

                temp_best = OUT / "best_temp.pth"
                torch.save(best_data, temp_best)
                temp_best.replace(BEST)

                print("Best model saved!")

            else:
                bad_epochs += 1

            # SAVE CHECKPOINT
            checkpoint_data = {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_loss": best_loss,
                "bad_epochs": bad_epochs,
                "settings": SETTINGS,
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state()
            }

            temp_checkpoint = OUT / "checkpoint_temp.pth"

            torch.save(
                checkpoint_data,
                temp_checkpoint
            )

            temp_checkpoint.replace(CHECKPOINT)

            completed_epochs = epoch + 1

            # SAVE HISTORY
            with open(
                HISTORY,
                "a",
                newline="",
                encoding="utf-8"
            ) as f:

                writer = csv.writer(f)

                writer.writerow([
                    epoch + 1,
                    train_loss,
                    train_acc,
                    val_loss,
                    val_acc,
                    elapsed
                ])

            # PRINT RESULTS
            print(f"\nEpoch {epoch + 1}/{EPOCHS}")
            print(f"Train loss: {train_loss:.4f}")
            print(f"Train accuracy: {train_acc:.2f}%")
            print(f"Val loss: {val_loss:.4f}")
            print(f"Val accuracy: {val_acc:.2f}%")
            print(f"Time: {elapsed:.1f} seconds")
            print(
                f"Early stopping counter: "
                f"{bad_epochs}/{PATIENCE}"
            )

            if bad_epochs >= PATIENCE:

                print("\nEarly stopping activated.")
                break

except KeyboardInterrupt:

    print("\nTraining interrupted.")
    print(f"Last completed epoch: {completed_epochs}")
    print("Run the same script again to resume.")


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n========== TRAINING FINISHED ==========")
print(f"Completed epochs: {completed_epochs}/{EPOCHS}")
print(f"Best validation loss: {best_loss:.4f}")
print("Results saved to:", OUT)
print("=======================================")
