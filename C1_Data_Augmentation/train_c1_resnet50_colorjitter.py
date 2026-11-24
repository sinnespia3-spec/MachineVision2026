# ============================================================
# RESNET50 - COLORJITTER
# Oxford-IIIT Pet Dataset
# 20 epochs - EARLY STOPPING
# ============================================================

# IMPORT LIBRARIES
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet
from torchvision.models import ResNet50_Weights, resnet50


# SETTINGS
SEED = 42
NUM_CLASSES = 37
BATCH_SIZE = 16
LEARNING_RATE = 0.0001

# Weight decay to reduce overfitting
WEIGHT_DECAY = 0.0001

MAX_EPOCHS = 20

# Stop training after 5 epochs without improvement
PATIENCE = 5
DEVICE = torch.device("cpu")

# Separate folder for the ColorJitter experiment
RESULT_DIR = Path("results/c1_resnet50_colorjitter")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_PATH = RESULT_DIR / "training_history.csv"
BEST_PATH = RESULT_DIR / "best_model.pth"
CHECKPOINT_PATH = RESULT_DIR / "last_checkpoint.pth"
CONFIG_PATH = RESULT_DIR / "config.json"


# REPRODUCIBILITY
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# DATA AUGMENTATION

# Randomly change the lighting and colors of the images
color_jitter = transforms.ColorJitter(
    brightness=0.2,
    contrast=0.2,
    saturation=0.1,
    hue=0.02
)

normalize = transforms.Normalize(
    [0.485, 0.456, 0.406],
    [0.229, 0.224, 0.225]
)

# Used for both training and augmented validation
aug_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    color_jitter,
    transforms.ToTensor(),
    normalize
])

# Without augmentation so we can compare with the baseline
plain_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    normalize
])


# Load the dataset with and without ColorJitter
trainval_aug = OxfordIIITPet(
    root="./data",
    split="trainval",
    target_types="category",
    transform=aug_transform,
    download=False
)

trainval_plain = OxfordIIITPet(
    root="./data",
    split="trainval",
    target_types="category",
    transform=plain_transform,
    download=False
)

# Use the same 70/30 split as in the baseline
indices = torch.randperm(
    len(trainval_aug),
    generator=torch.Generator().manual_seed(SEED)
).tolist()

train_indices = indices[:2576]
val_indices = indices[2576:]

train_loader = DataLoader(
    Subset(trainval_aug, train_indices),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

# Use the same validation images with and without augmentation
val_aug_loader = DataLoader(
    Subset(trainval_aug, val_indices),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

val_plain_loader = DataLoader(
    Subset(trainval_plain, val_indices),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# SAVE EXPERIMENT SETTINGS

# Keep track of the settings used for each experiment
config = {
    "model": "resnet50",
    "weights": "ResNet50_Weights.DEFAULT",
    "seed": SEED,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "max_epochs": MAX_EPOCHS,
    "patience": PATIENCE,
    "augmentation": (
        "ColorJitter(brightness=0.2, "
        "contrast=0.2, saturation=0.1, hue=0.02)"
    ),
    "training_and_validation_augmented": True,
    "early_stopping_monitor": "augmented_validation_loss",
    "additional_plain_validation": True,
    "train_images": len(train_indices),
    "val_images": len(val_indices)
}


# RESNET50 MODEL

if CHECKPOINT_PATH.exists():

    # Only load trusted checkpoints
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    # Make sure we continue training with the same settings
    if (
        not CONFIG_PATH.exists()
        or json.loads(
            CONFIG_PATH.read_text(encoding="utf-8")
        ) != config
    ):
        raise RuntimeError(
            "Configuration differs from saved checkpoint."
        )

    # No need to download pretrained weights when resuming
    model = resnet50(weights=None)

else:

    # Make sure previous results are not overwritten
    if (
        HISTORY_PATH.exists()
        or BEST_PATH.exists()
        or CONFIG_PATH.exists()
    ):
        raise FileExistsError(
            "Previous files exist without a checkpoint. "
            "Use a new result folder."
        )

    model = resnet50(
        weights=ResNet50_Weights.DEFAULT
    )

# Change the final layer to match the 37 pet breeds
model.fc = nn.Linear(
    model.fc.in_features,
    NUM_CLASSES
)

model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# CHECKPOINT AND RESUME

columns = [
    "epoch",
    "train_loss",
    "train_accuracy",
    "val_aug_loss",
    "val_aug_accuracy",
    "val_plain_loss",
    "val_plain_accuracy",
    "time_seconds"
]

# Resume training if it was interrupted so we don't have to start again
if CHECKPOINT_PATH.exists():

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    start_epoch = checkpoint["epoch"]
    best_loss = checkpoint["best_val_loss"]
    wait = checkpoint["wait"]

    # Restore the random states from the last checkpoint
    random.setstate(
        checkpoint["python_rng_state"]
    )

    np.random.set_state(
        checkpoint["numpy_rng_state"]
    )

    torch.set_rng_state(
        checkpoint["torch_rng_state"]
    )

    if not HISTORY_PATH.exists():
        raise FileNotFoundError(
            "Checkpoint exists but CSV is missing."
        )

    with HISTORY_PATH.open(
        newline="", encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))

    # Avoid duplicate results after restarting
    rows = [
        row for row in rows
        if int(row["epoch"]) <= start_epoch
    ]

    if len(rows) != start_epoch:
        raise RuntimeError(
            "CSV and checkpoint do not match."
        )

    with HISTORY_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=columns
        )
        writer.writeheader()
        writer.writerows(rows)

else:

    CONFIG_PATH.write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

    with HISTORY_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        csv.writer(file).writerow(columns)

    start_epoch = 0
    best_loss = float("inf")
    wait = 0


# VALIDATION FUNCTION

# Use the same function for both types of validation
def evaluate(loader):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += (
                loss.item() * labels.size(0)
            )

            correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()

            total += labels.size(0)

    return (
        total_loss / total,
        100 * correct / total
    )


# TRAINING LOOP

print(
    f"Starting C.I ResNet50 ColorJitter "
    f"on {DEVICE}"
)

print(
    f"Starting epoch: {start_epoch + 1}"
)

# Do not continue if early stopping has already been reached
if wait >= PATIENCE:
    print(
        "Early stopping already reached. "
        "No more training needed."
    )

else:
    for epoch in range(
        start_epoch, MAX_EPOCHS
    ):

        start = time.time()
        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += (
                loss.item() * labels.size(0)
            )

            correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()

            total += labels.size(0)

        train_loss = total_loss / total
        train_accuracy = (
            100 * correct / total
        )

        # Validation with ColorJitter
        val_aug_loss, val_aug_accuracy = (
            evaluate(val_aug_loader)
        )

        # Validation without ColorJitter
        val_plain_loss, val_plain_accuracy = (
            evaluate(val_plain_loader)
        )

        # Use augmented validation loss for early stopping
        improved = val_aug_loss < best_loss

        # Save the best model and reset the patience counter
        if improved:
            best_loss = val_aug_loss
            wait = 0

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": (
                    model.state_dict()
                ),
                "val_aug_loss": val_aug_loss,
                "val_aug_accuracy": (
                    val_aug_accuracy
                ),
                "val_plain_loss": val_plain_loss,
                "val_plain_accuracy": (
                    val_plain_accuracy
                )
            }, BEST_PATH)

        else:
            wait += 1

        elapsed = time.time() - start

        # Save checkpoint to resume training later
        checkpoint_data = {
            "epoch": epoch + 1,
            "model_state_dict": (
                model.state_dict()
            ),
            "optimizer_state_dict": (
                optimizer.state_dict()
            ),
            "best_val_loss": best_loss,
            "wait": wait,
            "python_rng_state": (
                random.getstate()
            ),
            "numpy_rng_state": (
                np.random.get_state()
            ),
            "torch_rng_state": (
                torch.get_rng_state()
            )
        }

        # Save to a temporary file first to protect the previous checkpoint
        temporary = (
            RESULT_DIR / "checkpoint_temp.pth"
        )

        torch.save(
            checkpoint_data, temporary
        )

        temporary.replace(
            CHECKPOINT_PATH
        )

        # Save both validation results for comparison later
        with HISTORY_PATH.open(
            "a", newline="", encoding="utf-8"
        ) as file:
            csv.writer(file).writerow([
                epoch + 1,
                train_loss,
                train_accuracy,
                val_aug_loss,
                val_aug_accuracy,
                val_plain_loss,
                val_plain_accuracy,
                elapsed
            ])

        # Print results
        print(
            f"Epoch {epoch + 1}/{MAX_EPOCHS}"
        )

        print(
            f"Train: {train_accuracy:.2f}% "
            f"| Loss: {train_loss:.4f}"
        )

        print(
            f"Validation ColorJitter: "
            f"{val_aug_accuracy:.2f}% "
            f"| Loss: {val_aug_loss:.4f}"
        )

        print(
            f"Validation normal: "
            f"{val_plain_accuracy:.2f}% "
            f"| Loss: {val_plain_loss:.4f}"
        )

        print(
            f"Time: {elapsed:.1f} seconds"
        )

        if improved:
            print("Best model saved!")

        # Stop if validation loss has not improved for 5 epochs
        if wait >= PATIENCE:
            print(
                "Early stopping triggered "
                f"at epoch {epoch + 1}"
            )
            break

print("Training finished!")
print("Results saved to:", RESULT_DIR)