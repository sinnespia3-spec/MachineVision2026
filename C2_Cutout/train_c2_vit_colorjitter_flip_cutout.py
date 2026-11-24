# ============================================================
# VIT-B/16 - COLORJITTER + HORIZONTAL FLIP + CUTOUT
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
from torchvision.models import vit_b_16, ViT_B_16_Weights


# SETTINGS
SEED = 42
NUM_CLASSES = 37
BATCH_SIZE = 16
LEARNING_RATE = 0.0001

# Weight decay to reduce overfitting
WEIGHT_DECAY = 0.0001

MAX_EPOCHS = 20
PATIENCE = 5

# 32x32 pixel square with a 50% chance of being applied
CUTOUT_SIZE = 32
CUTOUT_PROBABILITY = 0.5

# 50% chance of flipping the image
FLIP_PROBABILITY = 0.5

DEVICE = torch.device("cpu")

# Separate folder so previous results are not overwritten
RESULT_DIR = Path(
    "results/c2_vit_colorjitter_flip_cutout"
)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_PATH = RESULT_DIR / "training_history.csv"
BEST_PATH = RESULT_DIR / "best_model.pth"
CHECKPOINT_PATH = RESULT_DIR / "last_checkpoint.pth"
CONFIG_PATH = RESULT_DIR / "config.json"


# REPRODUCIBILITY
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# CUTOUT

# Hide a random part of the image so the model learns
# to recognize the animal even when parts are missing
class Cutout:
    def __init__(self, size=32, p=0.5):
        self.size = size
        self.p = p

    def __call__(self, image):

        # Return the original image if Cutout is not applied
        if torch.rand(1).item() >= self.p:
            return image

        # Make a copy so the original image is not changed
        image = image.clone()

        _, height, width = image.shape

        # Choose a random center for the square
        center_y = torch.randint(
            0, height, (1,)
        ).item()

        center_x = torch.randint(
            0, width, (1,)
        ).item()

        half = self.size // 2

        # Clip the square if it reaches the image boundaries
        y1 = max(0, center_y - half)
        y2 = min(
            height,
            center_y + self.size - half
        )

        x1 = max(0, center_x - half)
        x2 = min(
            width,
            center_x + self.size - half
        )

        # Set all color channels to zero to create a black square
        image[:, y1:y2, x1:x2] = 0.0

        return image


# DATA AUGMENTATION

# Same ColorJitter settings as the ResNet50 experiment
color_jitter = transforms.ColorJitter(
    brightness=0.2,
    contrast=0.2,
    saturation=0.1,
    hue=0.02
)

normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

# Combine all three augmentation methods
# Randomly applied to both training and validation images
aug_transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.RandomHorizontalFlip(
        p=FLIP_PROBABILITY
    ),

    color_jitter,

    transforms.ToTensor(),

    # Apply Cutout before normalization to get a black square
    Cutout(
        size=CUTOUT_SIZE,
        p=CUTOUT_PROBABILITY
    ),

    normalize
])

# Validation without augmentation for comparison
plain_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    normalize
])


# Load the dataset with and without augmentation
aug_dataset = OxfordIIITPet(
    root="./data",
    split="trainval",
    target_types="category",
    transform=aug_transform,
    download=False
)

plain_dataset = OxfordIIITPet(
    root="./data",
    split="trainval",
    target_types="category",
    transform=plain_transform,
    download=False
)

# Same 70/30 split as the previous experiments
indices = torch.randperm(
    len(aug_dataset),
    generator=torch.Generator().manual_seed(SEED)
).tolist()

train_indices = indices[:2576]
val_indices = indices[2576:]

train_loader = DataLoader(
    Subset(aug_dataset, train_indices),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

# Use the same validation images with and without augmentation
val_aug_loader = DataLoader(
    Subset(aug_dataset, val_indices),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

val_plain_loader = DataLoader(
    Subset(plain_dataset, val_indices),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# SAVE EXPERIMENT SETTINGS
config = {
    "model": "vit_b_16",
    "weights": "ViT_B_16_Weights.DEFAULT",
    "seed": SEED,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "max_epochs": MAX_EPOCHS,
    "patience": PATIENCE,
    "augmentation": {
        "color_jitter": {
            "brightness": 0.2,
            "contrast": 0.2,
            "saturation": 0.1,
            "hue": 0.02
        },
        "horizontal_flip_probability": FLIP_PROBABILITY,
        "cutout_size": CUTOUT_SIZE,
        "cutout_probability": CUTOUT_PROBABILITY
    },
    "augmented_training": True,
    "augmented_validation": True,
    "plain_validation": True,
    "early_stopping_monitor": "val_aug_loss",
    "train_images": len(train_indices),
    "validation_images": len(val_indices)
}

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


# VIT-B/16 MODEL
resume = CHECKPOINT_PATH.exists()

if resume:

    # Check that the experiment settings have not changed
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            "Configuration file is missing."
        )

    saved_config = json.loads(
        CONFIG_PATH.read_text(encoding="utf-8")
    )

    if saved_config != config:
        raise RuntimeError(
            "Experiment settings do not match checkpoint."
        )

    # Only load trusted checkpoints
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    # No need to download pretrained weights when resuming
    model = vit_b_16(weights=None)

else:

    # Make sure previous results are not overwritten
    if (
        HISTORY_PATH.exists()
        or BEST_PATH.exists()
        or CONFIG_PATH.exists()
    ):
        raise FileExistsError(
            "Previous results exist without checkpoint. "
            "Use a new results folder."
        )

    model = vit_b_16(
        weights=ViT_B_16_Weights.DEFAULT
    )

# Change the ViT classification head to match the 37 pet breeds
model.heads.head = nn.Linear(
    model.heads.head.in_features,
    NUM_CLASSES
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# CHECKPOINT AND RESUME

# Resume training if it was interrupted so we don't have to start again
if resume:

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
            "Checkpoint exists but CSV history is missing."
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
            "CSV history does not match checkpoint."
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

# Same function for validation with and without augmentation
def evaluate(loader):

    model.eval()

    loss_sum = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss_sum += (
                loss.item() * labels.size(0)
            )

            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()

            total += labels.size(0)

    return (
        loss_sum / total,
        100 * correct / total
    )


# PRINT SETTINGS
print(
    "\n====== VIT COLORJITTER + FLIP + CUTOUT ======"
)
print("Device:", DEVICE)
print("Weights: ImageNet pretrained")
print("ColorJitter: Enabled")
print("HorizontalFlip probability:", FLIP_PROBABILITY)
print("Cutout size:", CUTOUT_SIZE)
print("Cutout probability:", CUTOUT_PROBABILITY)
print("Learning rate:", LEARNING_RATE)
print("Weight decay:", WEIGHT_DECAY)
print("Early stopping patience:", PATIENCE)
print("Starting epoch:", start_epoch + 1)
print("Results:", RESULT_DIR)
print("==========================================")


# TRAINING LOOP

# Do not continue if early stopping has already been reached
if wait >= PATIENCE:

    print("Early stopping already completed.")

else:

    try:

        for epoch in range(start_epoch, MAX_EPOCHS):

            start_time = time.time()

            model.train()

            train_loss_sum = 0.0
            train_correct = 0
            train_total = 0

            for images, labels in train_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()

                outputs = model(images)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                train_loss_sum += (
                    loss.item() * labels.size(0)
                )

                train_correct += (
                    outputs.argmax(dim=1) == labels
                ).sum().item()

                train_total += labels.size(0)

            train_loss = (
                train_loss_sum / train_total
            )

            train_accuracy = (
                100 * train_correct / train_total
            )

            # Validation with all three augmentation methods
            val_aug_loss, val_aug_accuracy = evaluate(
                val_aug_loader
            )

            # Validation without augmentation
            val_plain_loss, val_plain_accuracy = evaluate(
                val_plain_loader
            )

            # Use augmented validation loss for early stopping
            improved = val_aug_loss < best_loss

            # Save the best model and reset the patience counter
            if improved:

                best_loss = val_aug_loss
                wait = 0

                torch.save({
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "val_aug_loss": val_aug_loss,
                    "val_aug_accuracy": val_aug_accuracy,
                    "val_plain_loss": val_plain_loss,
                    "val_plain_accuracy": val_plain_accuracy
                }, BEST_PATH)

            else:

                wait += 1

            elapsed = time.time() - start_time

            # Save checkpoint to resume training later
            checkpoint_data = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_loss,
                "wait": wait,
                "python_rng_state": random.getstate(),
                "numpy_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state()
            }

            # Save to a temporary file first to protect the previous checkpoint
            temporary = (
                RESULT_DIR / "checkpoint_temp.pth"
            )

            torch.save(
                checkpoint_data,
                temporary
            )

            temporary.replace(CHECKPOINT_PATH)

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
            print(f"\nEpoch {epoch + 1}/{MAX_EPOCHS}")

            print(
                f"Train: {train_accuracy:.2f}% "
                f"| Loss: {train_loss:.4f}"
            )

            print(
                f"Validation ColorJitter + Flip + Cutout: "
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

            # Stop after 5 epochs without improvement
            if wait >= PATIENCE:
                print(
                    "Early stopping triggered "
                    f"at epoch {epoch + 1}"
                )
                break

    except KeyboardInterrupt:

        print(
            "\nTraining interrupted. "
            "Run the same script to resume."
        )

print("\nTraining finished!")
print("Results saved to:", RESULT_DIR)