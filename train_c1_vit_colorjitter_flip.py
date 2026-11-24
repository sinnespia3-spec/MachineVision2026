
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


# ==========================================
# 1. SETTINGS
# ==========================================

SEED = 42
NUM_CLASSES = 37
BATCH_SIZE = 16
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001
MAX_EPOCHS = 20
PATIENCE = 5

DEVICE = torch.device("cpu")

RESULT_DIR = Path("results/c1_vit_colorjitter_flip")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_PATH = RESULT_DIR / "training_history.csv"
BEST_PATH = RESULT_DIR / "best_model.pth"
CHECKPOINT_PATH = RESULT_DIR / "last_checkpoint.pth"
CONFIG_PATH = RESULT_DIR / "config.json"


# ==========================================
# 2. RANDOM SEED
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ==========================================
# 3. DATA AUGMENTATION
# ==========================================

# ColorJitter changes brightness, contrast,
# saturation and hue randomly.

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

# Training and augmented validation
aug_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    color_jitter,
    transforms.ToTensor(),
    normalize
])

# Normal validation for fair comparison
plain_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    normalize
])


# ==========================================
# 4. DATASET
# ==========================================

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


# ==========================================
# 5. EXPERIMENT CONFIGURATION
# ==========================================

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
        "horizontal_flip_probability": 0.5,
        "color_jitter": {
            "brightness": 0.2,
            "contrast": 0.2,
            "saturation": 0.1,
            "hue": 0.02
        }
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


# ==========================================
# 6. CREATE MODEL
# ==========================================

resume = CHECKPOINT_PATH.exists()

if resume:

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

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    model = vit_b_16(weights=None)

else:

    if (
        HISTORY_PATH.exists()
        or BEST_PATH.exists()
        or CONFIG_PATH.exists()
    ):
        raise FileExistsError(
            "Previous results exist without a checkpoint. "
            "Use a new results folder."
        )

    model = vit_b_16(
        weights=ViT_B_16_Weights.DEFAULT
    )

# Replace classification head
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


# ==========================================
# 7. CHECKPOINT / RESUME
# ==========================================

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


# ==========================================
# 8. VALIDATION FUNCTION
# ==========================================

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


# ==========================================
# 9. TRAINING
# ==========================================

print("\n========== VIT COLORJITTER + FLIP ==========")
print("Device:", DEVICE)
print("Weights: ImageNet pretrained")
print("Learning rate:", LEARNING_RATE)
print("Weight decay:", WEIGHT_DECAY)
print("Early stopping patience:", PATIENCE)
print("Starting epoch:", start_epoch + 1)
print("Results:", RESULT_DIR)
print("===========================================")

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

            # Validation with augmentation
            val_aug_loss, val_aug_accuracy = evaluate(
                val_aug_loader
            )

            # Validation without augmentation
            val_plain_loss, val_plain_accuracy = evaluate(
                val_plain_loader
            )

            improved = val_aug_loss < best_loss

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

            # Save checkpoint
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

            temporary = (
                RESULT_DIR / "checkpoint_temp.pth"
            )

            torch.save(
                checkpoint_data,
                temporary
            )

            temporary.replace(CHECKPOINT_PATH)

            # Save CSV results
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
                f"Validation ColorJitter + Flip: "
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
