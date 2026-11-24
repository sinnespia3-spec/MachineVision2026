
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
from torchvision.models import ViT_B_16_Weights, vit_b_16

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

RESULT_DIR = Path("results/c1_vit_colorjitter")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_PATH = RESULT_DIR / "training_history.csv"
BEST_PATH = RESULT_DIR / "best_model.pth"
CHECKPOINT_PATH = RESULT_DIR / "last_checkpoint.pth"
CONFIG_PATH = RESULT_DIR / "config.json"

# ==========================================
# 2. REPRODUCIBILITY
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ==========================================
# 3. COLORJITTER
# ==========================================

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

aug_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    color_jitter,
    transforms.ToTensor(),
    normalize
])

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
# 5. SAVE SETTINGS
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
    if (
        not CONFIG_PATH.exists()
        or json.loads(
            CONFIG_PATH.read_text(encoding="utf-8")
        ) != config
    ):
        raise RuntimeError(
            "Saved configuration does not match this script."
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
            "Old result files exist without checkpoint. "
            "Use a new results folder."
        )

    model = vit_b_16(
        weights=ViT_B_16_Weights.DEFAULT
    )

model.heads.head = nn.Linear(
    model.heads.head.in_features,
    NUM_CLASSES
)

model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

# ==========================================
# 7. CHECKPOINT AND RESUME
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
            "Checkpoint exists but training history is missing."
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

            logits = model(images)
            loss = criterion(logits, labels)

            loss_sum += (
                loss.item() * labels.size(0)
            )

            correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()

            total += labels.size(0)

    return (
        loss_sum / total,
        100 * correct / total
    )

# ==========================================
# 9. TRAINING
# ==========================================

print("ViT-B/16 ColorJitter experiment on", DEVICE)
print("Starting epoch:", start_epoch + 1)

if wait >= PATIENCE:
    print(
        "Early stopping already reached; "
        "nothing more to train."
    )

else:
    try:
        for epoch in range(start_epoch, MAX_EPOCHS):

            start = time.time()
            model.train()

            train_loss_sum = 0.0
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

                train_loss_sum += (
                    loss.item() * labels.size(0)
                )

                correct += (
                    logits.argmax(dim=1) == labels
                ).sum().item()

                total += labels.size(0)

            train_loss = train_loss_sum / total
            train_accuracy = 100 * correct / total

            # Augmented validation
            val_aug_loss, val_aug_accuracy = evaluate(
                val_aug_loader
            )

            # Normal validation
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

            elapsed = time.time() - start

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
                checkpoint_data, temporary
            )

            temporary.replace(
                CHECKPOINT_PATH
            )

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

            print(f"Epoch {epoch + 1}/{MAX_EPOCHS}")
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
            print(f"Time: {elapsed:.1f} seconds")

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
            "Interrupted. Run this script again "
            "to resume from last completed epoch."
        )

print("Results saved to:", RESULT_DIR)
