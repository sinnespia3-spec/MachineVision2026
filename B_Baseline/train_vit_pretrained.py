# ============================================================
# VIT-B/16 - PRETRAINED WEIGHTS - BASELINE
# Oxford-IIIT Pet Dataset
# 20 epochs - NO EARLY STOPPING
# ============================================================

# IMPORT LIBRARIES
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet
from torchvision.models import vit_b_16, ViT_B_16_Weights
from tqdm.auto import tqdm


# SETTINGS
NUM_CLASSES = 37
IMAGE_SIZE = 224
BATCH_SIZE = 16

# Lower learning rate because the model is already pretrained
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0

MAX_EPOCHS = 20
RANDOM_SEED = 42
DEVICE = torch.device("cpu")

# Separate folder so previous results are not overwritten
RESULT_DIR = Path("results/vit_b16_pretrained_baseline")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = RESULT_DIR / "training_history.csv"
BEST_PATH = RESULT_DIR / "best_model.pth"
CHECKPOINT_PATH = RESULT_DIR / "last_checkpoint.pth"

# Local copy of pretrained weights for offline use
WEIGHTS_PATH = RESULT_DIR / "imagenet_weights.pth"


# REPRODUCIBILITY
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# IMAGE PREPROCESSING
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Load the dataset
dataset = OxfordIIITPet(
    root="./data",
    split="trainval",
    target_types="category",
    transform=transform,
    download=False
)

# Use the same 70/30 split as the other models
generator = torch.Generator().manual_seed(RANDOM_SEED)

train_set, val_set = random_split(
    dataset,
    [2576, 1104],
    generator=generator
)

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


# VIT-B/16 MODEL
model = vit_b_16(weights=None)

if CHECKPOINT_PATH.exists():
    # No need to download the weights again if we have a checkpoint
    print("Checkpoint found. Skipping pretrained weight download.")

else:
    if WEIGHTS_PATH.exists():
        print("Loading pretrained weights from local file...")

        pretrained_state = torch.load(
            WEIGHTS_PATH,
            map_location="cpu",
            weights_only=True
        )

    else:
        print("Downloading pretrained ImageNet weights...")
        print("Internet is needed for this first download.")

        weights = ViT_B_16_Weights.DEFAULT
        pretrained_model = vit_b_16(weights=weights)

        pretrained_state = pretrained_model.state_dict()

        # Save weights locally so we can train without Wi-Fi
        torch.save(pretrained_state, WEIGHTS_PATH)

        del pretrained_model

        print("Pretrained weights saved locally!")

    model.load_state_dict(pretrained_state)
    del pretrained_state


# Change the classification head to match the 37 pet breeds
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


# Resume training if it was interrupted so we don't have to start again
start_epoch = 0
best_val_loss = float("inf")

if CHECKPOINT_PATH.exists():

    print("\nLoading previous checkpoint...")

    # Only load trusted checkpoints
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    # Check that the settings match the previous training
    if checkpoint.get("learning_rate") != LEARNING_RATE:
        raise ValueError("Checkpoint learning rate mismatch.")

    if checkpoint.get("max_epochs") != MAX_EPOCHS:
        raise ValueError("Checkpoint epoch setting mismatch.")

    if checkpoint.get("batch_size") != BATCH_SIZE:
        raise ValueError("Checkpoint batch size mismatch.")

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    start_epoch = checkpoint["epoch"]
    best_val_loss = checkpoint["best_val_loss"]

    # Restore the random states from the last checkpoint
    random.setstate(checkpoint["python_rng_state"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"])

    # Check that the previous results are still there
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            "Checkpoint exists, but CSV history is missing."
        )

    with open(CSV_PATH, "r", newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file))

    if not rows:
        raise ValueError("CSV history is empty.")

    header = rows[0]

    completed_rows = [
        row for row in rows[1:]
        if row and int(row[0]) <= start_epoch
    ]

    if len(completed_rows) != start_epoch:
        raise ValueError(
            "CSV history does not match checkpoint."
        )

    # Remove rows written after the last saved checkpoint
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(completed_rows)

    print(f"Resuming from epoch {start_epoch + 1}")

else:

    # Make sure previous results are not overwritten
    if CSV_PATH.exists() or BEST_PATH.exists():
        raise FileExistsError(
            "Old results exist without a checkpoint. "
            "Use a new results folder."
        )

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
            "time_seconds"
        ])


# PRINT SETTINGS
print("\n========== VIT-B/16 PRETRAINED BASELINE ==========")
print("Device:", DEVICE)
print("Weights: ImageNet pretrained")
print("Training images:", len(train_set))
print("Validation images:", len(val_set))
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)
print("Weight decay:", WEIGHT_DECAY)
print("Epochs:", MAX_EPOCHS)
print("Early stopping: DISABLED")
print("Starting epoch:", start_epoch + 1)
print("Results folder:", RESULT_DIR)
print("==================================================")


# TRAINING LOOP
completed_epochs = start_epoch

try:

    for epoch in range(start_epoch, MAX_EPOCHS):

        start_time = time.time()

        # Training loop
        model.train()

        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{MAX_EPOCHS} - Training",
            unit="batch"
        ):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            train_correct += (
                predictions == labels
            ).sum().item()

            train_total += labels.size(0)

        train_loss = train_loss_sum / train_total
        train_accuracy = 100 * train_correct / train_total

        # Validation without updating the model weights
        model.eval()

        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in tqdm(
                val_loader,
                desc=f"Epoch {epoch + 1}/{MAX_EPOCHS} - Validation",
                unit="batch"
            ):

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss_sum += loss.item() * images.size(0)

                predictions = outputs.argmax(dim=1)

                val_correct += (
                    predictions == labels
                ).sum().item()

                val_total += labels.size(0)

        val_loss = val_loss_sum / val_total
        val_accuracy = 100 * val_correct / val_total

        elapsed = time.time() - start_time

        # Save the model with the lowest validation loss
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "best_val_loss": best_val_loss,
                "val_accuracy": val_accuracy,
                "random_seed": RANDOM_SEED
            }, BEST_PATH)

            print("Best model saved!")

        # Save checkpoint to resume training later
        checkpoint_data = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "learning_rate": LEARNING_RATE,
            "max_epochs": MAX_EPOCHS,
            "batch_size": BATCH_SIZE,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state()
        }

        # Save to a temporary file first so we don't lose
        # the previous checkpoint if saving is interrupted
        temp_checkpoint = RESULT_DIR / "checkpoint_temp.pth"

        torch.save(checkpoint_data, temp_checkpoint)
        temp_checkpoint.replace(CHECKPOINT_PATH)

        completed_epochs = epoch + 1

        # Save results after each epoch for comparison later
        with open(CSV_PATH, "a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                epoch + 1,
                train_loss,
                train_accuracy,
                val_loss,
                val_accuracy,
                elapsed
            ])

        # Print results
        print(f"\nEpoch {epoch + 1}/{MAX_EPOCHS}")
        print(f"Training loss:       {train_loss:.4f}")
        print(f"Training accuracy:   {train_accuracy:.2f}%")
        print(f"Validation loss:     {val_loss:.4f}")
        print(f"Validation accuracy: {val_accuracy:.2f}%")
        print(f"Time: {elapsed:.1f} seconds")

except KeyboardInterrupt:

    print("\nTraining interrupted.")
    print(f"Last completed epoch: {completed_epochs}")
    print("Run the same script to resume.")


print("\n========== TRAINING FINISHED ==========")
print(f"Completed epochs: {completed_epochs}/{MAX_EPOCHS}")
print("Best validation loss:", round(best_val_loss, 4))
print("Results saved to:", RESULT_DIR)
print("=======================================")
