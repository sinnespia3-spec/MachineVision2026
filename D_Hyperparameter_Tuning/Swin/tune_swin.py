
# ============================================================
# SWIN TINY - HYPERPARAMETER TUNING
# Oxford-IIIT Pet Dataset
# Ray Tune - Grid Search + ASHA
# ============================================================

import os
import csv
import json
import random
import time
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet
from torchvision.models import swin_t, Swin_T_Weights

import ray
from ray import tune
from ray.tune import Checkpoint
from ray.tune.schedulers import ASHAScheduler


# ============================================================
# SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "results" / "D_Hyperparameter_Tuning" / "Swin"

RAY_STORAGE = Path.home() / "ray_mv2026"
EXPERIMENT_NAME = "swin_grid15"

SEED = 42
NUM_CLASSES = 37

LEARNING_RATES = [
    0.00001,
    0.00005,
    0.0001,
    0.0005,
    0.001
]

BATCH_SIZES = [8, 16, 32]

WEIGHT_DECAY = 0.0001
MAX_EPOCHS = 5

CUTOUT_SIZE = 32
CUTOUT_PROBABILITY = 0.5

TOTAL_TRIALS = len(LEARNING_RATES) * len(BATCH_SIZES)

DEVICE = torch.device("cpu")
CPU_COUNT = max(1, (os.cpu_count() or 2) - 1)

HISTORY_PATH = RESULT_DIR / "training_history.csv"
BEST_MODEL_PATH = RESULT_DIR / "best_model.pth"
BEST_CONFIG_PATH = RESULT_DIR / "best_config.json"


# ============================================================
# CUTOUT
# ============================================================

class Cutout:

    def __init__(self, size=32, probability=0.5):
        self.size = size
        self.probability = probability

    def __call__(self, image):

        if torch.rand(1).item() >= self.probability:
            return image

        image = image.clone()

        _, height, width = image.shape

        y = torch.randint(0, height, (1,)).item()
        x = torch.randint(0, width, (1,)).item()

        half = self.size // 2

        y1 = max(0, y - half)
        y2 = min(height, y + half)

        x1 = max(0, x - half)
        x2 = min(width, x + half)

        image[:, y1:y2, x1:x2] = 0

        return image


# ============================================================
# DATA AUGMENTATION AND DATASET
# ============================================================

def load_data(batch_size):

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    aug_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        Cutout(CUTOUT_SIZE, CUTOUT_PROBABILITY),
        normalize
    ])

    plain_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize
    ])

    aug_dataset = OxfordIIITPet(
        root=str(DATA_DIR),
        split="trainval",
        target_types="category",
        transform=aug_transform,
        download=False
    )

    plain_dataset = OxfordIIITPet(
        root=str(DATA_DIR),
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
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_aug_loader = DataLoader(
        Subset(aug_dataset, val_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    val_plain_loader = DataLoader(
        Subset(plain_dataset, val_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_aug_loader, val_plain_loader


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, 100 * correct / total


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(row, model):

    rows = []

    if HISTORY_PATH.exists():

        with open(HISTORY_PATH, "r", newline="") as file:
            rows = list(csv.DictReader(file))

    # Remove duplicate epochs if training is resumed

    rows = [
        old_row for old_row in rows
        if not (
            old_row["trial_id"] == row["trial_id"]
            and int(old_row["epoch"]) == row["epoch"]
        )
    ]

    rows.append(row)

    temporary_path = HISTORY_PATH.with_suffix(".tmp")

    with open(temporary_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(row.keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    os.replace(temporary_path, HISTORY_PATH)

    best_loss = float("inf")

    if BEST_MODEL_PATH.exists():

        previous_best = torch.load(
            BEST_MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )

        best_loss = previous_best["val_plain_loss"]

    if row["val_plain_loss"] < best_loss:

        temporary_model = BEST_MODEL_PATH.with_suffix(".tmp")

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                **row
            },
            temporary_model
        )

        os.replace(temporary_model, BEST_MODEL_PATH)

        with open(BEST_CONFIG_PATH, "w") as file:
            json.dump(row, file, indent=4)

        print("New best model saved.")


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_swin(config):

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    torch.set_num_threads(CPU_COUNT)

    learning_rate = config["learning_rate"]
    batch_size = config["batch_size"]

    trial_id = tune.get_context().get_trial_id()

    train_loader, val_aug_loader, val_plain_loader = load_data(
        batch_size
    )

    model = swin_t(weights=Swin_T_Weights.DEFAULT)

    model.head = nn.Linear(
        model.head.in_features,
        NUM_CLASSES
    )

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY
    )

    start_epoch = 0

    # ========================================================
    # CHECKPOINT AND RESUME
    # ========================================================

    checkpoint = tune.get_checkpoint()

    if checkpoint is not None:

        with checkpoint.as_directory() as checkpoint_dir:

            saved = torch.load(
                Path(checkpoint_dir) / "checkpoint.pth",
                map_location=DEVICE,
                weights_only=False
            )

        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])

        start_epoch = saved["epoch"]

        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])

    # ========================================================
    # PRINT SETTINGS
    # ========================================================

    print("=" * 60)
    print("SWIN TINY - HYPERPARAMETER TUNING")
    print(f"Trial ID: {trial_id}")
    print(f"Learning Rate: {learning_rate}")
    print(f"Batch Size: {batch_size}")
    print(f"Weight Decay: {WEIGHT_DECAY}")
    print(f"Device: {DEVICE}")
    print(f"Starting Epoch: {start_epoch + 1}")
    print("=" * 60)

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(start_epoch, MAX_EPOCHS):

        start_time = time.time()

        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / total
        train_accuracy = 100 * correct / total

        val_aug_loss, val_aug_accuracy = evaluate(
            model,
            val_aug_loader,
            criterion
        )

        val_plain_loss, val_plain_accuracy = evaluate(
            model,
            val_plain_loader,
            criterion
        )

        elapsed = time.time() - start_time

        row = {
            "trial_id": trial_id,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "weight_decay": WEIGHT_DECAY,
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_aug_loss": val_aug_loss,
            "val_aug_accuracy": val_aug_accuracy,
            "val_plain_loss": val_plain_loss,
            "val_plain_accuracy": val_plain_accuracy,
            "time_seconds": elapsed
        }

        save_results(row, model)

        print("-" * 60)
        print(f"Epoch {epoch + 1}/{MAX_EPOCHS}")
        print(f"Train Loss:     {train_loss:.4f}")
        print(f"Train Acc:      {train_accuracy:.2f}%")
        print(f"Val Aug Loss:   {val_aug_loss:.4f}")
        print(f"Val Aug Acc:    {val_aug_accuracy:.2f}%")
        print(f"Val Plain Loss: {val_plain_loss:.4f}")
        print(f"Val Plain Acc:  {val_plain_accuracy:.2f}%")
        print(f"Time:           {elapsed:.1f}s")
        print("Results saved.")

        # Save checkpoint for Ray Tune

        with tempfile.TemporaryDirectory() as checkpoint_dir:

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "python_rng": random.getstate(),
                    "numpy_rng": np.random.get_state(),
                    "torch_rng": torch.get_rng_state()
                },
                Path(checkpoint_dir) / "checkpoint.pth"
            )

            tune.report(
                row,
                checkpoint=Checkpoint.from_directory(
                    checkpoint_dir
                )
            )


# ============================================================
# MAIN
# ============================================================

def main():

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    experiment_path = RAY_STORAGE / EXPERIMENT_NAME

    can_restore = tune.Tuner.can_restore(
        str(experiment_path)
    )

    settings = {
        "model": "Swin Tiny",
        "weights": "Swin_T_Weights.DEFAULT",
        "dataset": "Oxford-IIIT Pet",
        "seed": SEED,
        "num_classes": NUM_CLASSES,
        "device": str(DEVICE),
        "optimizer": "Adam",
        "learning_rates": LEARNING_RATES,
        "batch_sizes": BATCH_SIZES,
        "weight_decay": WEIGHT_DECAY,
        "max_epochs": MAX_EPOCHS,
        "total_trials": TOTAL_TRIALS,
        "augmentation": "Flip + Cutout",
        "horizontal_flip_probability": 0.5,
        "cutout_size": CUTOUT_SIZE,
        "cutout_probability": CUTOUT_PROBABILITY,
        "augmented_training": True,
        "augmented_validation": True,
        "plain_validation": True,
        "train_samples": 2576,
        "validation_samples": 1104,
        "search_method": "Grid Search",
        "scheduler": "ASHA",
        "grace_period": 2,
        "reduction_factor": 2,
        "metric": "val_plain_loss",
        "mode": "min",
        "max_concurrent_trials": 1,
        "cpu_threads": CPU_COUNT
    }

    config_path = RESULT_DIR / "config.json"

    if config_path.exists():

        with open(config_path, "r") as file:
            previous_settings = json.load(file)

        if previous_settings != settings:
            raise RuntimeError(
                "Experiment settings have changed."
            )

    if not can_restore:

        if (
            HISTORY_PATH.exists()
            or BEST_MODEL_PATH.exists()
            or experiment_path.exists()
        ):

            raise RuntimeError(
                "Existing results found without a restorable "
                "Ray Tune experiment. Results will not be overwritten."
            )

    with open(config_path, "w") as file:
        json.dump(settings, file, indent=4)

    # ========================================================
    # SEARCH SPACE
    # ========================================================

    search_space = {
        "learning_rate": tune.grid_search(LEARNING_RATES),
        "batch_size": tune.grid_search(BATCH_SIZES)
    }

    scheduler = ASHAScheduler(
        time_attr="training_iteration",
        max_t=MAX_EPOCHS,
        grace_period=2,
        reduction_factor=2
    )

    ray.init(
        num_cpus=CPU_COUNT,
        include_dashboard=False
    )

    trainable = tune.with_resources(
        train_swin,
        resources={
            "cpu": CPU_COUNT,
            "gpu": 0
        }
    )

    try:

        if can_restore:

            tuner = tune.Tuner.restore(
                str(experiment_path),
                trainable=trainable,
                resume_unfinished=True,
                resume_errored=True
            )

        else:

            tuner = tune.Tuner(
                trainable,
                param_space=search_space,

                tune_config=tune.TuneConfig(
                    metric="val_plain_loss",
                    mode="min",
                    scheduler=scheduler,
                    num_samples=1,
                    max_concurrent_trials=1
                ),

                run_config=tune.RunConfig(
                    name=EXPERIMENT_NAME,
                    storage_path=str(RAY_STORAGE),

                    checkpoint_config=tune.CheckpointConfig(
                        num_to_keep=1
                    ),

                    verbose=1
                )
            )

        results = tuner.fit()

        # ====================================================
        # SAVE FINAL TUNING RESULTS
        # ====================================================

        summary = []

        for result in results:

            if result.error is not None:
                continue

            history = result.metrics_dataframe

            if history is None or history.empty:
                continue

            best_index = history["val_plain_loss"].idxmin()
            best = history.loc[best_index]

            summary.append({
                "trial_id": best["trial_id"],
                "learning_rate": best["learning_rate"],
                "batch_size": int(best["batch_size"]),
                "weight_decay": best["weight_decay"],
                "epochs_completed": int(history["epoch"].max()),
                "best_epoch": int(best["epoch"]),
                "train_loss": best["train_loss"],
                "train_accuracy": best["train_accuracy"],
                "val_aug_loss": best["val_aug_loss"],
                "val_aug_accuracy": best["val_aug_accuracy"],
                "val_plain_loss": best["val_plain_loss"],
                "val_plain_accuracy": best["val_plain_accuracy"],
                "time_seconds": history["time_seconds"].sum()
            })

        summary.sort(
            key=lambda row: row["val_plain_loss"]
        )

        if summary:

            with open(
                RESULT_DIR / "tuning_results.csv",
                "w",
                newline=""
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=list(summary[0].keys())
                )

                writer.writeheader()
                writer.writerows(summary)

            best = summary[0]

            print("=" * 60)
            print("BEST SWIN CONFIGURATION")
            print("=" * 60)

            for key, value in best.items():
                print(f"{key}: {value}")

        print(
            f"Successful trials with results: "
            f"{len(summary)}/{TOTAL_TRIALS}"
        )

        print(f"Results saved to: {RESULT_DIR}")

    finally:

        ray.shutdown()


if __name__ == "__main__":
    main()
