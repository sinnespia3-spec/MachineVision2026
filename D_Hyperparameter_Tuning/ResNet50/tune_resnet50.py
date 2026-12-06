
# ============================================================
# D - HYPERPARAMETER TUNING - RESNET50
# Oxford-IIIT Pet Dataset
# Ray Tune - Grid Search + ASHA
# ============================================================

# IMPORT LIBRARIES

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
from torchvision.models import resnet50, ResNet50_Weights

import ray
from ray import tune
from ray.tune import Checkpoint
from ray.tune.schedulers import ASHAScheduler


# ============================================================
# SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

RESULT_DIR = (
    ROOT / "results" /
    "D_Hyperparameter_Tuning" / "ResNet50"
)

RAY_STORAGE = Path.home() / "ray_mv2026"
EXPERIMENT_NAME = "resnet50_grid15"

SEED = 42
NUM_CLASSES = 37

LEARNING_RATES = [0.00001, 0.00005, 0.0001, 0.0005, 0.001]
BATCH_SIZES = [8, 16, 32]

WEIGHT_DECAY = 0.0001
MAX_EPOCHS = 5
TOTAL_TRIALS = len(LEARNING_RATES) * len(BATCH_SIZES)

DEVICE = torch.device("cpu")
CPU_COUNT = max(1, (os.cpu_count() or 2) - 1)

HISTORY_PATH = RESULT_DIR / "training_history.csv"
BEST_MODEL_PATH = RESULT_DIR / "best_model.pth"
BEST_CONFIG_PATH = RESULT_DIR / "best_config.json"


# ============================================================
# DATA AUGMENTATION
# ============================================================

def load_data(batch_size):

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    aug_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.1,
            hue=0.02
        ),
        transforms.ToTensor(),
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

    train_loader = DataLoader(
        Subset(aug_dataset, indices[:2576]),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_aug_loader = DataLoader(
        Subset(aug_dataset, indices[2576:]),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    val_plain_loader = DataLoader(
        Subset(plain_dataset, indices[2576:]),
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
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, 100 * correct / total


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(row, model):

    rows = []

    if HISTORY_PATH.exists():
        with open(HISTORY_PATH, newline="") as file:
            rows = list(csv.DictReader(file))

    # Avoid duplicate epochs when resuming

    rows = [
        old for old in rows
        if not (
            old["trial_id"] == row["trial_id"]
            and int(old["epoch"]) == row["epoch"]
        )
    ]

    rows.append(row)

    temp_path = HISTORY_PATH.with_suffix(".tmp")

    with open(temp_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=row.keys())
        writer.writeheader()
        writer.writerows(rows)

    os.replace(temp_path, HISTORY_PATH)

    # Save the best model across all trials

    best_loss = float("inf")

    if BEST_MODEL_PATH.exists():
        previous = torch.load(
            BEST_MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
        best_loss = previous["val_plain_loss"]
        del previous

    if row["val_plain_loss"] < best_loss:

        temp_model = RESULT_DIR / "best_model.tmp"

        torch.save({
            "model_state_dict": model.state_dict(),
            **row
        }, temp_model)

        os.replace(temp_model, BEST_MODEL_PATH)

        with open(BEST_CONFIG_PATH, "w") as file:
            json.dump(row, file, indent=4)

        print("New best model saved.")


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_resnet50(config):

    # REPRODUCIBILITY

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(CPU_COUNT)

    learning_rate = config["learning_rate"]
    batch_size = config["batch_size"]

    trial_id = tune.get_context().get_trial_id()

    train_loader, val_aug_loader, val_plain_loader = (
        load_data(batch_size)
    )

    # MODEL

    model = resnet50(weights=ResNet50_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY
    )

    # CHECKPOINT AND RESUME

    start_epoch = 0
    checkpoint = tune.get_checkpoint()

    if checkpoint:

        with checkpoint.as_directory() as checkpoint_dir:

            state = torch.load(
                Path(checkpoint_dir) / "checkpoint.pth",
                map_location=DEVICE,
                weights_only=False
            )

            model.load_state_dict(state["model_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])

            start_epoch = state["epoch"]

            random.setstate(state["python_rng"])
            np.random.set_state(state["numpy_rng"])
            torch.set_rng_state(state["torch_rng"])

        del state

    # PRINT SETTINGS

    print("=" * 60)
    print("RESNET50 - HYPERPARAMETER TUNING")
    print("Trial ID:", trial_id)
    print("Learning Rate:", learning_rate)
    print("Batch Size:", batch_size)
    print("Weight Decay:", WEIGHT_DECAY)
    print("Device:", DEVICE)
    print("Starting Epoch:", start_epoch + 1)
    print("=" * 60)

    # TRAINING LOOP

    for epoch in range(start_epoch, MAX_EPOCHS):

        start_time = time.time()

        model.train()

        train_loss = 0.0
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

            train_loss += loss.item() * labels.size(0)
            train_correct += (
                outputs.argmax(1) == labels
            ).sum().item()

            train_total += labels.size(0)

        train_loss /= train_total
        train_accuracy = 100 * train_correct / train_total

        # VALIDATION

        val_aug_loss, val_aug_accuracy = evaluate(
            model, val_aug_loader, criterion
        )

        val_plain_loss, val_plain_accuracy = evaluate(
            model, val_plain_loader, criterion
        )

        epoch_time = time.time() - start_time

        # SAVE EPOCH RESULTS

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
            "time_seconds": epoch_time
        }

        save_results(row, model)

        # PRINT RESULTS

        print("-" * 60)
        print(f"Epoch {epoch + 1}/{MAX_EPOCHS}")
        print(f"Train Loss:     {train_loss:.4f}")
        print(f"Train Acc:      {train_accuracy:.2f}%")
        print(f"Val Aug Loss:   {val_aug_loss:.4f}")
        print(f"Val Aug Acc:    {val_aug_accuracy:.2f}%")
        print(f"Val Plain Loss: {val_plain_loss:.4f}")
        print(f"Val Plain Acc:  {val_plain_accuracy:.2f}%")
        print(f"Time:           {epoch_time:.1f}s")
        print("Results saved.")

        # SAVE CHECKPOINT AND REPORT TO RAY TUNE

        checkpoint_data = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state()
        }

        with tempfile.TemporaryDirectory() as checkpoint_dir:

            torch.save(
                checkpoint_data,
                Path(checkpoint_dir) / "checkpoint.pth"
            )

            tune.report(
                row,
                checkpoint=Checkpoint.from_directory(checkpoint_dir)
            )


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    experiment_path = RAY_STORAGE / EXPERIMENT_NAME
    can_restore = tune.Tuner.can_restore(str(experiment_path))

    # SAVE EXPERIMENT SETTINGS

    settings = {
        "model": "ResNet50",
        "weights": "DEFAULT",
        "dataset": "Oxford-IIIT Pet",
        "seed": SEED,
        "num_classes": NUM_CLASSES,
        "device": "cpu",
        "optimizer": "Adam",
        "learning_rates": LEARNING_RATES,
        "batch_sizes": BATCH_SIZES,
        "weight_decay": WEIGHT_DECAY,
        "max_epochs": MAX_EPOCHS,
        "total_trials": TOTAL_TRIALS,
        "search_method": "Grid Search",
        "scheduler": "ASHA",
        "grace_period": 2,
        "reduction_factor": 2,
        "selection_metric": "val_plain_loss",
        "selection_mode": "min",
        "augmentation": "ColorJitter + Flip",
        "horizontal_flip_probability": 0.5,
        "colorjitter_brightness": 0.2,
        "colorjitter_contrast": 0.2,
        "colorjitter_saturation": 0.1,
        "colorjitter_hue": 0.02,
        "augmented_training": True,
        "augmented_validation": True,
        "plain_validation": True,
        "image_size": [224, 224],
        "training_images": 2576,
        "validation_images": 1104,
        "cpu_threads": CPU_COUNT,
        "max_concurrent_trials": 1
    }

    config_path = RESULT_DIR / "config.json"

    if config_path.exists():
        with open(config_path) as file:
            if json.load(file) != settings:
                raise RuntimeError("Experiment settings have changed.")

    if not can_restore and (
        HISTORY_PATH.exists()
        or BEST_MODEL_PATH.exists()
        or experiment_path.exists()
    ):
        raise RuntimeError("Existing experiment cannot be restored.")

    with open(config_path, "w") as file:
        json.dump(settings, file, indent=4)

    # SEARCH SPACE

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

    ray.init(num_cpus=CPU_COUNT, include_dashboard=False)

    trainable = tune.with_resources(
        train_resnet50,
        resources={"cpu": CPU_COUNT, "gpu": 0}
    )

    try:

        # RESUME OR START EXPERIMENT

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

        # SAVE FINAL TUNING SUMMARY

        summary = []

        for result in results:

            if result.error is not None:
                print("Failed trial:", result.config)
                continue

            history = result.metrics_dataframe

            if history is None or history.empty:
                continue

            best = history.loc[history["val_plain_loss"].idxmin()]

            summary.append({
                "trial_id": best["trial_id"],
                "learning_rate": result.config["learning_rate"],
                "batch_size": result.config["batch_size"],
                "weight_decay": WEIGHT_DECAY,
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

        summary.sort(key=lambda row: row["val_plain_loss"])

        if summary:

            with open(
                RESULT_DIR / "tuning_results.csv",
                "w", newline=""
            ) as file:

                writer = csv.DictWriter(
                    file, fieldnames=summary[0].keys()
                )

                writer.writeheader()
                writer.writerows(summary)

            print("Best recorded configuration:", summary[0])

        print(f"Successful trials with results: {len(summary)}/{TOTAL_TRIALS}")
        print("Results saved to:", RESULT_DIR)

    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
