
import torch
from torch.utils.data import random_split
from torchvision.datasets import OxfordIIITPet

# Load the dataset
dataset = OxfordIIITPet(
    root="./data",
    split="trainval",
    target_types="category",
    download=False
)

# Use the same seed to get the same split every time
generator = torch.Generator().manual_seed(42)

# 70% for training and 30% for validation
train_size = int(0.70 * len(dataset))
val_size = len(dataset) - train_size

train_set, val_set = random_split(
    dataset,
    [train_size, val_size],
    generator=generator
)

# Load the test set separately
test_set = OxfordIIITPet(
    root="./data",
    split="test",
    target_types="category",
    download=False
)

# Check the number of images in each set
print("Training images:", len(train_set))
print("Validation images:", len(val_set))
print("Test images:", len(test_set))
