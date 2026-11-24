
import torch
from torch.utils.data import random_split
from torchvision.datasets import OxfordIIITPet

dataset = OxfordIIITPet(
    root="./data",
    split="trainval",
    target_types="category",
    download=False
)

# Divide into training and validation
generator = torch.Generator().manual_seed(42)

train_size = int(0.70 * len(dataset))
val_size = len(dataset) - train_size

train_set, val_set = random_split(
    dataset,
    [train_size, val_size],
    generator=generator
)

# Load the official test set separately
test_set = OxfordIIITPet(
    root="./data",
    split="test",
    target_types="category",
    download=False
)

print("Training images:", len(train_set))
print("Validation images:", len(val_set))
print("Test images:", len(test_set))
