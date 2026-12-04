# ============================================================
# C.III - COLORJITTER + FLIP VISUALIZATION
# Oxford-IIIT Pet Dataset
# ============================================================

import random
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet

# Save results separately
RESULT_DIR = Path("results/C3_Visualization")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(42)
torch.manual_seed(42)

# Same ColorJitter settings as training
color_jitter = transforms.ColorJitter(
    brightness=0.2,
    contrast=0.2,
    saturation=0.1,
    hue=0.02
)

# Same HorizontalFlip settings as training
flip = transforms.RandomHorizontalFlip(p=0.5)

# Combine both augmentation methods
augmentation = transforms.Compose([
    flip,
    color_jitter
])

# Load original images without normalization
dataset = OxfordIIITPet(
    root="./data",
    split="trainval",
    target_types="category",
    download=False
)

# Select an image from the training split
indices = torch.randperm(
    len(dataset),
    generator=torch.Generator().manual_seed(42)
).tolist()

image, label = dataset[indices[0]]
image = image.resize((224, 224))

# Create figure
fig, axes = plt.subplots(1, 5, figsize=(15, 3.5))

axes[0].imshow(image)
axes[0].set_title("Original")
axes[0].axis("off")

for i in range(1, 5):
    augmented = augmentation(image)

    axes[i].imshow(augmented)
    axes[i].set_title(f"ColorJitter + Flip {i}")
    axes[i].axis("off")

plt.tight_layout()

output_path = RESULT_DIR / "colorjitter_flip_examples.png"
plt.savefig(output_path, dpi=200, bbox_inches="tight")

print("Image saved to:", output_path)

plt.show()
