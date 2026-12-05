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

to_tensor = transforms.ToTensor()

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

original_tensor = to_tensor(image)

# Combine ColorJitter and Flip
# Repeat until both transformations are applied
while True:

    flipped = flip(image)

    # Check that Flip was applied
    if torch.equal(original_tensor, to_tensor(flipped)):
        continue

    augmented = color_jitter(flipped)

    # Check that ColorJitter changed the image
    if not torch.equal(to_tensor(flipped), to_tensor(augmented)):
        break

# Create figure
fig, axes = plt.subplots(1, 2, figsize=(6, 3.5))

# Original image
axes[0].imshow(image)
axes[0].set_title("Original")
axes[0].axis("off")

# Augmented image
axes[1].imshow(augmented)
axes[1].set_title("ColorJitter + Flip")
axes[1].axis("off")

plt.tight_layout()

# Save figure
output_path = RESULT_DIR / "colorjitter_flip_examples.png"
plt.savefig(output_path, dpi=200, bbox_inches="tight")

print("Image saved to:", output_path)

plt.show()