# ============================================================
# C.III - COLORJITTER + FLIP + CUTOUT VISUALIZATION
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

# Same Cutout settings as training
CUTOUT_SIZE = 32
CUTOUT_PROBABILITY = 0.5

to_tensor = transforms.ToTensor()

# Apply Cutout randomly
def cutout(image):

    if torch.rand(1).item() >= CUTOUT_PROBABILITY:
        return image

    image = image.clone()

    _, height, width = image.shape

    # Choose a random position
    y = torch.randint(0, height, (1,)).item()
    x = torch.randint(0, width, (1,)).item()

    half = CUTOUT_SIZE // 2

    # Keep Cutout inside the image
    y1 = max(0, y - half)
    y2 = min(height, y + half)

    x1 = max(0, x - half)
    x2 = min(width, x + half)

    # Set the selected area to black
    image[:, y1:y2, x1:x2] = 0

    return image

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

# Combine all three augmentation methods
# Repeat until all transformations are visible
while True:

    flipped = flip(image)

    # Check that Flip was applied
    if torch.equal(original_tensor, to_tensor(flipped)):
        continue

    jittered = color_jitter(flipped)

    # Check that ColorJitter changed the image
    if torch.equal(to_tensor(flipped), to_tensor(jittered)):
        continue

    jittered = to_tensor(jittered)
    augmented = cutout(jittered)

    # Check that Cutout was applied
    if not torch.equal(jittered, augmented):
        break

# Create figure
fig, axes = plt.subplots(1, 2, figsize=(6, 3.5))

# Original image
axes[0].imshow(image)
axes[0].set_title("Original")
axes[0].axis("off")

# Augmented image
axes[1].imshow(augmented.permute(1, 2, 0))
axes[1].set_title("ColorJitter + Flip + Cutout", fontsize=10)
axes[1].axis("off")

plt.tight_layout()

# Save figure
output_path = RESULT_DIR / "colorjitter_flip_cutout_examples.png"
plt.savefig(output_path, dpi=200, bbox_inches="tight")

print("Image saved to:", output_path)

plt.show()