# ============================================================
# C.III - HORIZONTAL FLIP VISUALIZATION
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

# Apply HorizontalFlip
# Repeat until Flip is visible
while True:

    augmented = flip(image)

    if not torch.equal(original_tensor, to_tensor(augmented)):
        break

# Create figure
fig, axes = plt.subplots(1, 2, figsize=(6, 3.5))

# Original image
axes[0].imshow(image)
axes[0].set_title("Original")
axes[0].axis("off")

# Augmented image
axes[1].imshow(augmented)
axes[1].set_title("Flip")
axes[1].axis("off")

plt.tight_layout()

# Save figure
output_path = RESULT_DIR / "flip_examples.png"
plt.savefig(output_path, dpi=200, bbox_inches="tight")

print("Image saved to:", output_path)

plt.show()