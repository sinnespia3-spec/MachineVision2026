
from torchvision.datasets import OxfordIIITPet

print("Downloading Oxford-IIIT Pet Dataset...")

dataset = OxfordIIITPet(
    root="./data",
    split="trainval",
    target_types="category",
    download=True
)

print("Download complete!")
print("Number of images:", len(dataset))


import matplotlib.pyplot as plt

image, label = dataset[0]

plt.imshow(image)
plt.title(f"Breed: {dataset.classes[label]}")
plt.axis("off")
plt.show()
