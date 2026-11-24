
from torchvision.datasets import OxfordIIITPet

# Show the first image in the dataset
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
# Show the first image to check that the dataset works 
image, label = dataset[0] # Change the index to see diffrent images

plt.imshow(image)
plt.title(f"Breed: {dataset.classes[label]}")
plt.axis("off")
plt.show()
