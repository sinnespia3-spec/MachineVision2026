# Import the Oxford-IIIT Pet dataset class from tochvision
from torchvision.datasets import OxfordIIITPet
import matplotlib.pyplot as plt

# Download and load the dataset
dataset = OxfordIIITPet(
    root="./data",
    split="trainval",
    target_types="category",    # label = breed
    download=True
)
print("Download complete")
print("Number of images:", len(dataset))

# Show one sample as a sanity check 
image, label = dataset[0] # Change the index to see diffrent images
plt.imshow(image)
plt.title(f"Breed: {dataset.classes[label]}")
plt.axis("off")
plt.show()
