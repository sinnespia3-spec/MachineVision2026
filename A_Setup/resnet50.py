
import torch.nn as nn
from torchvision.models import resnet50

# Load ResNet50 without pretrained weights
model = resnet50(weights=None)

# Change the final layer to mactch 37 classes pet breeds
model.fc = nn.Linear(model.fc.in_features, 37)

print("Final layer:")
print(model.fc)

print("\nNumber of classes:", model.fc.out_features)
