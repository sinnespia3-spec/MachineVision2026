
import torch.nn as nn
from torchvision.models import resnet50

# Load ResNet50 with random weights 
model = resnet50(weights=None)

# Replace the final layer: 1000 ImageNet classes -> 37 pet breeds
model.fc = nn.Linear(model.fc.in_features, 37)

print("Final layer:")
print(model.fc)
print("\nNumber of classes:", model.fc.out_features)
