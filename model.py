import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

class RetinopathyClassifier(nn.Module):
    def __init__(self, num_classes=5, pretrained=True):
        super(RetinopathyClassifier, self).__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = efficientnet_b0(weights=weights)
        
        # Replace the final linear head for 5-class DR grading
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

# Alias to support both names seamlessly
DRClassifier = RetinopathyClassifier