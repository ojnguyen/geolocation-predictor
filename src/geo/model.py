"""Neural Network Model
- A pretrained ResNet-50 with a new final classification layer.

ResNet-50 pretrained on ImageNet predicts 1000 classes. Our model is a little different:
- The ResNet-50 portion turns a photo into 2,048 features. 
- Then, the classification head turns those features into one score per geocell (instead of 1000 classes).

Used by:
    src/geo/train.py       trains it
    scripts/evaluate.py    runs it on the test photos
    demo/predictor.py      runs it on uploaded photos
"""
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


class GeoModel(nn.Module):
    """ResNet-50 model (pretrained with ImageNet1K_V2) with its last layer replaced by a classification layer that scores every geocell."""
    def __init__(self, num_cells, pretrained=True):
        """Loads backbone, adds new head"""
        super().__init__()
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        feat_dim = self.backbone.fc.in_features # 2048 input features to original final layer
        self.backbone.fc = nn.Identity() # Replacing original final layer with identity: 2048 -> 2048 features
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(feat_dim, num_cells)) # Classification head: 2048 features -> num_cells scores

    def forward(self, x):
        """Forward pass for photos (x) through the backbone and head to get geocell scores for each photo in x."""
        return self.head(self.backbone(x)) # x -> backbone -> head -> geocell scores

    def freeze_backbone(self, frozen=True):
        """Freezes or unfreezes the backbone (ResNet-50) parameters for training.
        
        When it's frozen, only the classification head changes.
        """
        for p in self.backbone.parameters():
            p.requires_grad = not frozen
        self.backbone.train(not frozen) # Keeps BatchNorm stats fixed while frozen 
    