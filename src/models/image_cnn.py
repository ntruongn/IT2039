"""Image encoder branch (Experiment E2 — Image-only Diagnosis).

ResNet18 backbone (ImageNet-pretrained), final FC replaced with a
128-d embedding head, followed by a linear classifier returning
raw logits (no sigmoid) for BCEWithLogitsLoss.
"""

import torch.nn as nn
from torchvision import models


class ImageEncoder(nn.Module):
    """ResNet18-based encoder producing a fixed-size embedding per image."""

    def __init__(self, embedding_dim: int = 128, pretrained: bool = True):
        super().__init__()
        backbone = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.projection = nn.Sequential(
            nn.Linear(512, embedding_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.projection(features)


class ImageOnlyClassifier(nn.Module):
    """E2: image embedding -> linear head returning raw logit (no sigmoid)."""

    def __init__(self, embedding_dim: int = 128, pretrained: bool = True):
        super().__init__()
        self.encoder = ImageEncoder(embedding_dim=embedding_dim, pretrained=pretrained)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        features = self.encoder(x)
        output = self.classifier(features)
        return output.squeeze()
