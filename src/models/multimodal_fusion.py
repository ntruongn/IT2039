"""Multimodal fusion architectures (Experiment E3 — Multimodal Diagnosis).

Early fusion: concatenate clinical (32-d) and image (128-d) embeddings,
pass through a deeper classifier with GELU + dropout. Returns raw logit
(no sigmoid) for BCEWithLogitsLoss.
"""

import torch
import torch.nn as nn

from src.models.clinical_mlp import ClinicalMLP
from src.models.image_cnn import ImageEncoder


class EarlyFusionModel(nn.Module):
    """Concatenate clinical (32-d) and image (128-d) embeddings,
    then a deeper classifier with intermediate layers."""

    def __init__(self, clinical_input_dim: int = 10, image_embedding_dim: int = 128):
        super().__init__()
        self.clinical_encoder = ClinicalMLP(input_dim=clinical_input_dim).encoder
        self.image_encoder = ImageEncoder(embedding_dim=image_embedding_dim)

        fused_dim = 32 + image_embedding_dim
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x_clinical, x_image):
        clinical_features = self.clinical_encoder(x_clinical)
        image_features = self.image_encoder(x_image)
        fused = torch.cat([clinical_features, image_features], dim=1)
        return self.classifier(fused).squeeze()


class LateFusionModel(nn.Module):
    """Learnable weighted average of the two branches' independent predictions."""

    def __init__(self, clinical_model: nn.Module, image_model: nn.Module):
        super().__init__()
        self.clinical_model = clinical_model
        self.image_model = image_model
        self.alpha = nn.Parameter(torch.tensor(0.5))  # learned weight

    def forward(self, x_clinical, x_image):
        w = torch.sigmoid(self.alpha)
        clinical_pred = self.clinical_model(x_clinical)
        image_pred = self.image_model(x_image)
        return w * clinical_pred + (1 - w) * image_pred
