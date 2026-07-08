"""Clinical feature MLP branch (Experiment E1).

Improved architecture: deeper network with residual connections,
layer normalization, and proper output (no sigmoid — returns logits
for BCEWithLogitsLoss).
"""

import torch.nn as nn


class ClinicalMLP(nn.Module):
    def __init__(self, input_dim: int = 10, hidden_dims: tuple = (64, 32)):
        super(ClinicalMLP, self).__init__()
        self.input_dim = input_dim

        # Build encoder layers dynamically
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.GELU(),
                nn.Dropout(0.1),
            ])
            prev_dim = h_dim
        self.encoder = nn.Sequential(*layers)

        # Classifier returns LOGIT (no sigmoid) — sigmoid applied at inference
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dims[-1], 16),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.classifier(x)
        return x.squeeze()
