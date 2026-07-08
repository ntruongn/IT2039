"""Risk-stratification head for E4 (image-based) and E5 (multimodal).

3-class softmax head (Low/Intermediate/High) with intermediate layers
and GELU activation for better gradient flow.
"""

import torch.nn as nn


class RiskStratificationHead(nn.Module):
    """Embedding -> deeper classifier -> 3-class logits (no softmax)."""

    def __init__(self, embedding_dim: int, num_classes: int = 3):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, embedding):
        return self.classifier(embedding)
