"""
src/compressors/learned.py

Learned Compressor (Version 1).
Primary trainable compression method combining InfoNCE retrieval loss on MS MARCO triplets
with an auxiliary MSE reconstruction loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseCompressor

class LearnedCompressor(BaseCompressor):
    def __init__(self, input_dim: int = 768, target_dim: int = 128, hidden_dim: int = 512, normalize: bool = True, dropout: float = 0.1, **kwargs):
        super().__init__(input_dim=input_dim, target_dim=target_dim, **kwargs)
        self.is_trainable = True
        self.normalize = normalize

        # Bottleneck Encoder (Upgraded with Input LayerNorm & Dropout)
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, target_dim)
        )

        # Auxiliary Decoder (Upgraded with Dropout)
        self.decoder = nn.Sequential(
            nn.Linear(target_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x: torch.Tensor, return_reconstruction: bool = False):
        compressed = self.encoder(x)
        if self.normalize:
            compressed = F.normalize(compressed, p=2, dim=-1, eps=1e-6)

        if return_reconstruction:
            reconstructed = self.decoder(compressed)
            if self.normalize:
                reconstructed = F.normalize(reconstructed, p=2, dim=-1, eps=1e-6)
            return compressed, reconstructed
        return compressed

