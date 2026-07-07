"""
src/compressors/truncation.py

Prefix truncation baseline slicing the first target_dim coordinates.
"""

import torch
import torch.nn.functional as F
from .base import BaseCompressor

class TruncationCompressor(BaseCompressor):
    def __init__(self, input_dim: int = 768, target_dim: int = 128, normalize: bool = True, **kwargs):
        super().__init__(input_dim=input_dim, target_dim=target_dim, **kwargs)
        self.normalize = normalize

    def forward(self, x: torch.Tensor, return_reconstruction: bool = False):
        compressed = x[:, :self.target_dim]
        if self.normalize:
            compressed = F.normalize(compressed, p=2, dim=-1)

        if return_reconstruction:
            # Zero-pad truncated tail for approximate reconstruction comparison
            pad_dim = self.input_dim - self.target_dim
            reconstructed = F.pad(compressed, (0, pad_dim))
            return compressed, reconstructed
        return compressed
