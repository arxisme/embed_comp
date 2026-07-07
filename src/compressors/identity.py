"""
src/compressors/identity.py

Identity baseline returning original uncompressed embeddings.
"""

import torch
from .base import BaseCompressor

class IdentityCompressor(BaseCompressor):
    def __init__(self, input_dim: int = 768, target_dim: int = 768, **kwargs):
        super().__init__(input_dim=input_dim, target_dim=input_dim, **kwargs)

    def forward(self, x: torch.Tensor, return_reconstruction: bool = False):
        if return_reconstruction:
            return x, x
        return x
