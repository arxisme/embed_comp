"""
src/compressors/mrl.py

Official Matryoshka Representation Learning (MRL) baseline for EmbeddingGemma.
Since EmbeddingGemma is natively trained with MRL, lower-dimensional representations
are obtained directly by truncating the embedding prefix and optionally L2-normalizing.
Requires zero training, parameters, or reconstruction.
"""

import torch
import torch.nn.functional as F
from .base import BaseCompressor

class MRLCompressor(BaseCompressor):
    def __init__(self, input_dim: int = 768, target_dim: int = 128, normalize: bool = True, **kwargs):
        super().__init__(input_dim=input_dim, target_dim=target_dim, **kwargs)
        self.is_trainable = False
        self.requires_fit = False
        self.normalize = normalize

    def forward(self, x: torch.Tensor, return_reconstruction: bool = False):
        # Simply slice the first target_dim coordinates of the official MRL embedding space
        compressed = x[:, :self.target_dim]
        if self.normalize:
            compressed = F.normalize(compressed, p=2, dim=-1)

        if return_reconstruction:
            return compressed, None
        return compressed
