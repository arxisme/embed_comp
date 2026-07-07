"""
src/compressors/random_proj.py

Gaussian Random Projection compressor with orthogonalization.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseCompressor

class RandomProjectionCompressor(BaseCompressor):
    def __init__(self, input_dim: int = 768, target_dim: int = 128, normalize: bool = True, seed: int = 42, **kwargs):
        super().__init__(input_dim=input_dim, target_dim=target_dim, **kwargs)
        self.normalize = normalize

        generator = torch.Generator()
        generator.manual_seed(seed)
        raw_matrix = torch.randn(input_dim, target_dim, generator=generator)
        
        # QR decomposition to make columns orthonormal
        if input_dim >= target_dim:
            q, _ = torch.linalg.qr(raw_matrix)
            proj_matrix = q * math.sqrt(input_dim / target_dim)
        else:
            proj_matrix = raw_matrix / math.sqrt(target_dim)

        self.register_buffer("proj_matrix", proj_matrix)

    def forward(self, x: torch.Tensor, return_reconstruction: bool = False):
        compressed = x @ self.proj_matrix
        if self.normalize:
            compressed = F.normalize(compressed, p=2, dim=-1)

        if return_reconstruction:
            # Pseudo-inverse reconstruction
            pinv = torch.linalg.pinv(self.proj_matrix)
            reconstructed = compressed @ pinv
            return compressed, reconstructed
        return compressed
