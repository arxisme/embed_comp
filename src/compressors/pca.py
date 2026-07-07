"""
src/compressors/pca.py

Principal Component Analysis (PCA) projection compressor.
Fits orthogonal projection matrix on training embeddings via SVD.
"""

import torch
import torch.nn.functional as F
from .base import BaseCompressor

class PCACompressor(BaseCompressor):
    def __init__(self, input_dim: int = 768, target_dim: int = 128, normalize: bool = True, **kwargs):
        super().__init__(input_dim=input_dim, target_dim=target_dim, **kwargs)
        self.is_trainable = False
        self.requires_fit = True
        self.normalize = normalize
        self.register_buffer("mean", torch.zeros(input_dim))
        self.register_buffer("components", torch.eye(input_dim)[:, :target_dim])
        self.is_fitted = False

    def fit(self, embeddings: torch.Tensor, **kwargs):
        N, D = embeddings.shape
        mean = embeddings.mean(dim=0)
        centered = embeddings - mean

        # Compute SVD using PyTorch
        if N < D:
            # SVD on smaller N x N Gram matrix if N is small
            U, S, Vh = torch.linalg.svd(centered, full_matrices=False)
            components = Vh.T[:, :self.target_dim]
        else:
            # Exact covariance eigendecomposition
            cov = (centered.T @ centered) / (N - 1)
            evals, evecs = torch.linalg.eigh(cov)
            # Sort descending
            idx = torch.argsort(evals, descending=True)
            evecs = evecs[:, idx]
            components = evecs[:, :self.target_dim]

        self.mean.copy_(mean)
        self.components.copy_(components)
        self.is_fitted = True

    def forward(self, x: torch.Tensor):
        if not self.is_fitted:
            raise RuntimeError("PCACompressor must be fitted before calling forward().")

        centered = x - self.mean
        compressed = centered @ self.components
        if self.normalize:
            compressed = F.normalize(compressed, p=2, dim=-1)

        return compressed
