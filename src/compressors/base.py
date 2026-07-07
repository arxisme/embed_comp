"""
src/compressors/base.py

Abstract base class for all embedding compression modules.
"""

import os
import torch
import torch.nn as nn

class BaseCompressor(nn.Module):
    def __init__(self, input_dim: int = 768, target_dim: int = 128, **kwargs):
        super().__init__()
        self.input_dim = input_dim
        self.target_dim = target_dim
        self.is_trainable = False
        self.requires_fit = False

    def forward(self, x: torch.Tensor, return_reconstruction: bool = False):
        """
        Compresses input embedding tensor x of shape (N, input_dim).
        If return_reconstruction is True and the method supports decoding, returns (compressed, reconstructed).
        Otherwise returns compressed tensor of shape (N, target_dim).
        """
        raise NotImplementedError

    def fit(self, embeddings: torch.Tensor, **kwargs):
        """
        Fits non-gradient compression models (e.g. PCA / SVD) given sample embeddings.
        """
        pass

    def save_checkpoint(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save(self.state_dict(), path)

    def load_checkpoint(self, path: str, device: str = "cpu"):
        if os.path.exists(path):
            self.load_state_dict(torch.load(path, map_location=device))
        else:
            print(f"Warning: Checkpoint '{path}' not found.")
