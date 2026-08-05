"""
src/compressors/learned_v2.py

Learned Compressor (Version 2).

Extends V1 with top-K in-batch hard negative mining:
- Same bottleneck encoder/decoder architecture as V1
- Training uses TopKHardNegInfoNCEWithMSE loss from losses.py
  which mines the top `num_hard_negatives` hardest negatives
  per query from other queries' positives in each batch.
- Dataset: sentence-transformers/msmarco-msmarco-MiniLM-L6-v3 (triplet-hard, 50k)
  prepared offline via scripts/prepare_v2_dataset.py.

The stored `neg` column from the dataset is ignored at train time;
all negatives are mined in-batch from other positives.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseCompressor


class LearnedCompressorV2(BaseCompressor):
    """
    Bottleneck encoder-decoder compressor trained with top-K in-batch hard negative
    InfoNCE loss (K = num_hard_negatives) plus an auxiliary MSE reconstruction loss.

    Architecture is identical to LearnedCompressor (V1); the difference is in the
    training loss and dataset used, both managed by CompressorTrainer in trainer.py.

    Args:
        input_dim:           Dimensionality of input embeddings (default: 768).
        target_dim:          Dimensionality of compressed embeddings (default: 128).
        hidden_dim:          Hidden layer width in encoder/decoder (default: 512).
        normalize:           L2-normalize compressed embeddings (default: True).
        dropout:             Dropout probability in encoder/decoder (default: 0.1).
        num_hard_negatives:  Number of in-batch hard negatives to mine per query (default: 8).
    """

    def __init__(
        self,
        input_dim: int = 768,
        target_dim: int = 128,
        hidden_dim: int = 512,
        normalize: bool = True,
        dropout: float = 0.1,
        num_hard_negatives: int = 8,
        **kwargs,
    ):
        super().__init__(input_dim=input_dim, target_dim=target_dim, **kwargs)
        self.is_trainable = True
        self.normalize = normalize
        self.num_hard_negatives = num_hard_negatives

        # Bottleneck Encoder (LayerNorm → Linear → GELU → Dropout → Linear)
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, target_dim),
        )

        # Auxiliary Decoder (Linear → GELU → Dropout → Linear)
        self.decoder = nn.Sequential(
            nn.Linear(target_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor, return_reconstruction: bool = False):
        """
        Args:
            x:                    Input embeddings (N, input_dim).
            return_reconstruction: If True, also returns the decoded reconstruction.

        Returns:
            compressed:     L2-normalized compressed embeddings (N, target_dim).
            reconstructed:  Decoded approximation (N, input_dim) — only if return_reconstruction=True.
        """
        compressed = self.encoder(x)
        if self.normalize:
            compressed = F.normalize(compressed, p=2, dim=-1, eps=1e-6)

        if return_reconstruction:
            reconstructed = self.decoder(compressed)
            # NOTE: reconstruction is intentionally NOT normalized — MSE loss
            # is computed against the raw (possibly pre-normalized) input embeddings.
            return compressed, reconstructed

        return compressed
