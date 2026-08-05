"""
src/compressors/attention.py

Modular Query-Directed Cross-Attention Pooling module.
Combines multiple candidate positive passage embeddings into a single representative vector
by computing scaled dot-product attention scores against the query embedding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from .base import BaseCompressor

class CrossAttentionPooler(nn.Module):
    """
    Query-Directed Cross-Attention Pooling module.
    
    Given query embedding q of shape (B, D) and candidate positive passage embeddings P of shape (B, M, D),
    computes attention weights alpha_i and outputs the weighted summary vector e_pos = sum(alpha_i * p_i).
    Zero-padded positions (indicated by pos_mask == False) are assigned -1e9 score to receive 0% attention weight.
    """
    def __init__(self):
        super().__init__()

    def forward(self, q_emb: torch.Tensor, pos_embs: torch.Tensor, pos_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q_emb: Query embeddings of shape (B, D)
            pos_embs: Candidate positive embeddings of shape (B, M, D)
            pos_mask: Boolean mask of shape (B, M) where True indicates valid passage and False indicates zero-padding
            
        Returns:
            e_pos: Pooled positive representation of shape (B, D)
            attn_weights: Attention distribution of shape (B, M)
        """
        B, M, D = pos_embs.shape
        
        # Expand query to (B, 1, D) for broadcasting dot product
        q_exp = q_emb.unsqueeze(1)
        
        # Scaled dot-product attention score: z_i = (q . p_i) / sqrt(D)
        # Shape: (B, M)
        scores = (q_exp * pos_embs).sum(dim=-1) / (D ** 0.5)
        
        # Apply mask for zero-padded positions
        if pos_mask is not None:
            # Replace padded positions with -1e9 so exp(-1e9) -> 0 after softmax
            scores = scores.masked_fill(~pos_mask, -1e9)
            
        # Softmax over candidate passages
        attn_weights = F.softmax(scores, dim=-1)
        
        # Compute weighted sum: e_pos = sum_i(alpha_i * p_i)
        # Shape: (B, M, 1) * (B, M, D) -> sum over M -> (B, D)
        e_pos = (attn_weights.unsqueeze(-1) * pos_embs).sum(dim=1)
        
        return e_pos, attn_weights

class AttentionCompressor(BaseCompressor):
    """
    Attention-based Embedding Compressor.
    
    Reshapes input embeddings into a sequence of latent feature tokens and applies
    Multi-Head Self-Attention (MHSA) to capture inter-feature dependencies before
    compressing to the target dimensionality. Includes an auxiliary attention-based
    reconstruction decoder for training regularizer support.
    """
    def __init__(self, input_dim: int = 768, target_dim: int = 128, num_heads: int = 8, hidden_dim: int = 512, normalize: bool = True, **kwargs):
        super().__init__(input_dim=input_dim, target_dim=target_dim, **kwargs)
        self.is_trainable = True
        self.normalize = normalize
        
        self.num_tokens = 8
        token_dim = hidden_dim // self.num_tokens
        if token_dim % num_heads != 0:
            num_heads = 4 if token_dim % 4 == 0 else (2 if token_dim % 2 == 0 else 1)
        self.token_dim = token_dim
        self.num_heads = num_heads
        
        # Encoder
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.enc_norm1 = nn.LayerNorm(self.token_dim)
        self.enc_attn = nn.MultiheadAttention(embed_dim=self.token_dim, num_heads=self.num_heads, batch_first=True)
        self.enc_norm2 = nn.LayerNorm(self.token_dim)
        self.enc_ffn = nn.Sequential(
            nn.Linear(self.token_dim, self.token_dim * 2),
            nn.GELU(),
            nn.Linear(self.token_dim * 2, self.token_dim)
        )
        self.out_proj = nn.Linear(hidden_dim, target_dim)
        
        # Decoder (for auxiliary reconstruction loss)
        self.dec_in_proj = nn.Linear(target_dim, hidden_dim)
        self.dec_norm1 = nn.LayerNorm(self.token_dim)
        self.dec_attn = nn.MultiheadAttention(embed_dim=self.token_dim, num_heads=self.num_heads, batch_first=True)
        self.dec_norm2 = nn.LayerNorm(self.token_dim)
        self.dec_ffn = nn.Sequential(
            nn.Linear(self.token_dim, self.token_dim * 2),
            nn.GELU(),
            nn.Linear(self.token_dim * 2, self.token_dim)
        )
        self.dec_out_proj = nn.Linear(hidden_dim, input_dim)
        
    def _attn_block(self, x: torch.Tensor, attn: nn.Module, norm1: nn.Module, norm2: nn.Module, ffn: nn.Module) -> torch.Tensor:
        residual = x
        x_norm = norm1(x)
        attn_out, _ = attn(x_norm, x_norm, x_norm)
        x = residual + attn_out
        
        residual = x
        x_norm = norm2(x)
        ffn_out = ffn(x_norm)
        x = residual + ffn_out
        return x

    def forward(self, x: torch.Tensor, return_reconstruction: bool = False):
        B = x.shape[0]
        # Encoder
        h = self.in_proj(x).view(B, self.num_tokens, self.token_dim)
        h = self._attn_block(h, self.enc_attn, self.enc_norm1, self.enc_norm2, self.enc_ffn)
        compressed = self.out_proj(h.view(B, -1))
        
        if self.normalize:
            compressed = F.normalize(compressed, p=2, dim=-1)
            
        if return_reconstruction:
            h_dec = self.dec_in_proj(compressed).view(B, self.num_tokens, self.token_dim)
            h_dec = self._attn_block(h_dec, self.dec_attn, self.dec_norm1, self.dec_norm2, self.dec_ffn)
            reconstructed = self.dec_out_proj(h_dec.view(B, -1))
            return compressed, reconstructed
            
        return compressed
