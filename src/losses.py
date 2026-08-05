"""
src/losses.py

Teacher-Weighted Soft-InfoNCE Contrastive Loss module.
Implements power-law negative distractor weighting w_j = (1 - s_j)^gamma using numerically stable logsumexp.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class SoftInfoNCELoss(nn.Module):
    """
    Soft-InfoNCE Contrastive Loss with Power-Law Teacher Weighting.
    
    For query q, pooled positive e_pos, and negative distractors n_j with weights w_j = (1 - s_j)^gamma:
    L = -log( exp(sim(q, e_pos)/tau) / [ exp(sim(q, e_pos)/tau) + sum_j w_j * exp(sim(q, n_j)/tau) ] )
    
    Uses logsumexp formulation for 100% numerical stability without overflow/underflow.
    """
    def __init__(self, temperature: float = 0.05, gamma: float = 1.0):
        super().__init__()
        self.temperature = temperature
        self.gamma = gamma

    def forward(self, q_emb: torch.Tensor, pos_emb: torch.Tensor, neg_embs: torch.Tensor, neg_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            q_emb: Query embeddings of shape (B, D)
            pos_emb: Pooled positive embeddings of shape (B, D)
            neg_embs: Candidate negative embeddings of shape (B, K, D)
            neg_weights: Linear distractor weights (1 - s_j) of shape (B, K). Padded positions have weight 0.0.
            
        Returns:
            Scalar loss averaged over the batch.
        """
        B, K, D = neg_embs.shape
        
        # 1. Positive cosine similarity scaled by temperature
        # Shape: (B,)
        sim_pos = F.cosine_similarity(q_emb, pos_emb, dim=-1) / self.temperature
        
        # 2. Negative cosine similarities scaled by temperature
        # Shape: (B, K)
        q_exp = q_emb.unsqueeze(1) # (B, 1, D)
        sim_neg = F.cosine_similarity(q_exp, neg_embs, dim=-1) / self.temperature
        
        # 3. Apply Power-Law Weighting: w_j = (1 - s_j)^gamma
        if neg_weights is not None:
            # If gamma == 1.0, this is identity. If gamma > 1.0, non-linearly attenuates related distractors.
            # Padded positions have neg_weights == 0.0, and 0.0 ^ gamma == 0.0.
            w = neg_weights ** self.gamma
        else:
            w = torch.ones((B, K), dtype=torch.float32, device=q_emb.device)
            
        # 4. Numerically stable log-sum-exp denominator calculation
        # Note: w_j * exp(sim_neg) == exp(sim_neg + log(w_j))
        # For padded or zero-weight positions where w_j == 0, log(0) -> -inf, vanishing from sum
        log_w = torch.log(torch.clamp(w, min=1e-12))
        # Mask out exact zero weights to -1e9
        log_w = log_w.masked_fill(w <= 0, -1e9)
        
        weighted_sim_neg = sim_neg + log_w
        
        # Combine positive similarity and weighted negative similarities into single matrix
        # Shape: (B, 1 + K)
        all_sims = torch.cat([sim_pos.unsqueeze(1), weighted_sim_neg], dim=1)
        
        # log_denom = log( exp(sim_pos) + sum_j w_j * exp(sim_neg_j) )
        log_denom = torch.logsumexp(all_sims, dim=1)
        
        # Loss = -(sim_pos - log_denom)
        loss = -(sim_pos - log_denom)
        
        return loss.mean()


class InfoNCEWithHardNegAndMSE(nn.Module):
    """
    Hybrid InfoNCE (with in-batch cross-similarity negatives and explicit hard negatives) + MSE Reconstruction Loss.
    Designed specifically for the LearnedCompressor without affecting other compressors.
    """
    def __init__(self, temperature: float = 0.05, mse_weight: float = 1.0):
        super().__init__()
        self.tau = temperature
        self.mse_weight = mse_weight
        self.mse_loss_fn = nn.MSELoss()

    def forward(self, z_a: torch.Tensor, z_p: torch.Tensor, z_n: torch.Tensor, 
                rec_a: torch.Tensor, rec_p: torch.Tensor, rec_n: torch.Tensor, 
                orig_a: torch.Tensor, orig_p: torch.Tensor, orig_n: torch.Tensor):
        B = z_a.size(0)
        
        # InfoNCE
        pos_sim = (z_a * z_p).sum(dim=-1) / self.tau
        hard_neg_sim = (z_a * z_n).sum(dim=-1) / self.tau
        sim_ap = torch.mm(z_a, z_p.T) / self.tau
        sim_an = torch.mm(z_a, z_n.T) / self.tau

        eye = torch.eye(B, device=z_a.device).bool()
        sim_ap = sim_ap.masked_fill(eye, float('-inf'))

        all_logits = torch.cat([pos_sim.unsqueeze(1), hard_neg_sim.unsqueeze(1), sim_ap, sim_an], dim=1)
        log_denom = torch.logsumexp(all_logits, dim=1)
        loss_infonce = -(pos_sim - log_denom).mean()

        # MSE
        loss_mse = (self.mse_loss_fn(rec_a, orig_a) + 
                    self.mse_loss_fn(rec_p, orig_p) + 
                    self.mse_loss_fn(rec_n, orig_n)) / 3.0
        
        total_loss = loss_infonce + (self.mse_weight * loss_mse)
        return total_loss, loss_infonce, loss_mse


class DatasetNegInfoNCEWithMSE(nn.Module):
    """
    InfoNCE + MSE Reconstruction Loss using dataset-provided hard negatives only.
    Designed for LearnedCompressorV2.

    Each training record supplies N pre-mined hard negatives (teacher-ranked).
    InfoNCE logits per query:
        [sim(z_q[i], z_pos[i]),  sim(z_q[i], z_neg[i,0]), ..., sim(z_q[i], z_neg[i,N-1])]
    Loss = mean cross-entropy with label 0 (positive is always at index 0).

    MSE reconstruction covers queries, positives, and all N negatives.

    Args:
        temperature:  Contrastive softmax temperature (default: 0.05).
        mse_weight:   Weight of the auxiliary MSE reconstruction loss (default: 0.1).
    """

    def __init__(
        self,
        temperature: float = 0.05,
        mse_weight: float = 0.1,
    ):
        super().__init__()
        self.tau = temperature
        self.mse_weight = mse_weight
        self.mse_loss_fn = nn.MSELoss()

    def forward(
        self,
        z_q: torch.Tensor,
        z_pos: torch.Tensor,
        z_neg: torch.Tensor,
        rec_q: torch.Tensor,
        rec_pos: torch.Tensor,
        rec_neg: torch.Tensor,
        orig_q: torch.Tensor,
        orig_pos: torch.Tensor,
        orig_neg: torch.Tensor,
    ):
        """
        Args:
            z_q:      Compressed query embeddings, shape (B, D). L2-normalised.
            z_pos:    Compressed positive embeddings, shape (B, D). L2-normalised.
            z_neg:    Compressed dataset hard-negative embeddings, shape (B, N, D). L2-normalised.
            rec_q:    Decoded query reconstructions, shape (B, input_dim).
            rec_pos:  Decoded positive reconstructions, shape (B, input_dim).
            rec_neg:  Decoded dataset neg reconstructions, shape (B, N, input_dim).
            orig_q:   Original query embeddings before compression, shape (B, input_dim).
            orig_pos: Original positive embeddings before compression, shape (B, input_dim).
            orig_neg: Original dataset neg embeddings before compression, shape (B, N, input_dim).

        Returns:
            total_loss (scalar), infonce_loss (scalar), mse_loss (scalar)
        """
        B, D = z_q.shape

        # ------------------------------------------------------------------ #
        # 1. InfoNCE loss: [pos | N dataset_negs] → CE with label 0          #
        # ------------------------------------------------------------------ #
        # Positive similarity: z_q[i] · z_pos[i] / tau  → (B, 1)
        sim_pos = (z_q * z_pos).sum(dim=-1, keepdim=True) / self.tau

        # Dataset hard-negative similarities: z_q[i] · z_neg[i, n] / tau
        # z_q: (B, D) → (B, 1, D);  z_neg: (B, N, D) → (B, D, N)
        sim_neg = torch.bmm(
            z_q.unsqueeze(1),        # (B, 1, D)
            z_neg.transpose(1, 2),   # (B, D, N)
        ).squeeze(1) / self.tau      # (B, N)

        # Logits: [pos | N dataset_negs] → (B, 1+N)
        logits = torch.cat([sim_pos, sim_neg], dim=1)

        # Target: index 0 is always the positive
        labels = torch.zeros(B, dtype=torch.long, device=z_q.device)
        loss_infonce = F.cross_entropy(logits, labels)

        # ------------------------------------------------------------------ #
        # 2. Auxiliary MSE reconstruction loss (query + pos + all negs)      #
        # ------------------------------------------------------------------ #
        # Flatten (B, N, input_dim) → (B*N, input_dim) for MSELoss
        loss_mse = (
            self.mse_loss_fn(rec_q, orig_q)
            + self.mse_loss_fn(rec_pos, orig_pos)
            + self.mse_loss_fn(rec_neg.view(-1, orig_neg.shape[-1]),
                               orig_neg.view(-1, orig_neg.shape[-1]))
        ) / 3.0

        total_loss = loss_infonce + self.mse_weight * loss_mse
        return total_loss, loss_infonce, loss_mse
