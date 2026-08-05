"""
src/trainer.py

Trainer module responsible for fitting and training compression models.
Implements Query-Directed Cross-Attention Pooling + Teacher-Weighted Soft-InfoNCE contrastive loss
with auxiliary MSE reconstruction loss for Learned Compressors.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm
from .config import ExperimentConfig
from .compressors.base import BaseCompressor
from .compressors.learned import LearnedCompressor
from .compressors.learned_v2 import LearnedCompressorV2
from .compressors.attention import CrossAttentionPooler
from .losses import SoftInfoNCELoss, InfoNCEWithHardNegAndMSE, DatasetNegInfoNCEWithMSE

class CompressorTrainer:
    def __init__(self, config: ExperimentConfig, embedder, dataloader):
        self.config = config
        self.embedder = embedder
        self.dataloader = dataloader
        self.device = config.device
        
        # Initialize modular attention pooler and contrastive loss
        self.pooler = CrossAttentionPooler()
        self.loss_fn = SoftInfoNCELoss(
            temperature=config.temperature,
            gamma=getattr(config, "gamma", 1.0)
        )
        self.learned_loss_fn = InfoNCEWithHardNegAndMSE(
            temperature=config.temperature,
            mse_weight=config.recon_weight
        )
        self.v2_loss_fn = DatasetNegInfoNCEWithMSE(
            temperature=config.temperature,
            mse_weight=config.recon_weight,
        )

    def fit_or_train(self, compressor: BaseCompressor):
        if compressor.is_trainable:
            self._train(compressor)
        elif compressor.requires_fit:
            self._fit(compressor)
        else:
            pass

    def _fit(self, compressor: BaseCompressor):
        print(f"Fitting non-gradient compressor '{self.config.method}' on MS MARCO training embeddings...")
        sample_embs = []
        max_fit_samples = 4096
        count = 0
        for batch in self.dataloader:
            if "q_emb" in batch:
                q = batch["q_emb"].to(self.device)
                p = batch["pos_emb"].to(self.device)
                if "pos_mask" in batch:
                    mask = batch["pos_mask"].to(self.device)
                    p_valid = p[mask]
                else:
                    p_valid = p.view(-1, p.shape[-1])
                embs = torch.cat([q, p_valid], dim=0)
            else:
                q_embs = self.embedder.encode(batch["query"], batch_size=len(batch["query"])).to(self.device)
                pos_embs = self.embedder.encode(batch["pos"], batch_size=len(batch["pos"])).to(self.device)
                embs = torch.cat([q_embs, pos_embs], dim=0)
            sample_embs.append(embs)
            count += len(embs)
            if count >= max_fit_samples:
                break

        if sample_embs:
            all_embs = torch.cat(sample_embs, dim=0).to(self.device)
            compressor.to(self.device)
            compressor.fit(all_embs)
            print("Fitting complete.")

            ckpt_dir = os.path.join("models", self.config.method)
            os.makedirs(ckpt_dir, exist_ok=True)
            ckpt_path = os.path.join(ckpt_dir, f"compressor_{compressor.target_dim}.pt")
            compressor.save_checkpoint(ckpt_path)
            print(f"Fitted compressor saved to '{ckpt_path}'.")

    def _train(self, compressor: BaseCompressor):
        print(f"Starting training for '{self.config.method}' over {self.config.epochs} epochs (gamma={self.config.gamma})...")
        compressor.to(self.device)
        compressor.train()
        optimizer = AdamW(compressor.parameters(), lr=self.config.lr)

        for epoch in range(1, self.config.epochs + 1):
            total_loss = 0.0
            steps = 0

            for batch in self.dataloader:
                if self.config.dry_run and steps >= 2:
                    break

                optimizer.zero_grad()

                if "q_emb" in batch:
                    q_emb = batch["q_emb"].to(self.device)
                    pos_emb = batch["pos_emb"].to(self.device)
                    pos_mask = batch.get("pos_mask", None)
                    if pos_mask is not None:
                        pos_mask = pos_mask.to(self.device)
                    neg_emb = batch["neg_emb"].to(self.device)
                    neg_weight = batch.get("neg_weight", None)
                    if neg_weight is not None:
                        neg_weight = neg_weight.to(self.device)
                else:
                    q_emb = self.embedder.encode(batch["query"]).to(self.device)
                    pos_emb = self.embedder.encode(batch["pos"]).to(self.device)
                    pos_mask = None
                    neg_emb = self.embedder.encode(batch["neg"]).to(self.device)
                    neg_weight = None

                B = q_emb.shape[0]
                if B == 0:
                    continue

                # Ensure 3D tensors for pos_emb (B, M, D) and neg_emb (B, K, D)
                if pos_emb.dim() == 2:
                    pos_emb = pos_emb.unsqueeze(1)
                if pos_mask is None:
                    pos_mask = torch.ones(pos_emb.shape[:2], dtype=torch.bool, device=self.device)
                if neg_emb.dim() == 2:
                    neg_emb = neg_emb.unsqueeze(1)
                if neg_weight is None:
                    neg_weight = torch.ones(neg_emb.shape[:2], dtype=torch.float32, device=self.device)

                # Compress query, positives, and negatives
                q_comp, q_rec = compressor(q_emb, return_reconstruction=True)

                B_p, M, D_p = pos_emb.shape
                pos_comp_flat, pos_rec_flat = compressor(pos_emb.view(-1, D_p), return_reconstruction=True)
                pos_comp = pos_comp_flat.view(B_p, M, -1)
                pos_rec = pos_rec_flat.view(B_p, M, D_p) if pos_rec_flat is not None else None

                B_n, K, D_n = neg_emb.shape
                neg_comp_flat, neg_rec_flat = compressor(neg_emb.view(-1, D_n), return_reconstruction=True)
                neg_comp = neg_comp_flat.view(B_n, K, -1)
                neg_rec = neg_rec_flat.view(B_n, K, D_n) if neg_rec_flat is not None else None

                if isinstance(compressor, LearnedCompressorV2) or self.config.method.lower() == "learned_v2":
                    # V2: compress query, first positive, and ALL dataset negatives.
                    # neg_emb shape: (B, N, D) where N = negatives per query (up to 8).
                    # TopKHardNegInfoNCEWithMSE uses all N dataset negs as explicit
                    # hard negatives in the logit vector, then mines K more in-batch.
                    z_q, rec_q = compressor(q_emb, return_reconstruction=True)
                    orig_p     = pos_emb[:, 0, :] if pos_emb.dim() == 3 else pos_emb
                    z_p, rec_p = compressor(orig_p, return_reconstruction=True)

                    # Compress all N neg slots in one forward pass: (B, N, D) → (B*N, D)
                    orig_n     = neg_emb if neg_emb.dim() == 3 else neg_emb.unsqueeze(1)
                    B_n, N, D_n = orig_n.shape
                    z_n_flat, rec_n_flat = compressor(orig_n.view(-1, D_n), return_reconstruction=True)
                    z_n   = z_n_flat.view(B_n, N, -1)        # (B, N, target_dim)
                    rec_n = rec_n_flat.view(B_n, N, D_n)     # (B, N, input_dim)

                    loss, _, _ = self.v2_loss_fn(
                        z_q, z_p, z_n,
                        rec_q, rec_p, rec_n,
                        q_emb, orig_p, orig_n,
                    )

                elif isinstance(compressor, LearnedCompressor) or self.config.method.lower() == "learned":
                    # Extract single positive and negative slice for InfoNCEWithHardNegAndMSE
                    z_p = pos_comp[:, 0, :] if pos_comp.dim() == 3 else pos_comp
                    z_n = neg_comp[:, 0, :] if neg_comp.dim() == 3 else neg_comp
                    rec_p = pos_rec[:, 0, :] if pos_rec is not None and pos_rec.dim() == 3 else pos_rec
                    rec_n = neg_rec[:, 0, :] if neg_rec is not None and neg_rec.dim() == 3 else neg_rec
                    orig_p = pos_emb[:, 0, :] if pos_emb.dim() == 3 else pos_emb
                    orig_n = neg_emb[:, 0, :] if neg_emb.dim() == 3 else neg_emb
                    
                    loss, _, _ = self.learned_loss_fn(
                        q_comp, z_p, z_n,
                        q_rec, rec_p, rec_n,
                        q_emb, orig_p, orig_n
                    )
                else:
                    # 1. Query-Directed Cross-Attention Pooling over positive passages
                    e_pos, _ = self.pooler(q_comp, pos_comp, pos_mask)

                    # 2. Teacher-Weighted Soft-InfoNCE Contrastive Loss
                    infonce = self.loss_fn(q_comp, e_pos, neg_comp, neg_weight)

                    # 3. Auxiliary MSE Reconstruction Loss (evaluated only on valid non-padded passages)
                    if q_rec is not None and pos_rec is not None and neg_rec is not None:
                        pos_mse = F.mse_loss(pos_rec[pos_mask], pos_emb[pos_mask]) if pos_mask.any() else 0.0
                        neg_valid = neg_weight > 0
                        neg_mse = F.mse_loss(neg_rec[neg_valid], neg_emb[neg_valid]) if neg_valid.any() else 0.0
                        recon_loss = (F.mse_loss(q_rec, q_emb) + pos_mse + neg_mse) / 3.0
                    else:
                        recon_loss = 0.0

                    loss = infonce + self.config.recon_weight * recon_loss

                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                steps += 1

            avg_loss = total_loss / max(1, steps)
            print(f"Epoch {epoch}/{self.config.epochs} | Avg Loss: {avg_loss:.4f}")

        # Save independent checkpoint per dimension
        ckpt_dir = os.path.join("models", self.config.method)
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, f"compressor_{compressor.target_dim}.pt")
        compressor.save_checkpoint(ckpt_path)
        print(f"Compressor training complete. Checkpoint saved to '{ckpt_path}'.")
