"""
src/trainer.py

Trainer module responsible for fitting and training compression models.
Implements InfoNCE retrieval loss + reconstruction MSE loss for Learned Compressor Version 1,
and multi-slice contrastive loss for MRL.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm
from .config import ExperimentConfig
from .compressors.base import BaseCompressor

class CompressorTrainer:
    def __init__(self, config: ExperimentConfig, embedder, dataloader):
        self.config = config
        self.embedder = embedder
        self.dataloader = dataloader
        self.device = config.device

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
                embs = torch.cat([batch["q_emb"], batch["pos_emb"]], dim=0).to(self.device)
            else:
                q_embs = self.embedder.encode(batch["query"], batch_size=len(batch["query"]))
                pos_embs = self.embedder.encode(batch["pos"], batch_size=len(batch["pos"]))
                embs = torch.cat([q_embs, pos_embs], dim=0).to(self.device)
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
        print(f"Starting training for '{self.config.method}' over {self.config.epochs} epochs...")
        compressor.to(self.device)
        compressor.train()
        optimizer = AdamW(compressor.parameters(), lr=self.config.lr)
        ce_loss = nn.CrossEntropyLoss()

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
                    neg_emb = batch["neg_emb"].to(self.device)
                else:
                    q_emb = self.embedder.encode(batch["query"]).to(self.device)
                    pos_emb = self.embedder.encode(batch["pos"]).to(self.device)
                    neg_emb = self.embedder.encode(batch["neg"]).to(self.device)

                B = q_emb.shape[0]
                if B == 0:
                    continue

                # Learned Compressor Version 1: InfoNCE + lambda * MSE Reconstruction Loss
                q_comp, q_rec = compressor(q_emb, return_reconstruction=True)
                pos_comp, pos_rec = compressor(pos_emb, return_reconstruction=True)
                neg_comp, neg_rec = compressor(neg_emb, return_reconstruction=True)

                # InfoNCE Loss (In-batch + explicit hard negatives)
                doc_comp = torch.cat([pos_comp, neg_comp], dim=0) # (2B, target_dim)
                logits = (q_comp @ doc_comp.T) / self.config.temperature
                targets = torch.arange(B, device=self.device)
                infonce = ce_loss(logits, targets)

                # MSE Reconstruction Loss
                recon_loss = (F.mse_loss(q_rec, q_emb) + F.mse_loss(pos_rec, pos_emb) + F.mse_loss(neg_rec, neg_emb)) / 3.0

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
