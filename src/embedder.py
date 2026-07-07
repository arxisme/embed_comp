"""
src/embedder.py

Offline loader and inference handler for EmbeddingGemma (or local 768d embedding models).
"""

import os
import hashlib

# Ensure offline HuggingFace cache is configured so custom remote models (like Jina's XLM-RoBERTa LoRA)
# can be found without internet access on cluster compute nodes!
for potential_cache in [os.path.abspath("models/.cache"), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", ".cache")]:
    if os.path.exists(potential_cache):
        os.environ["HF_HOME"] = potential_cache
        os.environ["HF_MODULES_CACHE"] = os.path.join(potential_cache, "modules")
        os.environ["TRANSFORMERS_CACHE"] = potential_cache
        break

from typing import List, Union
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

class MRLModelLoader:
    def __init__(self, model_path: str, device: str = "cpu"):
        self.model_path = model_path
        self.device = device
        self.model = None
        self.tokenizer = None
        self.dim = 768
        self._load_model()

    def _load_model(self):
        if not os.path.exists(self.model_path):
            print(f"Warning: Model directory '{self.model_path}' not found. Using offline synthetic 768d embedder.")
            self.model = None
            return

        try:
            from sentence_transformers import SentenceTransformer
            print(f"Trying SentenceTransformer loading from '{self.model_path}'...")
            try:
                self.model = SentenceTransformer(self.model_path, trust_remote_code=True, device=self.device, tokenizer_kwargs={"fix_mistral_regex": True})
            except TypeError:
                self.model = SentenceTransformer(self.model_path, trust_remote_code=True, device=self.device)
            self.tokenizer = getattr(self.model, "tokenizer", None) or getattr(self.model[0], "tokenizer", None)
            if self.tokenizer and hasattr(self.tokenizer, "fix_mistral_regex"):
                self.tokenizer.fix_mistral_regex = True
            self.model.eval()
            print("Offline SentenceTransformer loaded successfully.")
        except Exception as e_st:
            print(f"Notice: SentenceTransformer load failed ({e_st}). Trying AutoModel...")
            try:
                from transformers import AutoTokenizer, AutoModel
                print(f"Loading local offline model from '{self.model_path}'...")
                try:
                    self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True, fix_mistral_regex=True)
                except TypeError:
                    self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
                if self.tokenizer and hasattr(self.tokenizer, "fix_mistral_regex"):
                    self.tokenizer.fix_mistral_regex = True
                self.model = AutoModel.from_pretrained(self.model_path, trust_remote_code=True).to(self.device)
                self.model.eval()
                print("Offline AutoModel loaded successfully.")
            except Exception as e:
                print(f"\n[CRITICAL WARNING] Could not load transformer model directly from '{self.model_path}'.")
                print(f"[CRITICAL WARNING] Reason: {e}")
                print(f"[CRITICAL WARNING] Falling back to offline deterministic hash embedder! Recall metrics will be ~0.0000!\n")
                self.model = None

        if self.model is None and os.path.exists(os.path.join(self.model_path, "config.json")):
            try:
                import json
                with open(os.path.join(self.model_path, "config.json"), "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                    self.dim = cfg.get("hidden_size", cfg.get("d_model", 768))
            except Exception:
                pass
        elif self.model is not None and hasattr(self.model, "config"):
            self.dim = getattr(self.model.config, "hidden_size", getattr(self.model.config, "d_model", 768))

    @torch.no_grad()
    def encode(self, texts: Union[str, List[str]], batch_size: int = 32, normalize: bool = True, show_progress: bool = False) -> torch.Tensor:
        if isinstance(texts, str):
            texts = [texts]

        if self.model is None or self.tokenizer is None:
            # Deterministic hash-based 768d representation for offline testing / mock mode
            embeddings = []
            for t in texts:
                h = hashlib.sha256(t.encode("utf-8")).digest()
                seed = int.from_bytes(h[:4], "little")
                rng = np.random.RandomState(seed)
                vec = rng.randn(self.dim).astype(np.float32)
                if normalize:
                    vec = vec / (np.linalg.norm(vec) + 1e-12)
                embeddings.append(vec)
            return torch.tensor(np.stack(embeddings), dtype=torch.float32, device=self.device)

        if self.model is not None and hasattr(self.model, "encode") and callable(getattr(self.model, "encode")):
            try:
                embs = self.model.encode(texts, batch_size=batch_size)
            except TypeError:
                embs = self.model.encode(texts)
            if isinstance(embs, np.ndarray):
                embs = torch.tensor(embs, dtype=torch.float32, device=self.device)
            elif isinstance(embs, torch.Tensor):
                embs = embs.to(self.device)
            if normalize:
                embs = nn.functional.normalize(embs, p=2, dim=-1)
            return embs

        all_embeddings = []
        iterator = range(0, len(texts), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Encoding texts")

        for i in iterator:
            batch_texts = texts[i : i + batch_size]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(self.device)

            outputs = self.model(**encoded)
            # Use mean pooling over token embeddings (masking padding tokens)
            attention_mask = encoded["attention_mask"].unsqueeze(-1)
            token_embeddings = outputs.last_hidden_state
            sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
            sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
            mean_pooled = sum_embeddings / sum_mask

            if normalize:
                mean_pooled = nn.functional.normalize(mean_pooled, p=2, dim=1)

            all_embeddings.append(mean_pooled.cpu())

        return torch.cat(all_embeddings, dim=0).to(self.device)

# Backward compatibility alias
EmbeddingGemmaLoader = MRLModelLoader
