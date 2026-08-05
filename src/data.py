"""
src/data.py

Dataset loaders for MS MARCO triplet training and BEIR benchmark zero-shot evaluation.
"""

import os
import json
from typing import List, Dict, Tuple, Any
import torch
from torch.utils.data import Dataset, DataLoader

class MSMarcoTripletDataset(Dataset):
    """
    Dataset representing MS MARCO triplets and advanced multi-positive/multi-negative records.
    Pre-encodes texts into 768d EmbeddingGemma embeddings if an embedder is supplied.
    Seamlessly supports both legacy format ('query', 'pos', 'neg') and advanced format ('query', 'pos_list', 'neg_list').
    """
    def __init__(self, triplets_path: str, embedder=None, max_samples: int = None):
        self.records = []
        if os.path.exists(triplets_path):
            with open(triplets_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    query = data.get("query", "")

                    # Handle positive passages (legacy vs advanced)
                    if "pos_list" in data:
                        pos_list = data["pos_list"]
                    elif "pos" in data:
                        pos_list = [data["pos"]]
                    else:
                        pos_list = []

                    # Handle negative passages and weights (legacy vs advanced)
                    if "neg_list" in data:
                        neg_items = data["neg_list"]
                        neg_list = [item["text"] if isinstance(item, dict) else str(item) for item in neg_items]
                        neg_weights = [float(item.get("weight", 1.0)) if isinstance(item, dict) else 1.0 for item in neg_items]
                    elif "neg" in data:
                        neg_list = [data["neg"]]
                        neg_weights = [1.0]
                    else:
                        neg_list = []
                        neg_weights = []

                    if query and pos_list and neg_list:
                        self.records.append({
                            "query": query,
                            "pos_list": pos_list,
                            "neg_list": neg_list,
                            "neg_weights": neg_weights
                        })
                    if max_samples and len(self.records) >= max_samples:
                        break

        self.embedder = embedder
        self.preencoded = False
        self.q_embs = None
        self.pos_embs = None
        self.neg_embs = None
        self.neg_weights = None

        if self.embedder is not None and len(self.records) > 0:
            self._preencode_all()

    def _preencode_all(self):
        print(f"Pre-encoding {len(self.records)} queries and their multi-passage lists...")
        all_queries = [rec["query"] for rec in self.records]
        
        all_positives = []
        pos_indices = []
        for rec in self.records:
            start_idx = len(all_positives)
            all_positives.extend(rec["pos_list"])
            pos_indices.append(list(range(start_idx, len(all_positives))))

        all_negatives = []
        neg_indices = []
        for rec in self.records:
            start_idx = len(all_negatives)
            all_negatives.extend(rec["neg_list"])
            neg_indices.append(list(range(start_idx, len(all_negatives))))

        # Encode in batches
        q_embs_flat = self.embedder.encode(all_queries, batch_size=32)
        pos_embs_flat = self.embedder.encode(all_positives, batch_size=32) if all_positives else torch.empty(0, q_embs_flat.shape[-1])
        neg_embs_flat = self.embedder.encode(all_negatives, batch_size=32) if all_negatives else torch.empty(0, q_embs_flat.shape[-1])

        self.q_embs = []
        self.pos_embs = []
        self.neg_embs = []
        self.neg_weights = []

        for i, rec in enumerate(self.records):
            self.q_embs.append(q_embs_flat[i])
            
            p_idx = pos_indices[i]
            self.pos_embs.append(pos_embs_flat[p_idx] if p_idx else torch.empty(0, q_embs_flat.shape[-1]))
            
            n_idx = neg_indices[i]
            self.neg_embs.append(neg_embs_flat[n_idx] if n_idx else torch.empty(0, q_embs_flat.shape[-1]))
            self.neg_weights.append(torch.tensor(rec["neg_weights"], dtype=torch.float32))

        self.preencoded = True
        print("Pre-encoding complete.")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        if self.preencoded:
            return {
                "q_emb": self.q_embs[idx],
                "pos_emb": self.pos_embs[idx],
                "neg_emb": self.neg_embs[idx],
                "neg_weight": self.neg_weights[idx]
            }
        return self.records[idx]

def triplet_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function for DataLoader.
    Dynamically zero-pads pos_emb and neg_emb to the max number of passages in the batch,
    and generates boolean pos_mask and aligned neg_weight tensors.
    """
    if not batch:
        return {}

    if "q_emb" in batch[0]:
        B = len(batch)
        D = batch[0]["q_emb"].shape[-1]

        q_emb_batch = torch.stack([s["q_emb"] for s in batch], dim=0)

        max_pos = max(1, max(s["pos_emb"].shape[0] for s in batch))
        pos_emb_batch = torch.zeros(B, max_pos, D, dtype=torch.float32)
        pos_mask_batch = torch.zeros(B, max_pos, dtype=torch.bool)

        for i, s in enumerate(batch):
            m = s["pos_emb"].shape[0]
            if m > 0:
                pos_emb_batch[i, :m] = s["pos_emb"]
                pos_mask_batch[i, :m] = True

        max_neg = max(1, max(s["neg_emb"].shape[0] for s in batch))
        neg_emb_batch = torch.zeros(B, max_neg, D, dtype=torch.float32)
        neg_weight_batch = torch.zeros(B, max_neg, dtype=torch.float32)

        for i, s in enumerate(batch):
            k = s["neg_emb"].shape[0]
            if k > 0:
                neg_emb_batch[i, :k] = s["neg_emb"]
                neg_weight_batch[i, :k] = s["neg_weight"]

        return {
            "q_emb": q_emb_batch,
            "pos_emb": pos_emb_batch,
            "pos_mask": pos_mask_batch,
            "neg_emb": neg_emb_batch,
            "neg_weight": neg_weight_batch
        }
    else:
        return {
            "query": [s["query"] for s in batch],
            "pos_list": [s["pos_list"] for s in batch],
            "neg_list": [s["neg_list"] for s in batch],
            "neg_weights": [s["neg_weights"] for s in batch]
        }

def get_triplet_dataloader(triplets_path: str, embedder=None, batch_size: int = 32, max_samples: int = None, shuffle: bool = True) -> DataLoader:
    dataset = MSMarcoTripletDataset(triplets_path, embedder=embedder, max_samples=max_samples)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=triplet_collate_fn)

class BEIREvaluationDataset:
    """
    Loads BEIR evaluation dataset components (queries, corpus, qrels).
    """
    def __init__(self, eval_dir: str, max_queries: int = None):
        self.eval_dir = eval_dir
        self.queries: Dict[str, str] = {}
        self.corpus: Dict[str, str] = {}
        self.qrels: Dict[str, Dict[str, int]] = {}
        self._load_beir(max_queries)

    def _load_beir(self, max_queries: int = None):
        queries_path = os.path.join(self.eval_dir, "queries.jsonl")
        corpus_path = os.path.join(self.eval_dir, "corpus.jsonl")
        qrels_path = os.path.join(self.eval_dir, "qrels.tsv")

        if os.path.exists(queries_path):
            with open(queries_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    self.queries[str(data["_id"])] = data.get("text", "")
                    if max_queries and len(self.queries) >= max_queries:
                        break

        if os.path.exists(corpus_path):
            with open(corpus_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    title = data.get("title", "")
                    text = data.get("text", "")
                    combined = f"{title} {text}".strip()
                    self.corpus[str(data["_id"])] = combined

        if os.path.exists(qrels_path):
            with open(qrels_path, "r", encoding="utf-8") as f:
                header = next(f, None)
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) >= 3:
                        qid, docid, score = parts[0], parts[1], int(parts[2])
                        if qid not in self.qrels:
                            self.qrels[qid] = {}
                        self.qrels[qid][docid] = score
