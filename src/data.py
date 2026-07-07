"""
src/data.py

Dataset loaders for MS MARCO triplet training and BEIR benchmark zero-shot evaluation.
"""

import os
import json
from typing import List, Dict, Tuple
import torch
from torch.utils.data import Dataset, DataLoader

class MSMarcoTripletDataset(Dataset):
    """
    Dataset representing MS MARCO triplets (Query, Positive Passage, Negative Passage).
    Pre-encodes texts into 768d EmbeddingGemma embeddings if an embedder is supplied.
    """
    def __init__(self, triplets_path: str, embedder=None, max_samples: int = None):
        self.triplets = []
        if os.path.exists(triplets_path):
            with open(triplets_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    self.triplets.append(json.loads(line))
                    if max_samples and len(self.triplets) >= max_samples:
                        break

        self.embedder = embedder
        self.preencoded = False
        self.q_embs = None
        self.pos_embs = None
        self.neg_embs = None

        if self.embedder is not None and len(self.triplets) > 0:
            self._preencode_all()

    def _preencode_all(self):
        queries = [item["query"] for item in self.triplets]
        positives = [item["pos"] for item in self.triplets]
        negatives = [item["neg"] for item in self.triplets]

        self.q_embs = self.embedder.encode(queries, batch_size=32)
        self.pos_embs = self.embedder.encode(positives, batch_size=32)
        self.neg_embs = self.embedder.encode(negatives, batch_size=32)
        self.preencoded = True

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx: int):
        if self.preencoded:
            return {
                "q_emb": self.q_embs[idx],
                "pos_emb": self.pos_embs[idx],
                "neg_emb": self.neg_embs[idx]
            }
        return self.triplets[idx]

def get_triplet_dataloader(triplets_path: str, embedder=None, batch_size: int = 32, max_samples: int = None, shuffle: bool = True) -> DataLoader:
    dataset = MSMarcoTripletDataset(triplets_path, embedder=embedder, max_samples=max_samples)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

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
