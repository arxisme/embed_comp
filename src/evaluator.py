"""
src/evaluator.py

Retrieval evaluation engine computing Recall@K, MRR@10, and NDCG@10 on BEIR benchmarks.
"""

import math
from typing import Dict, List
import numpy as np
import torch
from .data import BEIREvaluationDataset

class RetrievalEvaluator:
    def __init__(self, eval_dataset: BEIREvaluationDataset, device: str = "cpu"):
        self.dataset = eval_dataset
        self.device = device

    @torch.no_grad()
    def evaluate(self, embedder, compressor) -> Dict[str, float]:
        compressor.eval()
        compressor.to(self.device)

        query_ids = list(self.dataset.queries.keys())
        corpus_ids = list(self.dataset.corpus.keys())

        if not query_ids or not corpus_ids:
            print("Warning: Evaluation dataset is empty. Returning 0 metrics.")
            return {"Recall@1": 0.0, "Recall@5": 0.0, "Recall@10": 0.0, "MRR@10": 0.0, "NDCG@10": 0.0}

        print(f"Evaluating dense retrieval on {len(query_ids)} queries and {len(corpus_ids)} corpus passages...")
        query_texts = [self.dataset.queries[qid] for qid in query_ids]
        corpus_texts = [self.dataset.corpus[cid] for cid in corpus_ids]

        # Encode and compress corpus
        raw_corpus_embs = embedder.encode(corpus_texts, batch_size=32).to(self.device)
        comp_corpus_embs = compressor(raw_corpus_embs)

        # Encode and compress queries
        raw_query_embs = embedder.encode(query_texts, batch_size=32).to(self.device)
        comp_query_embs = compressor(raw_query_embs)

        # Compute similarity matrix (Q x C)
        sim_matrix = comp_query_embs @ comp_corpus_embs.T

        recalls_1 = []
        recalls_5 = []
        recalls_10 = []
        mrrs_10 = []
        ndcgs_10 = []

        for idx, qid in enumerate(query_ids):
            qrel = self.dataset.qrels.get(qid, {})
            if not qrel:
                continue

            scores = sim_matrix[idx]
            # Get top 10 indices
            topk_indices = torch.topk(scores, k=min(10, len(corpus_ids))).indices.tolist()
            retrieved_cids = [corpus_ids[i] for i in topk_indices]

            # True relevant set
            rel_cids = {cid for cid, rel in qrel.items() if rel > 0}
            if not rel_cids:
                continue

            # Recall@K
            hits_1 = len(rel_cids.intersection(retrieved_cids[:1]))
            hits_5 = len(rel_cids.intersection(retrieved_cids[:5]))
            hits_10 = len(rel_cids.intersection(retrieved_cids[:10]))

            recalls_1.append(hits_1 / len(rel_cids))
            recalls_5.append(hits_5 / len(rel_cids))
            recalls_10.append(hits_10 / len(rel_cids))

            # MRR@10
            mrr = 0.0
            for rank, cid in enumerate(retrieved_cids[:10], start=1):
                if cid in rel_cids:
                    mrr = 1.0 / rank
                    break
            mrrs_10.append(mrr)

            # NDCG@10
            dcg = 0.0
            for rank, cid in enumerate(retrieved_cids[:10], start=1):
                rel = qrel.get(cid, 0)
                if rel > 0:
                    dcg += (2**rel - 1) / math.log2(rank + 1)

            # Ideal DCG
            ideal_rels = sorted([qrel[cid] for cid in rel_cids if qrel[cid] > 0], reverse=True)[:10]
            idcg = sum((2**r - 1) / math.log2(rank + 1) for rank, r in enumerate(ideal_rels, start=1))
            ndcg = dcg / idcg if idcg > 0 else 0.0
            ndcgs_10.append(ndcg)

        metrics = {
            "Recall@1": float(np.mean(recalls_1)) if recalls_1 else 0.0,
            "Recall@5": float(np.mean(recalls_5)) if recalls_5 else 0.0,
            "Recall@10": float(np.mean(recalls_10)) if recalls_10 else 0.0,
            "MRR@10": float(np.mean(mrrs_10)) if mrrs_10 else 0.0,
            "NDCG@10": float(np.mean(ndcgs_10)) if ndcgs_10 else 0.0,
        }
        return metrics
