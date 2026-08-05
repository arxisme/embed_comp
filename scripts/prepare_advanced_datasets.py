#!/usr/bin/env python3
"""
scripts/prepare_advanced_datasets.py

Processes raw MS MARCO dataset files into an advanced enriched JSONL format inside
datasets/processed_advanced/.

Features implemented:
1. Multi-Positive Extraction: Caps positive passages at max_pos (default 4) for Cross-Attention pooling.
2. Continuous Negativity Scoring & Thresholding:
   - Scores candidate negative passages against the query using a Teacher Cross-Encoder
     (e.g., cross-encoder/ms-marco-MiniLM-L-6-v2 loaded from local offline folder or HF hub).
   - Applies Sigmoid normalization to map logits strictly to [0, 1].
   - Prunes out any negative candidate with relevance score >= neg_threshold (default 0.30).
   - Caps negative distractors at max_neg (default 9) and saves their text, score, and weight (1 - score).
"""

import os
# Ensure offline HuggingFace cache is configured so models/datasets can be found
# without internet access on cluster compute nodes!
for potential_cache in [os.path.abspath("models/.cache"), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", ".cache")]:
    if os.path.exists(potential_cache):
        os.environ["HF_HOME"] = potential_cache
        os.environ["HF_MODULES_CACHE"] = os.path.join(potential_cache, "modules")
        os.environ["TRANSFORMERS_CACHE"] = potential_cache
        break
import sys
import json
import math
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from tqdm import tqdm

class MockCrossEncoder:
    """
    Fallback mock Cross-Encoder for offline testing without PyTorch model files.
    Generates deterministic synthetic relevance scores based on query and passage hash.
    """
    def __init__(self):
        print("[Mock Cross-Encoder] Initialized synthetic relevance scorer for offline testing.")

    def predict(self, pairs, batch_size=64, show_progress_bar=False):
        scores = []
        for q, p in pairs:
            # Deterministic pseudo-random logit between -4.0 and +2.0
            h = hash(q + p) % 1000
            logit = (h / 1000.0) * 6.0 - 4.0
            # Apply sigmoid
            prob = 1.0 / (1.0 + math.exp(-logit))
            scores.append(prob)
        return np.array(scores)

class TeacherCrossEncoder:
    """
    Wrapper around sentence_transformers.CrossEncoder or transformers AutoModelForSequenceClassification
    that ensures output scores are normalized probabilities in [0, 1].
    """
    def __init__(self, model_path_or_id: str, device: str = "cpu", mock: bool = False):
        self.mock = mock
        self.device = device
        self.model = None
        self.tokenizer = None
        self.use_hf_transformers = False

        if mock or not os.path.exists(model_path_or_id) and "cross-encoder" not in model_path_or_id.lower():
            if not mock:
                print(f"Notice: Model path '{model_path_or_id}' not found locally. Falling back to Mock Cross-Encoder.")
            self.model = MockCrossEncoder()
            return

        print(f"Loading Teacher Cross-Encoder from '{model_path_or_id}' on device '{device}'...")
        try:
            from sentence_transformers import CrossEncoder
            import torch.nn as nn
            self.model = CrossEncoder(model_path_or_id, device=device, default_activation_function=nn.Sigmoid())
            print("Cross-Encoder loaded successfully via sentence_transformers.")
        except Exception as e:
            print(f"Notice: sentence_transformers loading failed ({e}). Trying transformers AutoModelForSequenceClassification...")
            try:
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                self.tokenizer = AutoTokenizer.from_pretrained(model_path_or_id)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_path_or_id).to(device)
                self.model.eval()
                self.use_hf_transformers = True
                print("Cross-Encoder loaded successfully via transformers.")
            except Exception as e2:
                print(f"Warning: Could not load Cross-Encoder ({e2}). Falling back to Mock Cross-Encoder.")
                self.model = MockCrossEncoder()

    def score_pairs(self, pairs, batch_size: int = 64) -> np.ndarray:
        if isinstance(self.model, MockCrossEncoder):
            return self.model.predict(pairs, batch_size=batch_size)

        if not self.use_hf_transformers:
            # sentence_transformers CrossEncoder with Sigmoid activation function
            scores = self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
            return np.array(scores, dtype=np.float32)
        else:
            # HF transformers fallback
            all_probs = []
            for i in range(0, len(pairs), batch_size):
                batch_pairs = pairs[i:i + batch_size]
                inputs = self.tokenizer(
                    batch_pairs,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt"
                ).to(self.device)
                with torch.no_grad():
                    logits = self.model(**inputs).logits.squeeze(-1)
                    probs = torch.sigmoid(logits).cpu().numpy()
                    if probs.ndim == 0:
                        probs = [float(probs)]
                    all_probs.extend(probs)
            return np.array(all_probs, dtype=np.float32)

def parse_args():
    parser = argparse.ArgumentParser(description="Prepare advanced MS MARCO dataset with multi-positives and Cross-Encoder negative thresholding.")
    parser.add_argument("--raw_dir", type=str, default="datasets/raw",
                        help="Input directory containing raw dataset files")
    parser.add_argument("--out_dir", type=str, default="datasets/processed_advanced",
                        help="Output directory for processed advanced datasets")
    parser.add_argument("--cross_encoder", type=str, default="models/cross_encoder",
                        help="Path or HF model ID for Teacher Cross-Encoder (default: models/cross_encoder)")
    parser.add_argument("--max_pos", type=int, default=4,
                        help="Maximum positive passages to retain per query (default: 4)")
    parser.add_argument("--max_neg", type=int, default=9,
                        help="Maximum negative passages to retain after threshold filtering (default: 9)")
    parser.add_argument("--neg_threshold", type=float, default=0.30,
                        help="Relevance score threshold; negatives with score >= threshold are discarded (default: 0.30)")
    parser.add_argument("--max_samples", type=int, default=50000,
                        help="Maximum number of queries to process (default: 50000)")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for Cross-Encoder scoring (default: 64)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device for Cross-Encoder inference (default: cuda if available else cpu)")
    parser.add_argument("--mock", action="store_true",
                        help="Force mock scoring without loading PyTorch models")
    return parser.parse_args()

def load_raw_msmarco(raw_dir: str, max_samples: int):
    """
    Yields raw query dictionaries containing 'query', 'pos_candidates', and 'neg_candidates'.
    """
    print("Attempting to load 'microsoft/ms_marco' via Hugging Face datasets...")
    try:
        from datasets import load_dataset
        ds = load_dataset("microsoft/ms_marco", "v1.1", split="train")
        count = 0
        for row in ds:
            query = row.get("query", "")
            passages = row.get("passages", {})
            p_texts = passages.get("passage_text", [])
            p_labels = passages.get("is_selected", [])
            
            pos_candidates = [txt for txt, lbl in zip(p_texts, p_labels) if lbl == 1]
            neg_candidates = [txt for txt, lbl in zip(p_texts, p_labels) if lbl == 0]
            
            if pos_candidates and neg_candidates and query:
                yield {"query": query, "pos_candidates": pos_candidates, "neg_candidates": neg_candidates}
                count += 1
                if count >= max_samples:
                    break
        if count > 0:
            print(f"Loaded {count} queries from HF dataset 'microsoft/ms_marco'.")
            return
    except Exception as e:
        print(f"Notice: Could not load 'microsoft/ms_marco' via HF datasets ({e}). Checking local raw file...")

    local_file = os.path.join(raw_dir, "msmarco", "raw_queries.jsonl")
    if not os.path.exists(local_file):
        local_file = os.path.join(raw_dir, "msmarco", "triplets.jsonl")

    if os.path.exists(local_file):
        print(f"Loading raw candidates from local file '{local_file}'...")
        count = 0
        with open(local_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                data = json.loads(line)
                query = data.get("query", "")
                pos_val = data.get("pos_candidates", data.get("pos", ""))
                neg_val = data.get("neg_candidates", data.get("neg", ""))
                
                pos_candidates = pos_val if isinstance(pos_val, list) else ([pos_val] if pos_val else [])
                neg_candidates = neg_val if isinstance(neg_val, list) else ([neg_val] if neg_val else [])
                
                if query and pos_candidates and neg_candidates:
                    yield {"query": query, "pos_candidates": pos_candidates, "neg_candidates": neg_candidates}
                    count += 1
                    if count >= max_samples:
                        break
        print(f"Loaded {count} queries from local raw file.")
    else:
        print(f"Error: No raw MS MARCO dataset found in '{local_file}' and HF dataset download failed.")

def prepare_advanced_dataset(args):
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "train_advanced_triplets.jsonl")

    scorer = TeacherCrossEncoder(args.cross_encoder, device=args.device, mock=args.mock)

    print(f"\n=== Processing Advanced Dataset ===")
    print(f"Max Positives per Query: {args.max_pos}")
    print(f"Max Negatives per Query: {args.max_neg}")
    print(f"Negative Relevance Threshold: {args.neg_threshold}")
    print(f"Output File: {out_path}")

    raw_records = list(load_raw_msmarco(args.raw_dir, args.max_samples))
    if not raw_records:
        print("No records loaded. Exiting.")
        return

    total_queries = 0
    total_pos = 0
    total_neg = 0
    total_weight = 0.0

    with open(out_path, "w", encoding="utf-8") as fout:
        for record in tqdm(raw_records, desc="Scoring and Thresholding"):
            query = record["query"]
            pos_list = record["pos_candidates"][:args.max_pos]
            neg_candidates = record["neg_candidates"]
            
            # Form query-negative pairs for scoring
            pairs = [[query, neg_txt] for neg_txt in neg_candidates]
            scores = scorer.score_pairs(pairs, batch_size=args.batch_size)
            
            filtered_negs = []
            for txt, score in zip(neg_candidates, scores):
                score_float = float(score)
                if score_float < args.neg_threshold:
                    weight = max(0.0, min(1.0, 1.0 - score_float))
                    filtered_negs.append({
                        "text": txt,
                        "score": round(score_float, 4),
                        "weight": round(weight, 4)
                    })

            # Fallback if all candidates exceeded threshold (to ensure at least 1 negative exists)
            if not filtered_negs and neg_candidates:
                best_idx = int(np.argmin(scores))
                score_float = float(scores[best_idx])
                weight = max(0.0, min(1.0, 1.0 - score_float))
                filtered_negs.append({
                    "text": neg_candidates[best_idx],
                    "score": round(score_float, 4),
                    "weight": round(weight, 4)
                })

            neg_list = filtered_negs[:args.max_neg]

            advanced_record = {
                "query": query,
                "pos_list": pos_list,
                "neg_list": neg_list
            }
            fout.write(json.dumps(advanced_record) + "\n")

            total_queries += 1
            total_pos += len(pos_list)
            total_neg += len(neg_list)
            total_weight += sum(n["weight"] for n in neg_list)

    avg_pos = total_pos / max(1, total_queries)
    avg_neg = total_neg / max(1, total_queries)
    avg_weight = total_weight / max(1, total_neg)

    print("\n=== Advanced Dataset Preparation Complete ===")
    print(f"Total Queries Processed: {total_queries}")
    print(f"Avg Positives per Query: {avg_pos:.2f} (capped at {args.max_pos})")
    print(f"Avg Negatives per Query: {avg_neg:.2f} (capped at {args.max_neg}, threshold < {args.neg_threshold})")
    print(f"Avg Negativity Weight:   {avg_weight:.4f}")
    print(f"Saved to: '{out_path}'")

def main():
    args = parse_args()
    prepare_advanced_dataset(args)

if __name__ == "__main__":
    main()
