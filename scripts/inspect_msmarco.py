#!/usr/bin/env python3
"""
scripts/inspect_msmarco.py

Inspects the MS MARCO dataset (v1.1 via Hugging Face datasets or local raw files)
to analyze the distribution of selected (positive) and unselected (negative) passages per query.

Calculates:
- Maximum, minimum, mean, median, and percentiles (90th, 95th, 99th) of selected/unselected passages.
- Distribution counts to help decide optimal base values for max_pos and max_neg.
"""

import os
import sys
import json
import argparse
import numpy as np
from collections import Counter
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description="Inspect MS MARCO passage counts per query")
    parser.add_argument("--split", type=str, default="train", choices=["train", "validation", "test"],
                        help="Dataset split to inspect (default: train)")
    parser.add_argument("--max_samples", type=int, default=50000,
                        help="Maximum number of queries to inspect (default: 50000)")
    parser.add_argument("--local_file", type=str, default=None,
                        help="Path to local raw JSONL file to inspect instead of HF datasets")
    return parser.parse_args()

def inspect_dataset(split: str, max_samples: int, local_file: str = None):
    pos_counts = []
    neg_counts = []
    total_queries = 0

    if local_file and os.path.exists(local_file):
        print(f"Inspecting local raw JSONL file: '{local_file}'...")
        with open(local_file, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc="Reading local file"):
                if not line.strip():
                    continue
                data = json.loads(line)
                pos_val = data.get("pos", data.get("pos_candidates", []))
                neg_val = data.get("neg", data.get("neg_candidates", []))
                
                pos_list = pos_val if isinstance(pos_val, list) else ([pos_val] if pos_val else [])
                neg_list = neg_val if isinstance(neg_val, list) else ([neg_val] if neg_val else [])
                
                pos_counts.append(len(pos_list))
                neg_counts.append(len(neg_list))
                total_queries += 1
                if total_queries >= max_samples:
                    break
    else:
        print(f"Attempting to load 'microsoft/ms_marco' (v1.1, split={split}) via Hugging Face datasets...")
        try:
            from datasets import load_dataset
            ds = load_dataset("microsoft/ms_marco", "v1.1", split=split)
            print(f"Dataset loaded. Analyzing up to {max_samples} queries...")
            for row in tqdm(ds, desc=f"Inspecting {split} split", total=min(len(ds), max_samples)):
                passages = row.get("passages", {})
                p_labels = passages.get("is_selected", [])
                
                num_pos = sum(1 for lbl in p_labels if lbl == 1)
                num_neg = sum(1 for lbl in p_labels if lbl == 0)
                
                pos_counts.append(num_pos)
                neg_counts.append(num_neg)
                total_queries += 1
                if total_queries >= max_samples:
                    break
        except Exception as e:
            print(f"\n[Error] Failed to load HF dataset 'microsoft/ms_marco': {e}")
            fallback_file = os.path.join("datasets", "raw", "msmarco", "triplets.jsonl")
            if os.path.exists(fallback_file):
                print(f"Falling back to local raw triplets file: '{fallback_file}'\n")
                return inspect_dataset(split, max_samples, local_file=fallback_file)
            else:
                print("No local fallback file found. Exiting.")
                return

    if total_queries == 0:
        print("No queries found or inspected.")
        return

    pos_arr = np.array(pos_counts)
    neg_arr = np.array(neg_counts)

    print("\n" + "="*65)
    print(f"=== MS MARCO PASSAGE INSPECTION RESULTS ({total_queries:,} queries) ===")
    print("="*65)
    print(f"{'Metric':<25} | {'Selected (Positives)':<20} | {'Unselected (Negatives)':<20}")
    print("-" * 65)
    print(f"{'Maximum':<25} | {np.max(pos_arr):<20,d} | {np.max(neg_arr):<20,d}")
    print(f"{'Minimum':<25} | {np.min(pos_arr):<20,d} | {np.min(neg_arr):<20,d}")
    print(f"{'Mean (Average)':<25} | {np.mean(pos_arr):<20.2f} | {np.mean(neg_arr):<20.2f}")
    print(f"{'Median (50th %)':<25} | {np.median(pos_arr):<20.1f} | {np.median(neg_arr):<20.1f}")
    print(f"{'90th Percentile':<25} | {np.percentile(pos_arr, 90):<20.1f} | {np.percentile(neg_arr, 90):<20.1f}")
    print(f"{'95th Percentile':<25} | {np.percentile(pos_arr, 95):<20.1f} | {np.percentile(neg_arr, 95):<20.1f}")
    print(f"{'99th Percentile':<25} | {np.percentile(pos_arr, 99):<20.1f} | {np.percentile(neg_arr, 99):<20.1f}")
    print("="*65)

    # Positive distribution breakdown
    print("\n--- Selected (Positive) Passages Distribution ---")
    pos_counter = Counter(pos_counts)
    for k in sorted(pos_counter.keys()):
        if k <= 5:
            pct = (pos_counter[k] / total_queries) * 100
            print(f"  {k} positive(s): {pos_counter[k]:>8,d} queries ({pct:>5.1f}%)")
    more_than_5 = sum(v for k, v in pos_counter.items() if k > 5)
    if more_than_5 > 0:
        pct = (more_than_5 / total_queries) * 100
        print(f"  >5 positives: {more_than_5:>8,d} queries ({pct:>5.1f}%)")

    # Negative distribution breakdown
    print("\n--- Unselected (Negative) Passages Distribution ---")
    neg_bins = [(0, 4), (5, 8), (9, 10), (11, 20), (21, 50), (51, 1000)]
    for low, high in neg_bins:
        count = sum(v for k, v in Counter(neg_counts).items() if low <= k <= high)
        if count > 0:
            pct = (count / total_queries) * 100
            label = f"{low}-{high} negatives" if high < 1000 else f">{low} negatives"
            print(f"  {label:<15}: {count:>8,d} queries ({pct:>5.1f}%)")

    print("\n" + "="*65)
    print("=== RECOMMENDATION FOR BASE CAP VALUES ===")
    print("="*65)
    rec_pos = int(np.percentile(pos_arr, 99))
    rec_neg = int(np.percentile(neg_arr, 90))
    print(f"1. Positives (max_pos): Based on the 99th percentile, setting max_pos = {max(4, rec_pos)} captures almost all positive evidence without excessive padding.")
    print(f"2. Negatives (max_neg): Based on the average and 90th percentile, setting max_neg = {max(8, rec_neg)} provides a strong, diverse distractor set for RAG contrastive learning.")
    print("="*65 + "\n")

if __name__ == "__main__":
    args = parse_args()
    inspect_dataset(args.split, args.max_samples, args.local_file)
