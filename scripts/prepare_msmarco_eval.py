#!/usr/bin/env python3
"""
scripts/prepare_msmarco_eval.py

Creates an MS MARCO evaluation dataset in BEIR format (queries.jsonl, corpus.jsonl, qrels.tsv)
so that retrieval evaluation can be run directly on MS MARCO passages.
"""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Prepare MS MARCO evaluation dataset in BEIR format.")
    parser.add_argument("--triplets_file", type=str, default="datasets/processed/train_triplets.jsonl",
                        help="Path to MS MARCO triplets file to hold out an evaluation subset from")
    parser.add_argument("--out_dir", type=str, default="datasets/processed/msmarco_eval",
                        help="Output directory for MS MARCO evaluation benchmark")
    parser.add_argument("--train_split_out", type=str, default="datasets/processed/msmarco_train_split.jsonl",
                        help="Output file for disjoint MS MARCO training split")
    parser.add_argument("--eval_queries", type=int, default=10000,
                        help="Number of evaluation queries to extract into holdout set (default: 10000 for a 40k train / 10k test split)")
    return parser.parse_args()

def prepare_msmarco_eval(triplets_file: str, out_dir: str, train_split_out: str, eval_queries: int = 10000):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(train_split_out), exist_ok=True)
    queries_out = os.path.join(out_dir, "queries.jsonl")
    corpus_out = os.path.join(out_dir, "corpus.jsonl")
    qrels_out = os.path.join(out_dir, "qrels.tsv")

    if not os.path.exists(triplets_file):
        print(f"Error: {triplets_file} not found.")
        return

    print(f"Reading all triplets from {triplets_file}...")
    all_lines = []
    with open(triplets_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                all_lines.append(line.strip())

    if len(all_lines) <= eval_queries:
        print(f"Warning: Dataset has only {len(all_lines)} items. Using 80% for train and 20% for eval.")
        split_idx = int(len(all_lines) * 0.8)
    else:
        split_idx = len(all_lines) - eval_queries

    train_lines = all_lines[:split_idx]
    eval_lines = all_lines[split_idx:]

    print(f"Splitting dataset: {len(train_lines)} for training -> '{train_split_out}' | {len(eval_lines)} for evaluation -> '{out_dir}'")

    # Write disjoint training split
    with open(train_split_out, "w", encoding="utf-8") as f:
        for line in train_lines:
            f.write(line + "\n")

    queries = {}
    corpus = {}
    qrels = []

    for idx, line in enumerate(eval_lines):
        data = json.loads(line)
        qid = f"msm_q_{idx}"
        query_text = data.get("query", "")
        if not query_text:
            continue

        queries[qid] = query_text

        # Extract positives (support both legacy string 'pos' and advanced list 'pos_list')
        if "pos_list" in data:
            pos_items = data["pos_list"]
        elif "pos" in data:
            pos_items = [data["pos"]]
        else:
            pos_items = []

        for p_idx, p_text in enumerate(pos_items):
            if isinstance(p_text, dict):
                p_text = p_text.get("text", "")
            if p_text:
                pos_id = f"msm_pos_{idx}_{p_idx}"
                corpus[pos_id] = p_text
                qrels.append((qid, pos_id, 1))

        # Extract negatives (support both legacy string 'neg' and advanced list 'neg_list')
        if "neg_list" in data:
            neg_items = data["neg_list"]
        elif "neg" in data:
            neg_items = [data["neg"]]
        else:
            neg_items = []

        for n_idx, n_item in enumerate(neg_items):
            n_text = n_item.get("text", "") if isinstance(n_item, dict) else str(n_item)
            if n_text:
                neg_id = f"msm_neg_{idx}_{n_idx}"
                corpus[neg_id] = n_text

    # Write queries.jsonl
    with open(queries_out, "w", encoding="utf-8") as f:
        for qid, text in queries.items():
            f.write(json.dumps({"_id": qid, "text": text}) + "\n")

    # Write corpus.jsonl
    with open(corpus_out, "w", encoding="utf-8") as f:
        for cid, text in corpus.items():
            f.write(json.dumps({"_id": cid, "title": "", "text": text}) + "\n")

    # Write qrels.tsv
    with open(qrels_out, "w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for qid, cid, score in qrels:
            f.write(f"{qid}\t{cid}\t{score}\n")

    print(f"\nSuccessfully generated strict Train/Test split with 0 overlap:")
    print(f"  - Training dataset: '{train_split_out}' ({len(train_lines)} triplets)")
    print(f"  - Evaluation dataset: '{out_dir}' ({len(queries)} holdout queries, {len(corpus)} passages)")

def main():
    args = parse_args()
    prepare_msmarco_eval(args.triplets_file, args.out_dir, args.train_split_out, args.eval_queries)

if __name__ == "__main__":
    main()
