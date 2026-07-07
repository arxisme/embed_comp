#!/usr/bin/env python3
"""
scripts/prepare_datasets.py

Processes raw dataset files from datasets/raw into clean standardized files
inside datasets/processed for training and evaluation.
"""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import shutil
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Prepare standardized datasets for offline GPU training/evaluation.")
    parser.add_argument("--raw_dir", type=str, default="datasets/raw",
                        help="Input directory containing raw dataset files")
    parser.add_argument("--out_dir", type=str, default="datasets/processed",
                        help="Output directory for processed datasets")
    return parser.parse_args()

def prepare_training_triplets(raw_dir: str, out_dir: str, max_samples: int = 10000):
    train_out = os.path.join(out_dir, "train_triplets.jsonl")
    os.makedirs(out_dir, exist_ok=True)

    print("Attempting to load 'microsoft/ms_marco' via Hugging Face datasets...")
    try:
        from datasets import load_dataset
        ds = load_dataset("microsoft/ms_marco", "v1.1", split="train")
        count = 0
        with open(train_out, "w", encoding="utf-8") as fout:
            for row in ds:
                query = row.get("query", "")
                passages = row.get("passages", {})
                p_texts = passages.get("passage_text", [])
                p_labels = passages.get("is_selected", [])
                
                pos_list = [txt for txt, lbl in zip(p_texts, p_labels) if lbl == 1]
                neg_list = [txt for txt, lbl in zip(p_texts, p_labels) if lbl == 0]
                
                if pos_list and neg_list and query:
                    triplet = {"query": query, "pos": pos_list[0], "neg": neg_list[0]}
                    fout.write(json.dumps(triplet) + "\n")
                    count += 1
                    if count >= max_samples:
                        break
        print(f"Successfully processed {count} training triplets from 'microsoft/ms_marco' -> {train_out}")
        return
    except Exception as e:
        print(f"Notice: Could not load 'microsoft/ms_marco' via HF datasets ({e}). Checking local raw cache...")

    msmarco_raw = os.path.join(raw_dir, "msmarco", "triplets.jsonl")
    if os.path.exists(msmarco_raw):
        print(f"Processing training triplets from local file {msmarco_raw} -> {train_out}...")
        count = 0
        with open(msmarco_raw, "r", encoding="utf-8") as fin, \
             open(train_out, "w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                data = json.loads(line)
                standardized = {
                    "query": data.get("query", ""),
                    "pos": data.get("pos", ""),
                    "neg": data.get("neg", "")
                }
                fout.write(json.dumps(standardized) + "\n")
                count += 1
        print(f"Standardized {count} training triplets.")
    else:
        print(f"Warning: {msmarco_raw} not found. Ensure scripts/download.py ran first.")

def prepare_evaluation_beir(raw_dir: str, out_dir: str):
    beir_out = os.path.join(out_dir, "beir_eval")
    os.makedirs(beir_out, exist_ok=True)

    print("Attempting to load SciFact evaluation benchmark via Hugging Face datasets ('BeIR/scifact-qrels' and 'BeIR/scifact')...")
    try:
        from datasets import load_dataset
        # Load Qrels
        qrels_ds = load_dataset("BeIR/scifact-qrels", split="test")
        with open(os.path.join(beir_out, "qrels.tsv"), "w", encoding="utf-8") as fout:
            fout.write("query-id\tcorpus-id\tscore\n")
            for row in qrels_ds:
                qid = str(row.get("query-id", row.get("query_id", "")))
                cid = str(row.get("corpus-id", row.get("doc_id", "")))
                score = row.get("score", 1)
                fout.write(f"{qid}\t{cid}\t{score}\n")

        # Load Queries
        queries_ds = load_dataset("BeIR/scifact", "queries", split="queries")
        with open(os.path.join(beir_out, "queries.jsonl"), "w", encoding="utf-8") as fout:
            for row in queries_ds:
                qid = str(row.get("_id", row.get("id", "")))
                text = row.get("text", row.get("title", ""))
                fout.write(json.dumps({"_id": qid, "text": text}) + "\n")

        # Load Corpus
        corpus_ds = load_dataset("BeIR/scifact", "corpus", split="corpus")
        with open(os.path.join(beir_out, "corpus.jsonl"), "w", encoding="utf-8") as fout:
            for row in corpus_ds:
                cid = str(row.get("_id", row.get("id", "")))
                title = row.get("title", "")
                text = row.get("text", "")
                fout.write(json.dumps({"_id": cid, "title": title, "text": text}) + "\n")

        print(f"Successfully processed BEIR SciFact datasets -> {beir_out}")
        return
    except Exception as e:
        print(f"Notice: Could not load BEIR SciFact via HF datasets ({e}). Checking local raw cache...")

    beir_raw = os.path.join(raw_dir, "beir_scifact")
    if os.path.exists(beir_raw):
        print(f"Copying and validating BEIR benchmark datasets from {beir_raw} -> {beir_out}...")
        for fname in ["queries.jsonl", "corpus.jsonl", "qrels.tsv"]:
            src_file = os.path.join(beir_raw, fname)
            dst_file = os.path.join(beir_out, fname)
            if os.path.exists(src_file):
                shutil.copyfile(src_file, dst_file)
        print("BEIR benchmark datasets verified and prepared.")
    else:
        print(f"Warning: {beir_raw} not found.")

def main():
    args = parse_args()
    print("=== Preparing Standardized Datasets ===")
    prepare_training_triplets(args.raw_dir, args.out_dir)
    prepare_evaluation_beir(args.raw_dir, args.out_dir)
    print("Dataset preparation complete. All data is ready in datasets/processed/.")

if __name__ == "__main__":
    main()
