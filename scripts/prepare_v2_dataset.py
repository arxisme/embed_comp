#!/usr/bin/env python3
"""
scripts/prepare_v2_dataset.py

Prepares the training dataset for LearnedCompressorV2.

Downloads the 'triplet-hard' split of the
    sentence-transformers/msmarco-msmarco-MiniLM-L6-v3
dataset from Hugging Face and saves the first --max_samples rows to a
standardized JSONL file compatible with the existing MSMarcoTripletDataset
loader:

    { "query": "...", "pos": "...", "neg": "..." }

The 'neg' column from the triplet-hard split is saved verbatim so the file
remains loader-compatible, but LearnedCompressorV2 training ignores it and
mines top-K hard negatives in-batch from other queries' positives instead.

Run this script ONCE on a machine with internet access before transferring
datasets/ to the offline GPU node:

    python scripts/prepare_v2_dataset.py \\
        --out_file datasets/processed/train_triplets_v2.jsonl \\
        --max_samples 50000
"""

import os
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ---------------------------------------------------------------------------
# Honour the project's offline HF cache convention (mirrors prepare_advanced_datasets.py)
# ---------------------------------------------------------------------------
for _potential_cache in [
    os.path.abspath("models/.cache"),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", ".cache"),
]:
    if os.path.exists(_potential_cache):
        os.environ.setdefault("HF_HOME", _potential_cache)
        os.environ.setdefault("HF_MODULES_CACHE", os.path.join(_potential_cache, "modules"))
        os.environ.setdefault("TRANSFORMERS_CACHE", _potential_cache)
        break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download and prepare the sentence-transformers/msmarco-msmarco-MiniLM-L6-v3 "
            "'triplet-hard' dataset for LearnedCompressorV2 training."
        )
    )
    parser.add_argument(
        "--out_file",
        type=str,
        default="datasets/processed/train_triplets_v2.jsonl",
        help="Output JSONL path (default: datasets/processed/train_triplets_v2.jsonl)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=50_000,
        help="Maximum number of triplets to save (default: 50000)",
    )
    parser.add_argument(
        "--hf_dataset",
        type=str,
        default="sentence-transformers/msmarco-msmarco-MiniLM-L6-v3",
        help="HuggingFace dataset identifier (default: sentence-transformers/msmarco-msmarco-MiniLM-L6-v3)",
    )
    parser.add_argument(
        "--hf_config",
        type=str,
        default="triplet-hard",
        help="HuggingFace dataset config / split name (default: triplet-hard)",
    )
    parser.add_argument(
        "--hf_split",
        type=str,
        default="train",
        help="HuggingFace dataset split (default: train)",
    )
    parser.add_argument(
        "--max_negs_per_query",
        type=int,
        default=8,
        help="Maximum number of negatives to keep per (query, pos) group (default: 8)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("=== Preparing LearnedCompressorV2 Training Dataset ===")
    print("=" * 70)
    print(f"  HF dataset : {args.hf_dataset}")
    print(f"  Config     : {args.hf_config}")
    print(f"  Split      : {args.hf_split}")
    print(f"  Max samples: {args.max_samples:,}")
    print(f"  Output     : {out_path}")
    print()

    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        print(
            "Error: 'datasets' package not found.\n"
            "Install it with:  pip install datasets"
        )
        sys.exit(1)

    print(f"Loading dataset '{args.hf_dataset}' (config='{args.hf_config}', split='{args.hf_split}')...")
    try:
        ds = load_dataset(args.hf_dataset, args.hf_config, split=args.hf_split)
    except Exception as exc:
        print(f"Error loading dataset: {exc}")
        sys.exit(1)

    print(f"Dataset loaded. Total rows available: {len(ds):,}")

    # Detect column names — the triplet-hard config uses 'query', 'positive', 'negative'
    columns = ds.column_names
    print(f"Columns: {columns}")

    # Map flexible column names to our canonical keys
    def _find_col(candidates):
        for c in candidates:
            if c in columns:
                return c
        return None

    query_col   = _find_col(["query", "anchor"])
    pos_col     = _find_col(["positive", "pos"])
    neg_col     = _find_col(["negative", "neg"])

    if query_col is None or pos_col is None or neg_col is None:
        print(
            f"Error: Could not find expected columns.\n"
            f"  query_col={query_col!r}, pos_col={pos_col!r}, neg_col={neg_col!r}\n"
            f"  Available: {columns}"
        )
        sys.exit(1)

    print(f"Column mapping → query='{query_col}', pos='{pos_col}', neg='{neg_col}'")
    print()

    max_negs = args.max_negs_per_query

    # -----------------------------------------------------------------------
    # Group rows by (query, pos) and collect up to max_negs negatives each.
    # Preserves insertion order; stops after max_samples unique groups.
    # -----------------------------------------------------------------------
    from collections import OrderedDict
    groups: OrderedDict = OrderedDict()   # key: (query, pos) → list of neg strings
    skipped = 0
    raw_rows = 0

    print(f"Grouping rows by (query, pos), collecting up to {max_negs} negatives each...")
    for row in ds:
        query = (row.get(query_col) or "").strip()
        pos   = (row.get(pos_col)   or "").strip()
        neg   = (row.get(neg_col)   or "").strip()

        if not query or not pos or not neg:
            skipped += 1
            continue

        key = (query, pos)
        if key not in groups:
            if len(groups) >= args.max_samples:
                break          # reached desired number of unique query-pos pairs
            groups[key] = []

        if len(groups[key]) < max_negs:
            groups[key].append(neg)

        raw_rows += 1
        if raw_rows % 10_000 == 0:
            print(f"  Scanned {raw_rows:,} rows | {len(groups):,} unique (query, pos) groups so far...")

    # -----------------------------------------------------------------------
    # Write one record per (query, pos) group in neg_list format.
    # MSMarcoTripletDataset already reads neg_list natively.
    # -----------------------------------------------------------------------
    count = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for (query, pos), neg_list in groups.items():
            if not neg_list:
                continue
            record = {"query": query, "pos": pos, "neg_list": neg_list}
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print()
    print("=" * 70)
    print("=== Dataset Preparation Complete ===")
    print(f"  Unique (query, pos) groups : {count:,}")
    print(f"  Negatives per group        : up to {max_negs}")
    print(f"  Raw rows scanned           : {raw_rows:,}")
    print(f"  Skipped (empty fields)     : {skipped:,}")
    print(f"  Output                     : {out_path.resolve()}")
    print()
    print("Transfer this file to your offline GPU node before running training:")
    print(f"    python src/train.py --method learned_v2 \\")
    print(f"        --train_dataset_path {out_path} \\")
    print(f"        --num_hard_negatives 8 \\")
    print(f"        --epochs 5 --batch_size 64")
    print("=" * 70)


if __name__ == "__main__":
    main()
