"""
src/config.py

Configuration definitions and CLI argument parsing for the embedding compression framework.
Supports independent training and evaluation across multiple target dimensions (e.g., 512, 256, 128).
"""

import os
import argparse
from dataclasses import dataclass, field
from typing import List
import torch

@dataclass
class ExperimentConfig:
    method: str = "all"
    input_dim: int = 768
    target_dims: List[int] = field(default_factory=lambda: [512, 256, 128])
    model_name: str = "google/embeddinggemma-300m"
    model_path: str = "models/embedder"
    train_dataset_path: str = "datasets/processed/train_triplets.jsonl"
    eval_dataset_dir: str = "datasets/processed/beir_eval"
    output_dir: str = "results"
    epochs: int = 15
    batch_size: int = 32
    lr: float = 1e-3
    recon_weight: float = 0.1
    temperature: float = 0.05
    gamma: float = 1.0
    seed: int = 42
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    dry_run: bool = False
    overwrite: bool = False
    num_hard_negatives: int = 8

def load_config() -> ExperimentConfig:
    parser = argparse.ArgumentParser(description="EmbeddingGemma Compression Framework Entry Point")
    parser.add_argument("--method", type=str, default="all",
                        choices=["identity", "truncation", "pca", "random_proj", "learned", "learned_v2", "mrl", "attention", "all"],
                        help="Compression algorithm to investigate (use 'all' to run all methods)")
    parser.add_argument("--target_dims", type=int, nargs="+", default=[512, 256, 128],
                        help="List of target compressed dimensions to run independently (default: 512 256 128)")
    parser.add_argument("--target_dim", type=int, default=None,
                        help="Single target dimension override (if provided, runs only for this dimension)")
    parser.add_argument("--model_name", type=str, default="google/embeddinggemma-300m",
                        help="Model ID or name (e.g. google/embeddinggemma-300m, nomic-ai/nomic-embed-text-v1.5, jinaai/jina-embeddings-v3)")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to local offline model (defaults to models/<model_name> or models/embedder)")
    parser.add_argument("--train_dataset_path", type=str, default="datasets/processed/train_triplets.jsonl",
                        help="Path to MS MARCO triplets JSONL file")
    parser.add_argument("--eval_dataset_dir", type=str, default="datasets/processed/beir_eval",
                        help="Path to BEIR evaluation directory")
    parser.add_argument("--output_dir", "--output", dest="output_dir", type=str, default="results",
                        help="Directory to save evaluation metrics, checkpoints, and logs")
    parser.add_argument("--epochs", type=int, default=5,
                        help="Number of epochs for trainable compressors")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Training/Evaluation batch size")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate for trainable compressors")
    parser.add_argument("--recon_weight", type=float, default=0.1,
                        help="MSE Reconstruction loss weight lambda for Learned Compressor")
    parser.add_argument("--temperature", type=float, default=0.05,
                        help="InfoNCE contrastive temperature parameter")
    parser.add_argument("--gamma", type=float, default=1.0,
                        help="Power-law exponent for Teacher negative weighting w_j = (1 - s_j)^gamma")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--dry_run", action="store_true",
                        help="Run a fast iteration over a small subset for testing/verification")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing experiment results")
    parser.add_argument("--num_hard_negatives", type=int, default=8,
                        help="Number of in-batch hard negatives to mine per query for LearnedCompressorV2 (default: 8)")

    args, _ = parser.parse_known_args()

    target_dims = [args.target_dim] if args.target_dim is not None else args.target_dims

    if args.model_path is not None:
        model_path = args.model_path
    elif args.model_name == "google/embeddinggemma-300m" and os.path.exists("models/embedder"):
        model_path = "models/embedder"
    else:
        model_path = os.path.join("models", args.model_name.split("/")[-1])

    output_dir = args.output_dir
    if os.path.normpath(output_dir) == "results" and args.model_name != "google/embeddinggemma-300m":
        output_dir = os.path.join("results", args.model_name.split("/")[-1])

    config = ExperimentConfig(
        method=args.method,
        target_dims=target_dims,
        model_name=args.model_name,
        model_path=model_path,
        train_dataset_path=args.train_dataset_path,
        eval_dataset_dir=args.eval_dataset_dir,
        output_dir=output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        recon_weight=args.recon_weight,
        temperature=args.temperature,
        gamma=args.gamma,
        seed=args.seed,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
        num_hard_negatives=args.num_hard_negatives,
    )
    os.makedirs(config.output_dir, exist_ok=True)
    return config
