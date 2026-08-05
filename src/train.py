#!/usr/bin/env python3
"""
src/train.py

Entry point orchestrator for the embed_comp embedding compression framework.
Contains zero direct training, evaluation, or benchmarking logic, delegating strictly
to modular controllers. Iterates over target dimensions to train and evaluate
independent compressor models per dimension.
"""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.config import load_config
from src.embedder import EmbeddingGemmaLoader
from src.data import get_triplet_dataloader, BEIREvaluationDataset
from src.compressors import get_compressor
from src.trainer import CompressorTrainer
from src.evaluator import RetrievalEvaluator
from src.benchmark import EfficiencyBenchmarker
from src.summary import ExperimentReporter

def main():
    # 1. Read experiment configuration
    config = load_config()
    if config.seed:
        torch.manual_seed(config.seed)

    methods_to_run = ["identity", "truncation", "pca", "random_proj", "learned_v2", "mrl"] if config.method.lower() == "all" else [config.method]
    print(f"=== Initializing Framework across methods: {methods_to_run} and target dimensions {config.target_dims} ===")

    # 2. Load Embedding Model (offline)
    embedder = EmbeddingGemmaLoader(config.model_path, device=config.device)
    if embedder.dim != config.input_dim:
        print(f"Updating config.input_dim from {config.input_dim} to {embedder.dim} based on loaded model '{config.model_name}'")
        config.input_dim = embedder.dim

    # 3. Load Datasets
    train_loader = get_triplet_dataloader(
        config.train_dataset_path,
        embedder=embedder,
        batch_size=config.batch_size
    )
    eval_dataset = BEIREvaluationDataset(config.eval_dataset_dir)

    reporter = ExperimentReporter(config.output_dir)

    # Loop over each method and target dimension independently
    for method in methods_to_run:
        config.method = method
        dims_to_run = [config.input_dim] if method == "identity" else config.target_dims

        for dim in dims_to_run:
            if dim > config.input_dim and method != "identity":
                print(f"\nSkipping {method.upper()} -> {dim}D: Target dimension ({dim}) is greater than model input dimension ({config.input_dim}).")
                continue

            results_file = os.path.join(config.output_dir, method, f"metrics_{dim}.json")
            if os.path.exists(results_file) and not getattr(config, "overwrite", False):
                print(f"\nSkipping {method.upper()} -> {dim}D: results already exist at '{results_file}'.")
                continue

            print(f"\n=======================================================================")
            print(f"=== Target Dimension: {dim}D ({config.input_dim} -> {dim}) | Method: {method.upper()} ===")
            print(f"=======================================================================")

            # 4. Instantiate independent compressor for this target dimension
            compressor = get_compressor(
                method,
                input_dim=config.input_dim,
                target_dim=dim
            )

            # 5. Train or fit compressor from scratch if required
            if compressor.is_trainable or compressor.requires_fit:
                trainer = CompressorTrainer(config, embedder, train_loader)
                trainer.fit_or_train(compressor)

            # 6. Evaluate retrieval performance
            evaluator = RetrievalEvaluator(eval_dataset, device=config.device)
            retrieval_metrics = evaluator.evaluate(embedder, compressor)

            # 7. Measure efficiency metrics
            benchmarker = EfficiencyBenchmarker(device=config.device)
            efficiency_metrics = benchmarker.measure(embedder, compressor, eval_dataset)

            # 8. Save independent results & generate summary for this dimension
            reporter.save_and_report(config, dim, retrieval_metrics, efficiency_metrics)

    print(f"\nAll experiments across methods {methods_to_run} completed successfully.")

    # Automatically generate consolidated comparison report across all techniques
    print("\n=======================================================================")
    print("=== Generating Consolidated Comparison Report ===")
    print("=======================================================================")
    try:
        from scripts.compare_results import compare_results
        compare_results(config.output_dir)
    except Exception as e:
        print(f"Notice: Could not automatically generate comparison report: {e}")

if __name__ == "__main__":
    main()
