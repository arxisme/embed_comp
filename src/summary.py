"""
src/summary.py

Experiment summary reporter generating independent JSON results and text summaries
per target dimension.
"""

import os
import json
from typing import Dict
from .config import ExperimentConfig

class ExperimentReporter:
    def __init__(self, output_dir: str = "results"):
        self.output_dir = output_dir

    def save_and_report(self, config: ExperimentConfig, target_dim: int, retrieval_metrics: Dict[str, float], efficiency_metrics: Dict[str, float]):
        method_dir = os.path.join(self.output_dir, config.method)
        os.makedirs(method_dir, exist_ok=True)

        results = {
            "experiment": {
                "model_name": getattr(config, "model_name", "google/embeddinggemma-300m"),
                "method": config.method,
                "input_dim": config.input_dim,
                "target_dim": target_dim,
                "epochs": config.epochs,
                "batch_size": config.batch_size,
                "lr": config.lr,
                "recon_weight": config.recon_weight
            },
            "retrieval_metrics": retrieval_metrics,
            "efficiency_metrics": efficiency_metrics
        }

        # Save independent metrics JSON per dimension
        json_path = os.path.join(method_dir, f"metrics_{target_dim}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        # Generate summary text
        summary_lines = [
            "=" * 60,
            f"EXPERIMENT SUMMARY: {config.method.upper()} -> {target_dim}D",
            "=" * 60,
            f"Model Name:               {getattr(config, 'model_name', 'google/embeddinggemma-300m')}",
            f"Compression Method:       {config.method}",
            f"Original Dimensions:      {config.input_dim}",
            f"Target Dimensions:        {target_dim}",
            f"Storage Reduction Factor: {efficiency_metrics.get('Storage Reduction Factor', 'N/A')}x",
            "-" * 60,
            "RETRIEVAL PERFORMANCE (BEIR Benchmark):",
            f"  Recall@1:  {retrieval_metrics.get('Recall@1', 0.0):.4f}",
            f"  Recall@5:  {retrieval_metrics.get('Recall@5', 0.0):.4f}",
            f"  Recall@10: {retrieval_metrics.get('Recall@10', 0.0):.4f}",
            f"  MRR@10:    {retrieval_metrics.get('MRR@10', 0.0):.4f}",
            f"  NDCG@10:   {retrieval_metrics.get('NDCG@10', 0.0):.4f}",
            "-" * 60,
            "EFFICIENCY BENCHMARKS:",
            f"  Compression Latency:   {efficiency_metrics.get('Compression Latency (ms/query)', 'N/A')} ms/query",
            f"  Peak VRAM Consumption: {efficiency_metrics.get('Peak VRAM (MB)', 'N/A')} MB",
            "=" * 60,
            f"Results saved to '{json_path}'",
            "=" * 60
        ]

        summary_text = "\n".join(summary_lines)
        summary_path = os.path.join(method_dir, f"summary_{target_dim}.txt")
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(summary_text + "\n")

        print("\n" + summary_text)
