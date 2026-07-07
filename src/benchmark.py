"""
src/benchmark.py

Measures efficiency benchmarks: storage reduction, encoding latency, and memory consumption.
"""

import time
from typing import Dict
import torch

class EfficiencyBenchmarker:
    def __init__(self, device: str = "cpu"):
        self.device = device

    @torch.no_grad()
    def measure(self, embedder, compressor, eval_dataset) -> Dict[str, float]:
        compressor.eval()
        compressor.to(self.device)

        input_dim = compressor.input_dim
        target_dim = compressor.target_dim
        storage_reduction = float(input_dim / max(1, target_dim))

        # Sample queries for latency test
        query_texts = list(eval_dataset.queries.values())[:64]
        if not query_texts:
            query_texts = ["benchmark sample query text"] * 10

        raw_embs = embedder.encode(query_texts, batch_size=32).to(self.device)

        # Warmup
        for _ in range(3):
            _ = compressor(raw_embs)

        # Measure compression latency
        if torch.cuda.is_available() and "cuda" in self.device:
            torch.cuda.synchronize()

        start_time = time.perf_counter()
        num_runs = 10
        for _ in range(num_runs):
            _ = compressor(raw_embs)

        if torch.cuda.is_available() and "cuda" in self.device:
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start_time
        total_items = len(query_texts) * num_runs
        latency_ms = (elapsed / total_items) * 1000.0

        # Peak VRAM if cuda
        peak_vram_mb = 0.0
        if torch.cuda.is_available() and "cuda" in self.device:
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        return {
            "Original Dimension": int(input_dim),
            "Compressed Dimension": int(target_dim),
            "Storage Reduction Factor": round(storage_reduction, 2),
            "Compression Latency (ms/query)": round(latency_ms, 4),
            "Peak VRAM (MB)": round(peak_vram_mb, 2)
        }
