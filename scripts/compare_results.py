#!/usr/bin/env python3
"""
scripts/compare_results.py

Aggregates independent metrics_<dim>.json files generated across different compressors
and dimensions into unified comparison reports (Markdown table and CSV).
"""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import glob
import json

def compare_results(results_dir: str = "results"):
    pattern1 = os.path.join(results_dir, "*", "metrics_*.json")
    pattern2 = os.path.join(results_dir, "*", "*", "metrics_*.json")
    files = list(set(glob.glob(pattern1) + glob.glob(pattern2)))

    if not files:
        print(f"No experiment results found in '{results_dir}'. Run experiments first.")
        return

    rows = []
    for filepath in files:
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            exp = data.get("experiment", {})
            ret = data.get("retrieval_metrics", {})
            eff = data.get("efficiency_metrics", {})

            model_name = exp.get("model_name", "embeddinggemma-300m")
            model_short = model_name.split("/")[-1]

            rows.append({
                "Model": model_short,
                "Method": exp.get("method", "N/A"),
                "Dim": exp.get("target_dim", "N/A"),
                "Recall@1": ret.get("Recall@1", 0.0),
                "Recall@5": ret.get("Recall@5", 0.0),
                "Recall@10": ret.get("Recall@10", 0.0),
                "NDCG@10": ret.get("NDCG@10", 0.0),
                "MRR@10": ret.get("MRR@10", 0.0),
                "Latency (ms)": eff.get("Compression Latency (ms/query)", 0.0),
                "VRAM (MB)": eff.get("Peak VRAM (MB)", 0.0),
                "Storage Reduction": eff.get("Storage Reduction Factor", 1.0)
            })
        except Exception as e:
            print(f"Error reading {filepath}: {e}")

    if not rows:
        return

    # Sort rows by Model, then Dimension descending, then NDCG@10 descending
    rows.sort(key=lambda r: (str(r["Model"]), -int(r["Dim"]) if isinstance(r["Dim"], int) else 0, -float(r["NDCG@10"])))

    # Generate Markdown Table
    md_lines = [
        "# Consolidated Embedding Compression Comparison Report",
        "",
        "| Model | Dimension | Method | Recall@1 | Recall@5 | Recall@10 | NDCG@10 | MRR@10 | Latency (ms) | VRAM (MB) | Storage Reduction |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    ]

    csv_lines = [
        "Model,Dimension,Method,Recall@1,Recall@5,Recall@10,NDCG@10,MRR@10,Latency_ms,VRAM_MB,Storage_Reduction"
    ]

    for r in rows:
        md_lines.append(
            f"| `{r['Model']}` | **{r['Dim']}D** | `{r['Method']}` | {r['Recall@1']:.4f} | {r['Recall@5']:.4f} | {r['Recall@10']:.4f} | "
            f"**{r['NDCG@10']:.4f}** | {r['MRR@10']:.4f} | {r['Latency (ms)']:.3f} | {r['VRAM (MB)']:.1f} | {r['Storage Reduction']}x |"
        )
        csv_lines.append(
            f"{r['Model']},{r['Dim']},{r['Method']},{r['Recall@1']:.4f},{r['Recall@5']:.4f},{r['Recall@10']:.4f},"
            f"{r['NDCG@10']:.4f},{r['MRR@10']:.4f},{r['Latency (ms)']:.3f},{r['VRAM (MB)']:.1f},{r['Storage Reduction']}"
        )

    md_report = "\n".join(md_lines)
    csv_report = "\n".join(csv_lines)

    md_path = os.path.join(results_dir, "comparison_report.md")
    csv_path = os.path.join(results_dir, "comparison_table.csv")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_report + "\n")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(csv_report + "\n")

    print(f"\nConsolidated comparison reports successfully generated:\n  - {md_path}\n  - {csv_path}\n")
    print(md_report)

if __name__ == "__main__":
    res_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
    compare_results(res_dir)
