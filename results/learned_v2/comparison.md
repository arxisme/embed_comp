# Embedding Compression: Full Method Comparison

All methods at 512D, 256D, and 128D compression — including `learned_v2` results from `embeddinggemma-300m`.

**Baseline (no compression):** `768D identity` — Recall@1: 0.5418 | NDCG@10: 0.7232 | MRR@10: 0.6816 | VRAM: 3267.9 MB

---

## 512D — 1.5x Storage Reduction

| Method | Recall@1 | Recall@5 | Recall@10 | NDCG@10 | MRR@10 | Latency (ms) | VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| pca | **0.5568** | **0.8025** | 0.8601 | **0.7177** | **0.6793** | 0.001 | 3269.1 |
| truncation | 0.5498 | 0.7935 | 0.8421 | 0.7082 | 0.6736 | 0.001 | 3267.9 |
| mrl | 0.5498 | 0.7935 | 0.8421 | 0.7082 | 0.6736 | 0.001 | 3269.1 |
| random_proj | 0.5359 | 0.7960 | **0.8611** | 0.7140 | 0.6760 | 0.001 | 3269.1 |
| learned_v2 ✨ | 0.3340 | 0.5458 | 0.6121 | 0.4828 | 0.4466 | 0.003 | 6311.2 |
| learned | 0.2883 | 0.4703 | 0.5639 | 0.4220 | 0.3831 | 0.001 | 3335.5 |

---

## 256D — 3.0x Storage Reduction

| Method | Recall@1 | Recall@5 | Recall@10 | NDCG@10 | MRR@10 | Latency (ms) | VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| random_proj | **0.5276** | **0.7384** | 0.8088 | **0.6760** | **0.6412** | 0.001 | 3269.1 |
| pca | 0.4973 | 0.7346 | **0.8196** | 0.6628 | 0.6219 | 0.001 | 3269.1 |
| truncation | 0.4788 | 0.6917 | 0.7678 | 0.6319 | 0.5986 | 0.001 | 3267.9 |
| mrl | 0.4788 | 0.6917 | 0.7678 | 0.6319 | 0.5986 | 0.001 | 3269.1 |
| learned_v2 ✨ | 0.3443 | 0.5059 | 0.5941 | 0.4679 | 0.4385 | 0.003 | 6311.2 |
| learned | 0.2908 | 0.4676 | 0.5576 | 0.4230 | 0.3922 | 0.001 | 3335.5 |

---

## 128D — 6.0x Storage Reduction

| Method | Recall@1 | Recall@5 | Recall@10 | NDCG@10 | MRR@10 | Latency (ms) | VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| random_proj | 0.3747 | 0.5991 | 0.6835 | 0.5331 | **0.4972** | 0.001 | 3269.1 |
| pca | 0.3559 | **0.6247** | **0.7121** | **0.5400** | 0.4936 | 0.001 | 3269.1 |
| learned_v2 ✨ | **0.3646** | 0.5570 | 0.6311 | 0.4994 | 0.4648 | 0.003 | 6311.2 |
| truncation | 0.3393 | 0.5365 | 0.6216 | 0.4784 | 0.4412 | 0.001 | 3267.9 |
| mrl | 0.3393 | 0.5365 | 0.6216 | 0.4784 | 0.4412 | 0.001 | 3269.1 |
| learned | 0.2986 | 0.4692 | 0.5479 | 0.4228 | 0.3938 | 0.001 | 3335.5 |

---

## learned vs learned_v2 — Delta

| Dim | Recall@1 | Recall@5 | Recall@10 | NDCG@10 | MRR@10 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 512 | +0.0457 | +0.0755 | +0.0482 | +0.0608 | +0.0635 |
| 256 | +0.0535 | +0.0383 | +0.0365 | +0.0449 | +0.0463 |
| 128 | +0.0660 | +0.0878 | +0.0832 | +0.0766 | +0.0710 |

`learned_v2` beats `learned` across every metric and every dimension. Gains are largest at **128D** (+8.8% Recall@5, +7.7% NDCG@10).

---

## Key Takeaways

- `pca` and `random_proj` remain the top performers at every dimension.
- `learned_v2` at **128D** achieves the **best Recall@1 (0.3646)** among all learned/truncation/mrl methods, and ranks 3rd overall (behind random_proj and pca only).
- `learned_v2` consistently outranks `truncation` and `mrl` at 128D across all metrics.
- `learned_v2` VRAM cost (~6311 MB) is ~1.9x higher than other methods (~3270 MB).
