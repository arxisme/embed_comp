# embed_comp: Investigation into Post-Hoc Embedding Compression for EmbeddingGemma

A modular, research-grade framework investigating post-hoc embedding dimensionality reduction and compression techniques for **EmbeddingGemma** (Google's state-of-the-art 768-dimensional dense retrieval foundation model). 

This project addresses a critical bottleneck in modern enterprise vector search: high-dimensional embeddings (`768D`) incur massive RAM/SSD storage costs in vector databases (e.g., Milvus, Pinecone, FAISS) and increase inner-product distance computation latency during nearest-neighbor search. By systematically reducing embedding dimensionality (`768 → 512, 256, 128`), this framework achieves **up to 6.0× storage reduction and faster query latency** while rigorously preserving zero-shot retrieval ranking accuracy.

---

## 🏛️ Architectural Philosophy & Core Principles

The framework is architected around strict modular separation of concerns designed for seamless experimentation, zero code duplication, and single-command execution.

### 1. Two-Stage Lifecycle Decoupling
* **`scripts/`**: Handles all environment preparation, model downloads, dataset standardization, and offline diagnostics.
* **`src/train.py`**: The single-command experiment orchestrator. Adhering strictly to clean software design, `train.py` contains **zero direct training, evaluation, or benchmarking logic**, delegating execution strictly to specialized modular controllers.

### 2. Independent Models per Target Dimension
Unlike one-size-fits-all projection layers, `embed_comp` treats compression across different target dimensions (`512D`, `256D`, `128D`) as fundamentally distinct optimization regimes. For every target dimension specified, the framework initializes, fits/trains, evaluates, and checkpoints an **independent compressor instance** with dedicated weights (`models/<method>/compressor_<dim>.pt`).

### 3. Decoupling Training vs. Fitting (`is_trainable` vs `requires_fit`)
Every compressor class explicitly exposes two independent boolean properties:
```python
is_trainable: bool  # True if requires gradient optimization over epochs (AdamW/backprop)
requires_fit: bool  # True if requires offline statistical fitting before inference (SVD/Covariance)
```
The orchestration engine dynamically routes execution based on these properties:
```python
if compressor.is_trainable:
    trainer._train(compressor)  # Gradient loop over MS MARCO triplets
elif compressor.requires_fit:
    trainer._fit(compressor)    # Exact covariance / SVD decomposition on MS MARCO samples
else:
    pass                        # Parameter-free baseline (pass-through inference)
```

---

## 🔬 Compression Techniques & Modular Registry (`src/compressors/`)

All compressors inherit from `BaseCompressor` and implement the standardized forward signature: `compressed = compressor(embedding)`.

| Method | `is_trainable` | `requires_fit` | Description & Mathematical Formulation |
| :--- | :---: | :---: | :--- |
| **`identity`** | `False` | `False` | **Uncompressed Baseline (768D)**.<br>Passes the original EmbeddingGemma representation directly without modification: $f(x) = x$. Serves as the upper-bound reference for retrieval ranking accuracy. |
| **`mrl`** | `False` | `False` | **Official Matryoshka Representation Learning Baseline**.<br>EmbeddingGemma is natively pretrained with Matryoshka contrastive objectives, packing the most salient semantic features into the leading prefix of the embedding vector. This baseline extracts the exact prefix slice directly without trainable parameters or reconstruction layers:<br>$$f(x) = x_{[:d]}$$ |
| **`truncation`** | `False` | `False` | **Prefix Truncation + Normalization**.<br>Slices the leading $d$ dimensions and applies L2 hyperspherical normalization on the unit sphere:<br>$$f(x) = \frac{x_{[:d]}}{\|x_{[:d]}\|_2}$$ |
| **`random_proj`** | `False` | `False` | **Gaussian Random Projection**.<br>Applies a fixed Gaussian random projection matrix $R \in \mathbb{R}^{768 \times d}$ orthogonalized via QR decomposition ($R = Q \cdot U$). By the Johnson-Lindenstrauss lemma, pairwise Euclidean and cosine distances are approximately preserved:<br>$$f(x) = \text{L2Norm}(x \cdot Q)$$ |
| **`pca`** | `False` | `True` | **Principal Component Analysis (Exact Covariance / SVD)**.<br>Computes the top $d$ eigenvectors of the empirical covariance matrix over MS MARCO training embeddings. Projects vectors onto the principal orthogonal directions of maximum variance:<br>$$f(x) = \text{L2Norm}((x - \mu) \cdot V_{[:d]})$$<br>*(Note: Fitted strictly on MS MARCO training data; never fitted on evaluation corpora).* |
| **`learned`** | `True` | `False` | **Learned Bottleneck Neural Compressor (Version 1)**.<br>A dedicated bottleneck feedforward neural network optimized directly via retrieval-oriented supervision on MS MARCO triplets.<br>• **Encoder**: $\text{Linear}(768, 512) \rightarrow \text{LayerNorm} \rightarrow \text{GELU} \rightarrow \text{Linear}(512, d) \rightarrow \text{L2Norm}$<br>• **Auxiliary Decoder**: $\text{Linear}(d, 512) \rightarrow \text{GELU} \rightarrow \text{Linear}(512, 768)$<br>Trained via a joint loss function combining InfoNCE retrieval contrastive loss with an auxiliary MSE reconstruction regularizer:<br>$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{InfoNCE}}(q, p, n) + \alpha \cdot \mathcal{L}_{\text{MSE}}(q, \hat{q})$$ |

---

## 📚 Datasets & Evaluation Corpora (`data/`)

To ensure scientific rigor and eliminate data leakage, the framework enforces strict separation between training statistical priors and out-of-domain evaluation benchmarks.

### 1. Training Dataset: MS MARCO Passage Ranking (`datasets/processed/train_triplets.jsonl`)
* **Source**: Loaded automatically from Hugging Face `datasets` via `load_dataset("microsoft/ms_marco", "v1.1", split="train")`.
* **Role**: Used exclusively for gradient optimization of trainable models (`learned`) and covariance statistical fitting of statistical models (`pca`).
* **Format**: Standardized JSON Lines format containing query-positive-negative triplets:
  ```json
  {"query": "what is embedding compression", "pos": "Embedding compression reduces vector dimensionality...", "neg": "Photosynthesis occurs in plant chloroplasts..."}
  ```
* **Usage**: During training, batches of triplets are encoded into 768D representations by `google/embeddinggemma-300m`. The Learned Compressor optimizes ranking distance such that $\text{sim}(f(q), f(p)) \gg \text{sim}(f(q), f(n))$. For PCA, query and positive embeddings are sampled to construct the empirical covariance matrix.

### 2. Evaluation Dataset: BEIR SciFact Zero-Shot Benchmark (`datasets/processed/beir_eval/`)
* **Source**: Loaded automatically from Hugging Face `datasets` via `load_dataset("BeIR/scifact-qrels")` and `load_dataset("BeIR/scifact")`.
* **Role**: Out-of-domain zero-shot evaluation benchmark. **No compression model is ever trained or fitted on BEIR data.**
* **Structure**: Standard BEIR directory layout:
  ```text
  datasets/processed/beir_eval/
    ├── corpus.jsonl       # Document library consisting of passages {"_id": "doc_1", "title": "...", "text": "..."}
    ├── queries.jsonl      # Test queries {"_id": "q_1", "text": "..."}
    └── qrels.tsv          # Ground-truth relevance labels mapping query_id -> corpus_id -> relevance_score
  ```
* **Execution**: Evaluator encodes the entire document corpus and test queries into 768D embeddings, passes them through the target compressor $f(x)$ at dimension $d$, and performs exact inner-product dense ranking.

---

## 📊 Evaluation & Benchmarking Metrics

Every experiment run evaluates two complementary dimensions of system performance: dense retrieval accuracy and hardware execution efficiency.

### 1. Dense Retrieval Ranking Quality (`RetrievalEvaluator`)
Measures semantic search precision over the BEIR evaluation corpus:
* **`NDCG@10` (Normalized Discounted Cumulative Gain at 10)**: The primary search ranking metric. Evaluates ranking quality across the top 10 results while applying logarithmic position discount penalties if relevant documents appear lower in the list.
* **`Recall@K` ($K \in \{1, 5, 10\}$)**: The proportion of queries for which at least one ground-truth relevant passage successfully appears within the top $K$ retrieved candidates.
* **`MRR@10` (Mean Reciprocal Rank at 10)**: The average reciprocal rank ($\frac{1}{\text{rank}}$) of the first relevant document retrieved across all test queries.

### 2. Hardware & Systems Efficiency (`EfficiencyBenchmarker`)
Measures runtime resource savings achieved by the compressed embeddings:
* **`Storage Reduction Factor`**: Exact compression ratio for vector database memory and disk footprint:
  $$\text{Reduction Factor} = \frac{\text{Input Dimension (768)}}{\text{Target Dimension (d)}}$$
  *(Example: $128\text{D} \rightarrow 6.0\times\text{ reduction}$; $256\text{D} \rightarrow 3.0\times\text{ reduction}$).*
* **`Compression Latency (ms/query)`**: Average end-to-end forward inference time required to compress a 768D embedding vector on the target compute device.
* **`Peak VRAM Consumption (MB)`**: Maximum PyTorch GPU memory footprint recorded during encoding and compression via `torch.cuda.max_memory_allocated()`.

---

## 🚀 Single-Command Execution & Workflow

### Step 1: Environment Preparation (CPU / Login Node)
Download `google/embeddinggemma-300m` weights and prepare standardized training/evaluation JSONL datasets:
```bash
python scripts/download.py  # Downloads google/embeddinggemma-300m to models/embedder
python scripts/prepare_datasets.py
python scripts/inspect_model.py
```

### Step 2: Run Experiments Across Target Dimensions (GPU Node)
Execute any compression method with a single command. The orchestrator automatically iterates across `[512, 256, 128]` target dimensions independently:

```bash
# 1. Evaluate official EmbeddingGemma Matryoshka baseline across 512, 256, 128 dimensions
python src/train.py --method mrl --target_dims 512 256 128

# 2. Fit and evaluate PCA (fitted strictly on MS MARCO) across dimensions
python src/train.py --method pca --target_dims 512 256 128

# 3. Train and evaluate Learned Compressor (Version 1) over 5 epochs
python src/train.py --method learned --target_dims 512 256 128 --epochs 5 --lr 0.001

# 4. Run a single target dimension override
python src/train.py --method learned --target_dim 128 --epochs 5
```

### Step 3: Generate Consolidated Comparison Table
After running experiments across methods, generate a side-by-side comparative leaderboard:
```bash
python scripts/compare_results.py
```
This script scans all generated results and exports:
* **`results/comparison_report.md`**: Clean Markdown leaderboard sorted by dimension and `NDCG@10`.
* **`results/comparison_table.csv`**: Full numeric CSV spreadsheet ready for plotting.

---

## 🗂️ Project Directory Structure

```text
embed_comp/
├── cluster.yaml                 # SLURM execution configuration for cluster deployment
├── apptainer.def                # Apptainer container definition (PyTorch + CUDA 12.1 offline)
├── requirements.txt             # Python dependency specifications
├── README.md                    # Comprehensive technical documentation (this file)
├── scripts/                     # Stage 1: Offline preparation and diagnostics
│   ├── download.py              # Fetches EmbeddingGemma model from Hugging Face
│   ├── prepare_datasets.py      # Prepares MS MARCO triplets and BEIR evaluation corpora
│   ├── inspect_model.py         # Inspects model embedding structure and weights
│   └── compare_results.py       # Aggregates results across runs into unified comparison tables
├── src/                         # Stage 2: Core framework execution stack
│   ├── train.py                 # Single-command orchestrator iterating across target dimensions
│   ├── config.py                # Type-safe CLI argument parser & YAML configuration loader
│   ├── embedder.py              # Offline wrapper around Google's EmbeddingGemma model
│   ├── data.py                  # PyTorch DataLoaders for triplets & BEIR datasets
│   ├── trainer.py               # Handles gradient optimization (_train) & statistical fitting (_fit)
│   ├── evaluator.py             # Computes exact NDCG@10, Recall@K, and MRR@10 metrics
│   ├── benchmark.py             # Tracks compression latency, VRAM footprint, and storage ratios
│   ├── summary.py               # Formats console output and saves individual JSON metrics
│   └── compressors/             # Modular compressor implementation registry
│       ├── __init__.py          # Factory resolver (get_compressor)
│       ├── base.py              # Abstract BaseCompressor interface
│       ├── identity.py          # 768D uncompressed baseline
│       ├── mrl.py               # Parameter-free prefix truncation MRL baseline
│       ├── truncation.py        # Standard prefix slicing + normalization
│       ├── random_proj.py       # Orthonormal Gaussian random projection
│       ├── pca.py               # SVD projection matrix fitted on MS MARCO
│       └── learned.py           # Learned bottleneck autoencoder (InfoNCE + MSE)
├── models/                      # Saved independent compressor checkpoints per dimension
│   └── learned/
│       ├── compressor_512.pt
│       ├── compressor_256.pt
│       └── compressor_128.pt
└── results/                     # Persistent JSON metrics and human-readable logs
    ├── comparison_report.md     # Consolidated cross-method Markdown leaderboard
    ├── comparison_table.csv     # Consolidated CSV data export
    └── learned/
        ├── metrics_128.json     # Machine-readable evaluation & hardware metrics
        └── summary_128.txt      # Human-readable execution summary log
```
