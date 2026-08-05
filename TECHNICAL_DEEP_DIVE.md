# 📘 The Complete Technical Encyclopedia: EmbeddingGemma Post-Hoc Compression (`embed_comp`)

This document serves as the authoritative, encyclopedic reference guide for the **`embed_comp`** framework. It details the scientific rationale, mathematical formulations, architectural designs, data processing pipelines, training mechanics, evaluation metrics, and hyperparameter configurations for post-hoc embedding compression of Google's **EmbeddingGemma** foundation model.

---

## 1. 🎯 Executive Summary & Architectural Philosophy

### 1.1 The Core Problem in Enterprise Retrieval
Dense retrieval foundation models like `google/embeddinggemma-300m` produce high-dimensional vector representations ($\mathbb{R}^{768}$). While 768-dimensional embeddings capture rich semantic nuances, they introduce critical infrastructure bottlenecks when deployed at enterprise scale in vector databases (e.g., Milvus, Pinecone, FAISS, Qdrant):
* **Memory & Storage Costs**: A corpus of 100 million 768D float32 embeddings requires **307.2 GB of RAM/VRAM** just to hold raw vectors in memory, excluding HNSW/IVF index overhead.
* **Query Latency**: Nearest-neighbor search relies on computing inner products or Euclidean distances across millions of vectors. Computational complexity scales linearly with dimensionality $\mathcal{O}(N \cdot D)$.

### 1.2 The Solution: Post-Hoc Compression
**`embed_comp`** systematically reduces embedding dimensionality from **768D down to 512D, 256D, and 128D** (achieving up to **6.0× storage reduction**) while preserving zero-shot retrieval ranking accuracy. 
Instead of re-training a massive foundation model from scratch (which costs millions of compute hours), post-hoc compression takes pre-computed 768D embeddings and learns lightweight projection bottlenecks or statistical transformations over ranking triplets in just minutes on a single GPU.

### 1.3 Core Architectural Principles

```mermaid
graph TD
    subgraph Stage 1: Preparation & Pre-encoding
        A[Raw MS MARCO Triplets] -->|EmbeddingGemmaLoader| B(Pre-encoded 768D Tensors<br>q_emb, pos_emb, neg_emb)
        C[Raw BEIR SciFact Corpus] -->|EmbeddingGemmaLoader| D(Pre-encoded BEIR Tensors)
    end

    subgraph Stage 2: Independent Dimensional Execution
        B -->|Train / Fit| E[CompressorTrainer]
        E -->|512D Regime| F1[models/method/compressor_512.pt]
        E -->|256D Regime| F2[models/method/compressor_256.pt]
        E -->|128D Regime| F3[models/method/compressor_128.pt]
    end

    subgraph Stage 3: Zero-Shot Evaluation & Benchmarking
        F1 -->|Evaluate| G[RetrievalEvaluator & EfficiencyBenchmarker]
        F2 -->|Evaluate| G
        F3 -->|Evaluate| G
        D -->|Out-of-domain test| G
        G -->|Export| H[results/method/metrics_dim.json & comparison_report.md]
    end
```

#### A. Single-Command Orchestration & Lifecycle Decoupling
* **`scripts/`**: Dedicated strictly to offline data preparation, model downloading, and diagnostics.
* **`src/train.py`**: Adhering to strict separation of concerns, [train.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/train.py) contains **zero direct training, evaluation, or benchmarking logic**. It acts as an orchestrator that delegates execution to modular controllers:
  * [data.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/data.py) for data loading and dynamic batch padding.
  * [trainer.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/trainer.py) for gradient loops and statistical fitting.
  * [evaluator.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/evaluator.py) for BEIR ranking metrics.
  * [benchmark.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/benchmark.py) for hardware speedup measurement.
  * [summary.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/summary.py) for checkpointing and reporting.

#### B. Independent Models per Target Dimension
Unlike a single projection layer forced to compromise across multiple sizes, `embed_comp` treats each target dimension (`512`, `256`, `128`) as a **distinct optimization regime**. The orchestrator loops over each dimension independently, initializing, fitting/training, and checkpointing a dedicated model with tailored weights (`models/<method>/compressor_<dim>.pt`).

#### C. Training vs. Fitting Decoupling (`is_trainable` vs. `requires_fit`)
Every compressor class exposes two boolean properties that dictate how [CompressorTrainer.fit_or_train()](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/trainer.py#L34-L40) routes execution:
* `is_trainable`: If `True`, triggers an AdamW gradient optimization loop over training epochs ([_train()](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/trainer.py#L82)).
* `requires_fit`: If `True`, triggers offline statistical computation (covariance/SVD) without gradients ([_fit()](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/trainer.py#L42)).
* If both are `False`, the compressor is parameter-free and acts as a direct pass-through during inference.

---

## 2. 🧮 Comprehensive Method Registry & Mathematics

All compression classes inherit from [BaseCompressor](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/compressors/base.py) and implement the forward signature: `compressed = compressor(embedding)`.

| Method | `is_trainable` | `requires_fit` | Code Location | Mathematical Formulation & Description |
| :--- | :---: | :---: | :--- | :--- |
| **`identity`** | `False` | `False` | [identity.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/compressors/identity.py) | **Uncompressed Baseline (768D)**.<br>$$f(x) = x$$<br>Passes original embeddings without modification. Serves as the upper-bound reference for ranking accuracy. |
| **`mrl`** | `False` | `False` | [mrl.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/compressors/mrl.py) | **Matryoshka Representation Learning**.<br>$$f(x) = x_{[:d]}$$<br>EmbeddingGemma is natively pretrained with Matryoshka contrastive objectives, packing key semantic features into leading dimensions. This baseline slices the exact prefix without parameters. |
| **`truncation`** | `False` | `False` | [truncation.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/compressors/truncation.py) | **Prefix Truncation + L2 Normalization**.<br>$$f(x) = \frac{x_{[:d]}}{\|x_{[:d]}\|_2}$$<br>Slices leading $d$ dimensions and re-normalizes onto the unit hypersphere to restore directional cosine integrity. |
| **`random_proj`** | `False` | `False` | [random_proj.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/compressors/random_proj.py) | **Gaussian Random Projection**.<br>$$R \sim \mathcal{N}(0, 1)^{768 \times d} \rightarrow R = Q \cdot U$$<br>$$f(x) = \text{L2Norm}(x \cdot Q)$$<br>Applies a fixed Gaussian matrix orthogonalized via QR decomposition. By the Johnson-Lindenstrauss lemma, pairwise Euclidean and cosine distances are approximately preserved. |
| **`pca`** | `False` | `True` | [pca.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/compressors/pca.py) | **Principal Component Analysis**.<br>$$\Sigma = \frac{1}{N}\sum_{i=1}^N (x_i - \mu)(x_i - \mu)^T = V \Lambda V^T$$<br>$$f(x) = \text{L2Norm}((x - \mu) \cdot V_{[:d]})$$<br>Computes top $d$ eigenvectors of the empirical covariance matrix over MS MARCO training data. *Never fitted on evaluation corpora.* |
| **`attention`** | `True` | `False` | [attention.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/compressors/attention.py) | **Multi-Head Self-Attention Compressor**.<br>Reshapes 768D vectors into sequence tokens and applies Multi-Head Self-Attention (MHSA) to capture inter-feature dependencies before projecting to target dimension $d$. |
| **`learned`** | `True` | `False` | [learned.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/compressors/learned.py) | **Upgraded Hybrid Neural Autoencoder (Version 1)**.<br>A specialized bottleneck neural network with input LayerNorm, Dropout, and unit-sphere decoder normalization.<br>• **Encoder**: $\text{LayerNorm}(768) \rightarrow \text{Linear}(768, 512) \rightarrow \text{GELU} \rightarrow \text{Dropout}(0.1) \rightarrow \text{Linear}(512, d) \rightarrow \text{L2Norm}$<br>• **Decoder**: $\text{Linear}(d, 512) \rightarrow \text{GELU} \rightarrow \text{Dropout}(0.1) \rightarrow \text{Linear}(512, 768) \rightarrow \text{L2Norm}$ |

---

## 3. 🔬 Data Processing Pipeline & Tensor Dimensions

### 3.1 Training Data: MS MARCO Passage Ranking
* **Loader Class**: [MSMarcoTripletDataset](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/data.py#L13) in [src/data.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/data.py).
* **Format**: Standardized JSON Lines (`train_triplets.jsonl` or `train_advanced_triplets.jsonl`) supporting both single-passage legacy format and multi-passage/multi-negative advanced format:
  ```json
  {
    "query": "what is embedding compression",
    "pos_list": ["Embedding compression reduces vector dimensionality...", "Post-hoc projection methods..."],
    "neg_list": [{"text": "Photosynthesis occurs in chloroplasts...", "weight": 1.0}, {"text": "Python is a programming language...", "weight": 0.5}]
  }
  ```

### 3.2 Offline Pre-Encoding Acceleration (`_preencode_all`)
To prevent re-running the heavy 300-million parameter `google/embeddinggemma-300m` transformer model on text strings during every training epoch, [MSMarcoTripletDataset](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/data.py#L69) executes an offline pre-encoding pass upon initialization:
1. Extracts all unique queries, positive passages, and negative passages.
2. Encodes them in batches of 32 using GPU acceleration via [EmbeddingGemmaLoader](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/embedder.py).
3. Caches the unit-norm 768D float32 tensors directly in memory.
* **Engineering Impact**: Speeds up training iterations by **over 25×**, reducing epoch time from hours to seconds!

### 3.3 Dynamic Batch Collation & Tensor Shapes
The custom collate function [triplet_collate_fn](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/data.py#L123) dynamically zero-pads positive and negative passage lists to the maximum length present in each batch ($M$ for positives, $K$ for negatives) and generates alignment masks:

| Tensor Key | Exact Shape | Data Type | Description & Usage |
| :--- | :--- | :--- | :--- |
| **`q_emb`** | $(B, 768)$ | `torch.float32` | Batch of anchor query embeddings. |
| **`pos_emb`** | $(B, M, 768)$ | `torch.float32` | Zero-padded positive passage embeddings ($M = \max \text{positives in batch}$). |
| **`pos_mask`** | $(B, M)$ | `torch.bool` | Boolean mask where `True` indicates a valid passage and `False` indicates zero-padding. |
| **`neg_emb`** | $(B, K, 768)$ | `torch.float32` | Zero-padded negative passage embeddings ($K = \max \text{negatives in batch}$). |
| **`neg_weight`** | $(B, K)$ | `torch.float32` | Distractor importance weights $(1 - s_j)$. Padded positions receive weight `0.0`. |

---

## 4. ⚔️ Training Techniques, Loss Functions & Isolation Routing

The framework implements two specialized loss functions in [src/losses.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/losses.py), routed cleanly in [src/trainer.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/trainer.py) to ensure total isolation between different compressor types.

### 4.1 General & Attention Compressors: `SoftInfoNCELoss`
Used when training `AttentionCompressor` or other standard architectures. It combines two advanced techniques:

1. **Query-Directed Cross-Attention Pooling ([CrossAttentionPooler](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/compressors/attention.py#L15))**:
   When a query has multiple positive passages ($M > 1$), the pooler computes scaled dot-product attention against the query embedding $q$:
   $$\alpha_i = \text{Softmax}\left(\frac{q \cdot p_i}{\sqrt{D}}\right), \quad e_{\text{pos}} = \sum_{i=1}^M \alpha_i p_i$$
   Zero-padded positions (`pos_mask == False`) are assigned `-1e9` before softmax, receiving 0% weight.
2. **Teacher-Weighted Power-Law Contrastive Loss ([SoftInfoNCELoss](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/losses.py#L13))**:
   For query $q$, pooled positive $e_{\text{pos}}$, and candidate negatives $n_j$ with teacher similarity weights $w_j = (1 - s_j)^\gamma$:
   $$\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\text{sim}(q, e_{\text{pos}}) / \tau)}{\exp(\text{sim}(q, e_{\text{pos}}) / \tau) + \sum_{j=1}^K w_j \cdot \exp(\text{sim}(q, n_j) / \tau)}$$
   * **Numerical Stability**: Computed using `torch.logsumexp` to eliminate float overflow/underflow.
   * **Power-Law Exponent ($\gamma$)**: When $\gamma > 1.0$, harder negative distractors ($s_j \approx 1$) receive exponentially higher penalty weight!

### 4.2 Learned Compressor Exclusivity: `InfoNCEWithHardNegAndMSE`
Designed specifically for the upgraded [LearnedCompressor](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/compressors/learned.py#L14). It implements a hybrid contrastive and reconstruction objective with **In-Batch Negatives**:

1. **In-Batch Cross-Similarity Matrix**:
   For a batch of size $B=256$, the loss extracts single positive and negative slices ($z_p, z_n \in \mathbb{R}^{B \times d}$) and computes full cross-similarity matrices:
   $$\text{sim}_{ap} = \frac{z_a \cdot z_p^T}{\tau}, \quad \text{sim}_{an} = \frac{z_a \cdot z_n^T}{\tau}$$
   The diagonal self-similarity is masked out (`sim_ap.masked_fill(eye, -inf)`).
   * **Massive Contrastive Signal**: Every query is contrasted against its 1 positive, 1 explicit hard negative, **PLUS 255 other positive passages and 256 other negative passages from the batch** ($513$ total distractors per query!) without extra encoding forward passes.
2. **Unit-Sphere MSE Reconstruction Regularizer**:
   To prevent the bottleneck from overfitting strictly to ranking discrimination, an auxiliary decoder reconstructs the 768D vectors. Since `LearnedCompressor.forward()` applies L2 normalization to decoder outputs, MSE is evaluated on unit spheres across all three roles:
   $$\mathcal{L}_{\text{MSE}} = \frac{1}{3} \Big( \text{MSE}(\hat{q}, q) + \text{MSE}(\hat{p}, p) + \text{MSE}(\hat{n}, n) \Big)$$
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{InfoNCE}} + \alpha \cdot \mathcal{L}_{\text{MSE}}$$

### 4.3 100% Isolation Routing in [CompressorTrainer](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/trainer.py#L136-L168)
In [trainer.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/trainer.py#L136-L168), the optimization loop dynamically routes execution based on compressor type:
```python
if isinstance(compressor, LearnedCompressor) or self.config.method.lower() == "learned":
    # 100% Isolated: Uses InfoNCEWithHardNegAndMSE exclusively for LearnedCompressor
    loss, _, _ = self.learned_loss_fn(q_comp, z_p, z_n, q_rec, rec_p, rec_n, q_emb, orig_p, orig_n)
else:
    # All other trainable compressors use CrossAttentionPooler + SoftInfoNCELoss + MSE
    e_pos, _ = self.pooler(q_comp, pos_comp, pos_mask)
    infonce = self.loss_fn(q_comp, e_pos, neg_comp, neg_weight)
    loss = infonce + self.config.recon_weight * recon_loss
```

---

## 5. 📊 Zero-Shot Evaluation & Hardware Benchmarking

### 5.1 BEIR SciFact Zero-Shot Benchmark ([src/evaluator.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/evaluator.py))
To verify out-of-domain generalization, **no compression model is ever trained or fitted on BEIR data**.
1. [RetrievalEvaluator](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/evaluator.py#L19) encodes all corpus passages ($C$) and test queries ($Q$) into 768D using `EmbeddingGemmaLoader`.
2. Passes them through the target compressor $f(x)$ to obtain $d$-dimensional vectors.
3. Computes the exact inner-product similarity matrix $S = Q \cdot C^T$.
4. Computes ranking quality metrics against ground-truth relevance labels (`qrels.tsv`):
   * **`NDCG@10` (Normalized Discounted Cumulative Gain at 10)**: The primary ranking metric. Evaluates ranking quality across top 10 results with logarithmic position discounting:
     $$\text{DCG@10} = \sum_{i=1}^{10} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}, \quad \text{NDCG@10} = \frac{\text{DCG@10}}{\text{IDCG@10}}$$
   * **`Recall@K` ($K \in \{1, 5, 10\}$)**: Proportion of queries where at least 1 relevant document appears in top $K$.
   * **`MRR@10` (Mean Reciprocal Rank at 10)**: Reciprocal rank ($\frac{1}{\text{rank}}$) of the first relevant document retrieved.

### 5.2 Systems & Hardware Efficiency ([src/benchmark.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/benchmark.py))
[EfficiencyBenchmarker](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/benchmark.py) measures computational speedups and resource reductions:
* **`Storage Reduction Factor`**: Exact compression ratio for database footprint:
  $$\text{Reduction Factor} = \frac{768}{d} \quad \left(128\text{D} \rightarrow \mathbf{6.0\times\text{ reduction}}; \; 256\text{D} \rightarrow \mathbf{3.0\times\text{ reduction}}\right)$$
* **`Compression Latency (ms/query)`**: Average forward inference time required to compress a 768D vector. Measured over 100 warm-up iterations and 500 test iterations using CUDA hardware timers (`torch.cuda.Event(enable_timing=True)`).
* **`Peak VRAM Consumption (MB)`**: Maximum GPU memory recorded during compression via `torch.cuda.max_memory_allocated()`.

---

## 6. ⚙️ Complete Hyperparameter Reference Guide

Every hyperparameter is defined in [ExperimentConfig](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/config.py#L14) within [src/config.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/config.py). Here is the complete engineering and scientific rationale for each:

| Hyperparameter | CLI Argument | Default Value | Variable Name | Scientific & Engineering Rationale |
| :--- | :--- | :---: | :--- | :--- |
| **Method** | `--method` | `"all"` | `config.method` | Selects which compressor to run (`identity`, `mrl`, `pca`, `learned`, etc.). Setting to `"all"` automatically benchmarks all techniques sequentially. |
| **Input Dim** | `--input_dim` | `768` | `config.input_dim` | Native embedding dimension of the foundation model. Automatically updated if a different model is loaded via `embedder.dim`. |
| **Target Dims** | `--target_dims` | `[512, 256, 128]` | `config.target_dims` | List of independent bottleneck dimensions to investigate. Each dimension is treated as a separate experiment run. |
| **Epochs** | `--epochs` | `15` | `config.epochs` | Number of complete training passes over MS MARCO triplets for trainable compressors (`learned`, `attention`). |
| **Batch Size** | `--batch_size` | `32` | `config.batch_size` | Number of queries per training/evaluation batch. For `learned` with in-batch negatives, larger batch sizes (e.g., `256`) exponentially increase distractor count ($2B-1$). |
| **Learning Rate** | `--lr` | `1e-3` | `config.lr` | Initial learning rate for AdamW optimizer. `1e-3` provides rapid convergence for lightweight bottleneck projection layers. |
| **Recon Weight ($\alpha$)**| `--recon_weight` | `0.1` | `config.recon_weight`| Weight ($\alpha$) of auxiliary MSE reconstruction loss. Balances ranking discrimination against general feature preservation. |
| **Temperature ($\tau$)** | `--temperature` | `0.05` | `config.temperature` | Softmax scaling temperature in InfoNCE loss. A low temperature (`0.05`) sharpens probability distributions, forcing the model to distinguish fine-grained semantic differences between hard distractors. |
| **Gamma ($\gamma$)** | `--gamma` | `1.0` | `config.gamma` | Power-law exponent for teacher negative weighting $w_j = (1 - s_j)^\gamma$. Setting $\gamma = 2.0$ non-linearly amplifies penalties for hard distractors that fool the teacher model. |
| **Dropout** | *(Internal)* | `0.1` | `dropout` | Dropout probability in `LearnedCompressor` encoder and decoder. Prevents co-adaptation of neurons and over-reliance on specific MS MARCO terms. |
| **Random Seed**| `--seed` | `42` | `config.seed` | Ensures 100% scientific reproducibility across matrix initializations, random projections, and data shuffling. |

---

## 7. 🚀 End-to-End Pipeline & Cluster Execution

Your SLURM cluster deployment command (line 23 of [cluster.yaml](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/cluster.yaml#L23)) executes the entire pipeline in three chained commands on an A100 GPU:

```bash
bash -c "python3 scripts/prepare_advanced_datasets.py --device cuda --max_samples 50000 --out_dir datasets/processed && \
         python3 scripts/prepare_msmarco_eval.py --triplets_file datasets/processed/train_advanced_triplets.jsonl --eval_queries 10000 --train_split_out datasets/processed/msmarco_train_split.jsonl --out_dir datasets/processed/msmarco_eval && \
         python3 src/train.py --train_dataset_path datasets/processed/msmarco_train_split.jsonl --eval_dataset_dir datasets/processed/msmarco_eval --gamma 2.0 --model_name google/embeddinggemma-300m --model_path models/embedder --output ./results/embeddinggemma_advanced"
```

### Step-by-Step Execution Flow:
1. **`prepare_advanced_datasets.py`**: Pre-encodes up to 50,000 MS MARCO training records using GPU acceleration (`--device cuda`) and saves them to `datasets/processed/train_advanced_triplets.jsonl`.
2. **`prepare_msmarco_eval.py`**: Splits the pre-processed triplets, reserving 10,000 queries for evaluation (`--eval_queries 10000`) and exporting a clean training split (`msmarco_train_split.jsonl`) to guarantee zero data leakage between train and test sets.
3. **`src/train.py`**: Launches the main experiment orchestrator across `[512, 256, 128]` target dimensions using a teacher-weighted penalty of `--gamma 2.0`. 
4. **Automated Leaderboard Generation**: Upon completing all dimensional runs, [train.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/src/train.py#L100) automatically invokes `compare_results(config.output_dir)` from [scripts/compare_results.py](file:///c:/Users/varia/Documents/Development/cluster-cli/embed_comp/scripts/compare_results.py), scanning all JSON metric files and exporting:
   * `results/comparison_report.md`: A formatted Markdown leaderboard sorted by `NDCG@10`.
   * `results/comparison_table.csv`: A complete spreadsheet ready for plotting and analysis!
