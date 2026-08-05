| Model | Dimension | Method | Recall@1 | Recall@5 | Recall@10 | NDCG@10 | MRR@10 | Latency (ms) | VRAM (MB) | Storage Reduction |                          │
│ | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |                                                                     │
│ | `embeddinggemma-300m` | **512D** | `learned_v2` | 0.3340 | 0.5458 | 0.6121 | **0.4828** | 0.4466 | 0.003 | 6311.2 | 1.5x |                                │
│ | `embeddinggemma-300m` | **256D** | `learned_v2` | 0.3443 | 0.5059 | 0.5941 | **0.4679** | 0.4385 | 0.003 | 6311.2 | 3.0x |                                │
│ | `embeddinggemma-300m` | **128D** | `learned_v2` | 0.3646 | 0.5570 | 0.6311 | **0.4994** | 0.4648 | 0.003 | 6311.2 | 6.0x |                                │