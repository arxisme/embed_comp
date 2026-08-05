import os
import sys
import torch
import json

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data import MSMarcoTripletDataset, get_triplet_dataloader

class MockEmbedder:
    """Mock 768d embedder for fast offline testing of DataLoader tensor collation."""
    def __init__(self, dim=768):
        self.dim = dim

    def encode(self, texts, batch_size=32):
        print(f"[MockEmbedder] Encoding {len(texts)} texts into {self.dim}d tensors...")
        return torch.randn(len(texts), self.dim, dtype=torch.float32)

def main():
    print("=== Testing Step 2: Advanced Dataset Loader & Collation ===")
    data_path = "datasets/processed_advanced/train_advanced_triplets.jsonl"
    
    if not os.path.exists(data_path):
        print(f"Error: Could not find {data_path}. Please run prepare_advanced_datasets.py first.")
        sys.exit(1)

    print("\n--- Test 1: Pre-encoded Tensor Collation (with MockEmbedder) ---")
    mock_embedder = MockEmbedder(dim=768)
    loader = get_triplet_dataloader(
        triplets_path=data_path,
        embedder=mock_embedder,
        batch_size=4,
        shuffle=False
    )

    print(f"Total batches in loader: {len(loader)}")
    for batch_idx, batch in enumerate(loader):
        print(f"\nBatch #{batch_idx + 1} Keys: {list(batch.keys())}")
        print(f"  q_emb shape:      {batch['q_emb'].shape} (dtype: {batch['q_emb'].dtype})")
        print(f"  pos_emb shape:    {batch['pos_emb'].shape} (dtype: {batch['pos_emb'].dtype})")
        print(f"  pos_mask shape:   {batch['pos_mask'].shape} (dtype: {batch['pos_mask'].dtype})")
        print(f"  neg_emb shape:    {batch['neg_emb'].shape} (dtype: {batch['neg_emb'].dtype})")
        print(f"  neg_weight shape: {batch['neg_weight'].shape} (dtype: {batch['neg_weight'].dtype})")
        
        # Verify mask alignment
        print("  Sample 0 pos_mask values:", batch["pos_mask"][0].tolist())
        print("  Sample 0 neg_weight values:", batch["neg_weight"][0].tolist())
        break  # Just check first batch

    print("\n--- Test 2: Raw Text Collation (embedder=None) ---")
    raw_loader = get_triplet_dataloader(
        triplets_path=data_path,
        embedder=None,
        batch_size=2,
        shuffle=False
    )
    for batch_idx, batch in enumerate(raw_loader):
        print(f"\nRaw Batch #{batch_idx + 1} Keys: {list(batch.keys())}")
        print(f"  Queries in batch: {len(batch['query'])}")
        print(f"  pos_list lengths: {[len(p) for p in batch['pos_list']]}")
        print(f"  neg_list lengths: {[len(n) for n in batch['neg_list']]}")
        print(f"  neg_weights lengths: {[len(w) for w in batch['neg_weights']]}")
        break

    print("\n=== Step 2 DataLoader Verification Passed Successfully ===")

if __name__ == "__main__":
    main()
