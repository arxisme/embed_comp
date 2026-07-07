#!/usr/bin/env python3
"""Quick smoke test for Jina model loading."""
import os, sys
sys.path.insert(0, os.path.abspath('.'))

cache = os.path.abspath('models/.cache')
os.environ['HF_HOME'] = cache
os.environ['HF_MODULES_CACHE'] = os.path.join(cache, 'modules')
os.environ['TRANSFORMERS_CACHE'] = cache

from src.embedder import MRLModelLoader

print('Loading Jina Embeddings V3...')
loader = MRLModelLoader('models/jina-embeddings-v3', device='cpu')
if loader.model is not None:
    print(f'SUCCESS! Model loaded. dim={loader.dim}')
    emb = loader.encode(['test sentence about retrieval'], normalize=True)
    print(f'Embedding shape: {emb.shape}, norm: {emb.norm().item():.4f}')
    # Quick sanity: two different sentences should have different embeddings
    e1 = loader.encode(['cats are mammals'], normalize=True)
    e2 = loader.encode(['python is a programming language'], normalize=True)
    sim = (e1 * e2).sum().item()
    print(f'Cross-sentence cosine similarity (should be < 0.95): {sim:.4f}')
    if sim < 0.95:
        print('Embeddings look semantically meaningful!')
    else:
        print('WARNING: embeddings may be degenerate (too similar).')
else:
    print('FAIL: model is None - fell back to hash embedder!')
    print('Check the CRITICAL WARNING messages above for the actual exception.')
