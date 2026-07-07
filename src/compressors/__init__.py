"""
src/compressors/__init__.py

Registry and factory for embedding compression methods.
"""

from typing import Dict, Type
from .base import BaseCompressor
from .identity import IdentityCompressor
from .truncation import TruncationCompressor
from .pca import PCACompressor
from .random_proj import RandomProjectionCompressor
from .learned import LearnedCompressor
from .mrl import MRLCompressor

COMPRESSOR_REGISTRY: Dict[str, Type[BaseCompressor]] = {
    "identity": IdentityCompressor,
    "truncation": TruncationCompressor,
    "pca": PCACompressor,
    "random_proj": RandomProjectionCompressor,
    "learned": LearnedCompressor,
    "mrl": MRLCompressor,
}

def get_compressor(method: str, input_dim: int = 768, target_dim: int = 128, **kwargs) -> BaseCompressor:
    method_clean = method.lower().strip()
    if method_clean not in COMPRESSOR_REGISTRY:
        raise ValueError(f"Unknown compression method '{method}'. Available: {list(COMPRESSOR_REGISTRY.keys())}")
    
    cls = COMPRESSOR_REGISTRY[method_clean]
    return cls(input_dim=input_dim, target_dim=target_dim, **kwargs)
