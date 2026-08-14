"""BirdLord: a small, testable bird-knowledge retrieval system."""

from .retrieval import BirdChunk, BirdRetriever, build_chunks, load_records
from .context import ContextBuilder, ContextBundle

__all__ = [
    "BirdChunk", "BirdRetriever", "build_chunks", "load_records",
    "ContextBuilder", "ContextBundle",
]
