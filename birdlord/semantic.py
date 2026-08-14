"""Find evidence by sentence meaning and store vectors in a FAISS index."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .retrieval import BirdChunk, SearchResult


DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEMANTIC_INDEX_PATH = PROJECT_ROOT / "artifacts" / "semantic_index"
DEFAULT_MODEL_CACHE_PATH = PROJECT_ROOT / "artifacts" / "models"

FIELD_MEANINGS = {
    "description": "general description, identity, overview and basic facts",
    "habitat": "habitat, living environment and the kind of place where it lives",
    "behavior": "behavior, habits, movement, calls and daily activities",
    "diet": "diet, food and what the bird eats",
    "distribution": "geographic distribution, range and parts of the world where it occurs",
    "conservation": "conservation status, threats, population decline and extinction risk",
}


def _load_model(model_name: str):
    from sentence_transformers import SentenceTransformer

    direct_path = Path(model_name)
    if direct_path.exists():
        return SentenceTransformer(str(direct_path), device="cpu")
    repository_dir = DEFAULT_MODEL_CACHE_PATH / f"models--{model_name.replace('/', '--')}"
    ref_file = repository_dir / "refs" / "main"
    if not ref_file.exists():
        raise FileNotFoundError(
            f"model is not downloaded: {model_name}. Download it once before building the semantic index."
        )
    revision = ref_file.read_text(encoding="utf-8").strip()
    snapshot = repository_dir / "snapshots" / revision
    if not snapshot.exists():
        raise FileNotFoundError(f"model cache is incomplete: {snapshot}")
    # Loading the resolved local directory avoids a network check on every run.
    return SentenceTransformer(str(snapshot), device="cpu")


def download_semantic_model(model_name: str = DEFAULT_MODEL_NAME):
    """Download the model once; normal searches can then stay fully local."""
    from sentence_transformers import SentenceTransformer

    DEFAULT_MODEL_CACHE_PATH.mkdir(parents=True, exist_ok=True)
    return SentenceTransformer(model_name, cache_folder=str(DEFAULT_MODEL_CACHE_PATH), device="cpu")


def semantic_document(chunk: BirdChunk) -> str:
    meaning = FIELD_MEANINGS.get(chunk.field, chunk.field)
    return (
        f"Bird: {chunk.name}. Scientific name: {chunk.scientific_name}. "
        f"Information type: {meaning}. Evidence: {chunk.text}"
    )


class SemanticRetriever:
    """Uses a multilingual model plus FAISS, with the same search interface as TF-IDF."""

    def __init__(self, chunks: list[BirdChunk], model_name: str, model, index):
        if not chunks:
            raise ValueError("cannot build an index with zero chunks")
        self.chunks = chunks
        self.model_name = model_name
        self.model = model
        self.index = index

    @classmethod
    def build(
        cls,
        chunks: list[BirdChunk],
        *,
        model_name: str = DEFAULT_MODEL_NAME,
        model=None,
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> "SemanticRetriever":
        encoder = model or _load_model(model_name)
        texts = [semantic_document(chunk) for chunk in chunks]
        vectors = encoder.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        vectors = np.asarray(vectors, dtype="float32")
        # Import after the text model on macOS; reversing the order can make the
        # two native libraries conflict and terminate Python.
        import faiss

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(chunks, model_name, encoder, index)

    def search(self, query: str, top_k: int = 5, min_score: float = -1.0) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        query_vector = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        query_vector = np.asarray(query_vector, dtype="float32")
        # A sentence model is good at meaning but can underweight an exact bird
        # name. When the question clearly names one species, keep that species
        # as a hard boundary and use meaning only to rank its evidence fields.
        lowered = query.casefold()
        named_species = {
            chunk.scientific_name
            for chunk in self.chunks
            if chunk.name.casefold() in lowered or chunk.scientific_name.casefold() in lowered
        }
        target_species = next(iter(named_species)) if len(named_species) == 1 else None
        count = len(self.chunks) if target_species else min(top_k, len(self.chunks))
        scores, positions = self.index.search(query_vector, count)
        results = [
            SearchResult(float(score), self.chunks[int(position)])
            for score, position in zip(scores[0], positions[0])
            if position >= 0 and score >= min_score
        ]
        if target_species:
            results = [
                result for result in results
                if result.chunk.scientific_name == target_species
            ]
        return results[:top_k]

    def save(self, path: Path | str = DEFAULT_SEMANTIC_INDEX_PATH) -> Path:
        import faiss

        destination = Path(path)
        destination.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(destination / "index.faiss"))
        (destination / "metadata.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "model_name": self.model_name,
                    "chunks": [chunk.to_dict() for chunk in self.chunks],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return destination

    @classmethod
    def load(cls, path: Path | str = DEFAULT_SEMANTIC_INDEX_PATH, *, model=None) -> "SemanticRetriever":
        source = Path(path)
        metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("version") != 1:
            raise ValueError("unsupported semantic index version")
        chunks = [
            BirdChunk(
                chunk_id=item["chunk_id"],
                name=item["name"],
                scientific_name=item["scientific_name"],
                field=item["field"],
                text=item["text"],
                sources=tuple(item["sources"]),
                source_urls=tuple(item.get("source_urls", [])),
                extraction_method=item.get("extraction_method", "unknown"),
                review_required=bool(item.get("review_required", False)),
            )
            for item in metadata["chunks"]
        ]
        model_name = metadata["model_name"]
        encoder = model or _load_model(model_name)
        import faiss

        index = faiss.read_index(str(source / "index.faiss"))
        if index.ntotal != len(chunks):
            raise ValueError("semantic index and chunk metadata have different sizes")
        return cls(chunks, model_name, encoder, index)


def build_default_semantic_index(
    path: Path | str = DEFAULT_SEMANTIC_INDEX_PATH,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
) -> tuple[SemanticRetriever, Path]:
    from .retrieval import build_chunks, load_records

    retriever = SemanticRetriever.build(build_chunks(load_records()), model_name=model_name)
    return retriever, retriever.save(path)
