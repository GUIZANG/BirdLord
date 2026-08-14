"""The first working BirdLord retrieval baseline.

This module intentionally does not call a large language model.  Its job is to
answer the question that comes before generation: "did we find the right source
material?"  Keeping retrieval separate makes later RAG experiments measurable.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "birds_clean.json"
DEFAULT_INDEX_PATH = PROJECT_ROOT / "artifacts" / "retrieval_index.joblib"

CONTENT_FIELDS = (
    "description",
    "habitat",
    "behavior",
    "diet",
    "distribution",
    "conservation",
)

# Simple bilingual intent expansion.  It is deliberately visible and
# deterministic: an intern can explain exactly why a Chinese query can find an
# English field name.  A later semantic-retrieval experiment can replace it.
QUERY_EXPANSIONS = {
    "分布": "distribution range occurs found region",
    "哪里": "distribution range where",
    "栖息地": "habitat inhabits forest wetland",
    "生活环境": "habitat environment",
    "吃什么": "diet food feeds prey",
    "食性": "diet food feeds prey",
    "行为": "behavior behaviour social migration",
    "习性": "behavior behaviour",
    "保护": "conservation threatened endangered status",
    "濒危": "conservation threatened endangered status",
    "介绍": "description overview",
    "是什么": "description overview",
}


@dataclass(frozen=True)
class BirdChunk:
    """One independently retrievable piece of evidence plus its provenance."""

    chunk_id: str
    name: str
    scientific_name: str
    field: str
    text: str
    sources: tuple[str, ...]
    source_urls: tuple[str, ...] = ()
    extraction_method: str = "unknown"
    review_required: bool = False

    @property
    def searchable_text(self) -> str:
        # Names and field labels are part of the index, so a specific species or
        # information type can be retrieved without changing the evidence text.
        return (
            f"{self.name} {self.scientific_name} {self.field} "
            f"{self.name} {self.scientific_name} {self.text}"
        )

    def to_dict(self) -> dict:
        data = asdict(self)
        data["sources"] = list(self.sources)
        return data


@dataclass(frozen=True)
class SearchResult:
    score: float
    chunk: BirdChunk

    def to_dict(self) -> dict:
        return {"score": round(self.score, 4), **self.chunk.to_dict()}


def load_records(path: Path | str = DEFAULT_DATA_PATH) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("bird data must be a JSON list")
    return data


def _split_description(text: str, max_chars: int = 700) -> list[str]:
    """Split long descriptions on sentence boundaries, not arbitrary bytes."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + 1 + len(sentence) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def build_chunks(records: Iterable[dict], max_description_chars: int = 700) -> list[BirdChunk]:
    """Turn structured species records into field-aware evidence chunks."""
    chunks: list[BirdChunk] = []
    for record in records:
        name = str(record.get("name") or "").strip()
        scientific_name = str(record.get("scientific_name") or "").strip()
        if not scientific_name:
            continue
        record_sources = tuple(str(x) for x in (record.get("source") or []) if x)
        provenance = record.get("provenance") or {}
        quality = record.get("quality") or {}
        quality_warnings = [str(item) for item in (quality.get("warnings") or [])]
        species_key = re.sub(r"[^a-z0-9]+", "-", scientific_name.lower()).strip("-")

        for field in CONTENT_FIELDS:
            text = str(record.get(field) or "").strip()
            if not text:
                continue
            field_sources = provenance.get(field) or []
            sources = tuple(
                str(item.get("provider")) for item in field_sources
                if isinstance(item, dict) and item.get("provider")
            ) or record_sources
            source_urls = tuple(
                str(item.get("url")) for item in field_sources
                if isinstance(item, dict) and item.get("url")
            )
            extraction_method = next(
                (str(item.get("method")) for item in field_sources if isinstance(item, dict) and item.get("method")),
                "unknown",
            )
            field_review_required = (
                extraction_method == "keyword_extraction"
                or any(
                    warning.startswith("duplicate_text:") and field in warning.split(":")[1:]
                    for warning in quality_warnings
                )
                or (field == "description" and any(
                    warning in ("short_description", "truncated_description")
                    for warning in quality_warnings
                ))
                or (field == "diet" and "diet_may_describe_location" in quality_warnings)
            )
            parts = _split_description(text, max_description_chars) if field == "description" else [text]
            for part_number, part in enumerate(parts, start=1):
                chunks.append(
                    BirdChunk(
                        chunk_id=f"{species_key}:{field}:{part_number}",
                        name=name or scientific_name,
                        scientific_name=scientific_name,
                        field=field,
                        text=part,
                        sources=sources,
                        source_urls=source_urls,
                        extraction_method=extraction_method,
                        review_required=field_review_required,
                    )
                )
    return chunks


def expand_query(query: str) -> str:
    additions = [words for trigger, words in QUERY_EXPANSIONS.items() if trigger in query]
    return " ".join([query, *additions]).strip()


class BirdRetriever:
    """A local TF-IDF baseline with a stable interface for later FAISS work."""

    def __init__(self, chunks: list[BirdChunk], vectorizer=None, matrix=None):
        if not chunks:
            raise ValueError("cannot build an index with zero chunks")
        self.chunks = chunks
        self.vectorizer = vectorizer or FeatureUnion(
            [
                ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
                # Character n-grams help scientific names and small spelling differences.
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)),
            ]
        )
        self.matrix = matrix

    @classmethod
    def build(cls, chunks: list[BirdChunk]) -> "BirdRetriever":
        retriever = cls(chunks)
        # FeatureUnion passes the same input to two vectorizers.  A generator
        # would be exhausted after the first one, so this must be a reusable list.
        documents = [chunk.searchable_text for chunk in chunks]
        retriever.matrix = normalize(retriever.vectorizer.fit_transform(documents))
        return retriever

    def search(self, query: str, top_k: int = 5, min_score: float = 0.01) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        query_vector = normalize(self.vectorizer.transform([expand_query(query)]))
        # The combined word + character vector is L2-normalised, so dot product
        # is cosine similarity and remains in the explainable 0..1 range.
        scores = (self.matrix @ query_vector.T).toarray().ravel()
        best = np.argsort(scores)[::-1][:top_k]
        return [
            SearchResult(score=float(scores[index]), chunk=self.chunks[int(index)])
            for index in best
            if scores[index] >= min_score
        ]

    def save(self, path: Path | str = DEFAULT_INDEX_PATH) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "version": 4,
                "chunks": [chunk.to_dict() for chunk in self.chunks],
                "vectorizer": self.vectorizer,
                "matrix": self.matrix,
            },
            destination,
        )
        return destination

    @classmethod
    def load(cls, path: Path | str = DEFAULT_INDEX_PATH) -> "BirdRetriever":
        payload = joblib.load(Path(path))
        if payload.get("version") != 4:
            raise ValueError("unsupported retrieval index version")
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
            for item in payload["chunks"]
        ]
        matrix = payload["matrix"]
        if not sparse.issparse(matrix):
            raise ValueError("retrieval index matrix is invalid")
        return cls(chunks, vectorizer=payload["vectorizer"], matrix=matrix)


def build_default_index(path: Path | str = DEFAULT_INDEX_PATH) -> tuple[BirdRetriever, Path]:
    retriever = BirdRetriever.build(build_chunks(load_records()))
    return retriever, retriever.save(path)
