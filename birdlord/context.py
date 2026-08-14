"""Choose the small set of evidence that a later answer model is allowed to see."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .retrieval import BirdChunk, BirdRetriever, SearchResult


DEFAULT_CONTEXT_LOG_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "context_runs.jsonl"
DEFAULT_ALIASES_PATH = Path(__file__).resolve().parent.parent / "data" / "species_aliases.json"

FIELD_PATTERNS: dict[str, tuple[str, ...]] = {
    "distribution": (
        r"分布", r"哪里有", r"哪些国家", r"哪些地区", r"distribution", r"distributed",
        r"哪些地方", r"哪里能.*(?:看到|发现)", r"geographic range", r"regions?",
        r"parts? of the world", r"where (?:is|are).*(?:found|occur)",
        r"where might .* (?:be seen|be encountered)",
    ),
    "habitat": (
        r"栖息地", r"生活环境", r"怎样的环境", r"什么样的地方", r"生境", r"habitat",
        r"kind of environment", r"call home", r"where does .* live", r"where do .* live",
    ),
    "diet": (
        r"吃什么", r"哪些东西为食", r"菜单", r"食性", r"食物", r"diet", r"foods?",
        r"menu", r"what does .* eat", r"what do .* eat", r"feeds? on", r"consume",
    ),
    "behavior": (
        r"行为", r"习性", r"活动特点", r"behavior", r"behaviour", r"activities",
        r"habits", r"migration", r"migrate",
    ),
    "conservation": (
        r"保护情况", r"保护状态", r"濒危", r"威胁", r"生存压力", r"危险", r"conservation",
        r"dangers?", r"at risk", r"endangered", r"threatened", r"iucn", r"status",
    ),
    "description": (r"介绍", r"是什么", r"基本信息", r"describe", r"description", r"what is"),
}


def prepare_evidence_text(text: str) -> str | None:
    """Remove a visibly cut-off tail, or reject text that cannot be repaired safely."""
    cleaned = text.strip()
    if not re.search(r"(?:\.\.\.|…)\s*$", cleaned):
        return cleaned
    # Keep a complete fact before a trailing unfinished conjunction. We only
    # remove words after a comma, so we do not invent the missing continuation.
    repaired = re.sub(
        r",\s*(?:but|however)\b.*(?:\.\.\.|…)\s*$",
        ".",
        cleaned,
        flags=re.IGNORECASE,
    )
    if repaired != cleaned and len(repaired) >= 10:
        return repaired
    return None


@dataclass(frozen=True)
class SpeciesMatch:
    name: str
    scientific_name: str
    matched_alias: str
    method: str
    similarity: float


@dataclass(frozen=True)
class QueryAnalysis:
    species_name: str | None
    scientific_name: str | None
    field: str | None
    species_matches: tuple[SpeciesMatch, ...] = ()


@dataclass(frozen=True)
class ContextItem:
    rank: int
    score: float
    chunk: BirdChunk
    text_for_context: str

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "score": round(self.score, 4),
            **self.chunk.to_dict(),
            "text_for_context": self.text_for_context,
        }


@dataclass(frozen=True)
class ContextBundle:
    query: str
    analysis: QueryAnalysis
    retrieved_count: int
    filtered_count: int
    selected: tuple[ContextItem, ...]
    warnings: tuple[str, ...]
    context_text: str

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "analysis": asdict(self.analysis),
            "retrieved_count": self.retrieved_count,
            "filtered_count": self.filtered_count,
            "selected": [item.to_dict() for item in self.selected],
            "warnings": list(self.warnings),
            "context_text": self.context_text,
        }


class ContextBuilder:
    """Identify the user's target, then filter and pack retrieved evidence."""

    def __init__(self, retriever: BirdRetriever, aliases_path: Path | str = DEFAULT_ALIASES_PATH):
        self.retriever = retriever
        aliases: dict[str, tuple[str, str, str]] = {}
        species_by_scientific: dict[str, str] = {}
        for chunk in retriever.chunks:
            species_by_scientific[chunk.scientific_name] = chunk.name
            aliases[chunk.name.casefold()] = (chunk.name, chunk.scientific_name, "exact")
            aliases[chunk.scientific_name.casefold()] = (chunk.name, chunk.scientific_name, "exact")
        alias_file = Path(aliases_path)
        if alias_file.exists():
            for record in json.loads(alias_file.read_text(encoding="utf-8")):
                scientific_name = record.get("scientific_name", "")
                name = species_by_scientific.get(scientific_name)
                if not name:
                    continue
                for alias in record.get("aliases", []):
                    if alias:
                        aliases[str(alias).casefold()] = (name, scientific_name, "curated_alias")
        # Longest first prevents a short name from winning inside a longer one.
        self.species_aliases = sorted(aliases.items(), key=lambda item: len(item[0]), reverse=True)

    def analyse_query(self, query: str) -> QueryAnalysis:
        lowered = re.sub(r"\s+", " ", query).strip().casefold()
        matches: list[SpeciesMatch] = []
        seen_species: set[str] = set()
        for alias, species in self.species_aliases:
            if alias and alias in lowered:
                name, scientific_name, method = species
                if scientific_name in seen_species:
                    continue
                seen_species.add(scientific_name)
                matches.append(SpeciesMatch(name, scientific_name, alias, method, 1.0))

        # If no exact name is present, compare similarly sized groups of English
        # words. This handles small spelling mistakes without guessing on short,
        # unrelated text.
        if not matches:
            fuzzy = self._find_fuzzy_species(lowered)
            if fuzzy:
                matches.append(fuzzy)

        target_field = None
        for field, patterns in FIELD_PATTERNS.items():
            if any(re.search(pattern, lowered, re.IGNORECASE) for pattern in patterns):
                target_field = field
                break
        primary = matches[0] if len(matches) == 1 else None
        return QueryAnalysis(
            primary.name if primary else None,
            primary.scientific_name if primary else None,
            target_field,
            tuple(matches),
        )

    def _find_fuzzy_species(self, lowered_query: str) -> SpeciesMatch | None:
        query_words = re.findall(r"[a-z]+", lowered_query)
        candidates: list[SpeciesMatch] = []
        for alias, species in self.species_aliases:
            if not re.fullmatch(r"[a-z ]+", alias) or len(alias) < 6:
                continue
            alias_words = alias.split()
            if len(query_words) < len(alias_words):
                continue
            best = 0.0
            for start in range(len(query_words) - len(alias_words) + 1):
                window = " ".join(query_words[start : start + len(alias_words)])
                best = max(best, SequenceMatcher(None, alias, window).ratio())
            if best >= 0.86:
                name, scientific_name, _ = species
                candidates.append(SpeciesMatch(name, scientific_name, alias, "fuzzy", best))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item.similarity, reverse=True)
        if len(candidates) > 1 and candidates[0].similarity - candidates[1].similarity < 0.03:
            return None
        return candidates[0]

    def build(
        self,
        query: str,
        *,
        max_chunks: int = 5,
        max_chars: int = 3000,
        candidate_k: int = 50,
    ) -> ContextBundle:
        if max_chunks < 1 or max_chars < 200:
            raise ValueError("max_chunks must be positive and max_chars must be at least 200")
        analysis = self.analyse_query(query)
        # For a named species, search the full small index so a low-scoring but
        # correct field cannot disappear before filtering. This dataset is only
        # 1,235 chunks; a larger production index would use a metadata filter.
        requested_k = len(self.retriever.chunks) if analysis.scientific_name else candidate_k
        retrieved = self.retriever.search(query, top_k=requested_k)
        candidates = retrieved
        warnings: list[str] = []

        if len(analysis.species_matches) > 1:
            return ContextBundle(
                query, analysis, len(retrieved), 0, (), ("multiple_species_detected",), ""
            )
        if not analysis.scientific_name:
            return ContextBundle(
                query, analysis, len(retrieved), 0, (), ("target_species_not_identified",), ""
            )
        if analysis.species_matches and analysis.species_matches[0].method == "fuzzy":
            warnings.append("species_name_fuzzy_matched")

        if analysis.scientific_name:
            candidates = [
                result for result in candidates
                if result.chunk.scientific_name == analysis.scientific_name
            ]
            if not candidates:
                warnings.append("target_species_has_no_retrievable_evidence")

        # A cut-off source sentence can make the model produce a cut-off or
        # misleading answer. Keep only snippets whose useful part can be
        # separated without inventing missing words.
        candidates = [
            result for result in candidates
            if prepare_evidence_text(result.chunk.text) is not None
        ]

        if analysis.field:
            field_matches = [result for result in candidates if result.chunk.field == analysis.field]
            if field_matches:
                candidates = field_matches
            else:
                candidates = []
                warnings.append("target_field_has_no_evidence")

        # Remove repeated text for the same species while preserving score order.
        unique: list[SearchResult] = []
        seen: set[tuple[str, str]] = set()
        for result in candidates:
            key = (result.chunk.scientific_name, re.sub(r"\s+", " ", result.chunk.text).strip().casefold())
            if key in seen:
                continue
            seen.add(key)
            unique.append(result)

        selected: list[ContextItem] = []
        blocks: list[str] = []
        for result in unique:
            if len(selected) >= max_chunks:
                break
            text = prepare_evidence_text(result.chunk.text)
            if text is None:
                continue
            item = ContextItem(len(selected) + 1, result.score, result.chunk, text)
            block = self._format_item(item)
            remaining = max_chars - sum(len(existing) + 2 for existing in blocks)
            if len(block) > remaining:
                if selected:
                    continue
                # Always allow one useful item, but mark that its text was cut.
                overhead = len(block) - len(text)
                allowed_text = max(40, remaining - overhead - len("… [truncated]"))
                text = text[:allowed_text].rstrip() + "… [truncated]"
                item = ContextItem(1, result.score, result.chunk, text)
                block = self._format_item(item)
                if len(block) > remaining:
                    block = block[: max(0, remaining - len("… [truncated]"))].rstrip() + "… [truncated]"
            selected.append(item)
            blocks.append(block)

        if not selected and not warnings:
            warnings.append("no_evidence_selected")
        if any(item.chunk.review_required for item in selected):
            warnings.append("selected_evidence_requires_human_review")

        return ContextBundle(
            query=query,
            analysis=analysis,
            retrieved_count=len(retrieved),
            filtered_count=len(unique),
            selected=tuple(selected),
            warnings=tuple(warnings),
            context_text="\n\n".join(blocks)[:max_chars],
        )

    @staticmethod
    def _format_item(item: ContextItem) -> str:
        chunk = item.chunk
        source_url = chunk.source_urls[0] if chunk.source_urls else "unknown"
        return (
            f"[E{item.rank}]\n"
            f"Species: {chunk.name} ({chunk.scientific_name})\n"
            f"Field: {chunk.field}\n"
            f"Source: {', '.join(chunk.sources) or 'unknown'}\n"
            f"Source URL: {source_url}\n"
            f"Collection method: {chunk.extraction_method}\n"
            f"Human review required: {'yes' if chunk.review_required else 'no'}\n"
            f"Evidence: {item.text_for_context}"
        )


def append_context_log(bundle: ContextBundle, path: Path | str = DEFAULT_CONTEXT_LOG_PATH) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        **bundle.to_dict(),
    }
    with destination.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return destination
