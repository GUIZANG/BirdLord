"""Compare keyword search and meaning-based search on reworded questions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from birdlord.retrieval import DEFAULT_INDEX_PATH, BirdRetriever, build_default_index
from birdlord.context import ContextBuilder
from birdlord.semantic import DEFAULT_SEMANTIC_INDEX_PATH, SemanticRetriever, build_default_semantic_index


CASES_PATH = Path(__file__).with_name("semantic_cases.json")


def matches(result, case: dict) -> bool:
    return bool(
        result
        and result.chunk.scientific_name == case["expected_scientific_name"]
        and result.chunk.field == case["expected_field"]
    )


def main() -> int:
    keyword = BirdRetriever.load(DEFAULT_INDEX_PATH) if DEFAULT_INDEX_PATH.exists() else build_default_index()[0]
    semantic = (
        SemanticRetriever.load(DEFAULT_SEMANTIC_INDEX_PATH)
        if (DEFAULT_SEMANTIC_INDEX_PATH / "index.faiss").exists()
        else build_default_semantic_index()[0]
    )
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    keyword_top1 = semantic_top1 = semantic_top3 = context_top1 = 0
    context_builder = ContextBuilder(semantic)
    for case in cases:
        keyword_results = keyword.search(case["query"], top_k=1)
        semantic_results = semantic.search(case["query"], top_k=3)
        keyword_ok = bool(keyword_results and matches(keyword_results[0], case))
        semantic_first_ok = bool(semantic_results and matches(semantic_results[0], case))
        semantic_three_ok = any(matches(result, case) for result in semantic_results)
        bundle = context_builder.build(case["query"], max_chunks=3)
        context_ok = bool(
            bundle.selected
            and bundle.selected[0].chunk.scientific_name == case["expected_scientific_name"]
            and bundle.selected[0].chunk.field == case["expected_field"]
        )
        keyword_top1 += int(keyword_ok)
        semantic_top1 += int(semantic_first_ok)
        semantic_top3 += int(semantic_three_ok)
        context_top1 += int(context_ok)
        print(
            f"[{'PASS' if semantic_three_ok else 'FAIL'}] {case['query']}\n"
            f"       keyword_first={'correct' if keyword_ok else 'wrong'} | "
            f"meaning_first={'correct' if semantic_first_ok else 'wrong'} | "
            f"meaning_top3={'found' if semantic_three_ok else 'missing'} | "
            f"final_context={'correct' if context_ok else 'wrong'}"
        )
    total = len(cases)
    print(f"\nKeyword first-result accuracy: {keyword_top1}/{total} = {keyword_top1 / total:.0%}")
    print(f"Meaning first-result accuracy: {semantic_top1}/{total} = {semantic_top1 / total:.0%}")
    print(f"Meaning found in top 3:        {semantic_top3}/{total} = {semantic_top3 / total:.0%}")
    print(f"Final Context first result:    {context_top1}/{total} = {context_top1 / total:.0%}")
    return 0 if semantic_top3 == total and context_top1 == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
