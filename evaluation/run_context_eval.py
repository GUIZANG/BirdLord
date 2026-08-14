"""Run 30 normal and difficult questions against context selection."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from birdlord.context import ContextBuilder
from birdlord.retrieval import DEFAULT_INDEX_PATH, BirdRetriever, build_default_index


CASES_PATH = Path(__file__).with_name("context_cases.json")


def main() -> int:
    retriever = BirdRetriever.load(DEFAULT_INDEX_PATH) if DEFAULT_INDEX_PATH.exists() else build_default_index()[0]
    builder = ContextBuilder(retriever)
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    category_results: Counter[str] = Counter()
    category_totals: Counter[str] = Counter()
    passed = 0

    for case in cases:
        bundle = builder.build(case["query"])
        if case["expected_action"] == "select":
            correct_item = bool(
                bundle.selected
                and bundle.selected[0].chunk.scientific_name == case["expected_scientific_name"]
                and bundle.selected[0].chunk.field == case["expected_field"]
            )
            correct_warning = not case.get("expected_warning") or case["expected_warning"] in bundle.warnings
            ok = correct_item and correct_warning
        else:
            ok = not bundle.selected and case["expected_warning"] in bundle.warnings

        passed += int(ok)
        category_totals[case["category"]] += 1
        category_results[case["category"]] += int(ok)
        print(
            f"[{'PASS' if ok else 'FAIL'}] [{case['category']}] {case['query']}\n"
            f"       analysis={bundle.analysis} warnings={list(bundle.warnings)}"
        )

    print("\nBy category:")
    for category in category_totals:
        print(f"  {category:18s} {category_results[category]}/{category_totals[category]}")
    print(f"\nOverall: {passed}/{len(cases)} = {passed / len(cases):.0%}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
