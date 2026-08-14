"""Run the small, transparent retrieval test set."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from birdlord.retrieval import DEFAULT_INDEX_PATH, BirdRetriever, build_default_index


CASES_PATH = Path(__file__).with_name("retrieval_cases.json")


def main() -> int:
    if DEFAULT_INDEX_PATH.exists():
        retriever = BirdRetriever.load(DEFAULT_INDEX_PATH)
    else:
        retriever, _ = build_default_index()
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    top1_passed = 0
    top3_passed = 0
    for case in cases:
        results = retriever.search(case["query"], top_k=3)
        expected = lambda result: (
            result.chunk.scientific_name == case["expected_scientific_name"]
            and result.chunk.field == case["expected_field"]
        )
        top1_matched = bool(results and expected(results[0]))
        top3_matched = any(expected(result) for result in results)
        top1_passed += int(top1_matched)
        top3_passed += int(top3_matched)
        mark = "PASS" if top3_matched else "FAIL"
        summary = ", ".join(
            f"{r.chunk.scientific_name}/{r.chunk.field}" for r in results
        )
        print(f"[{mark}] {case['query']}\n       top3: {summary}")
    total = len(cases)
    top1_rate = top1_passed / total if total else 0.0
    top3_rate = top3_passed / total if total else 0.0
    print(f"\nStrict accuracy@1: {top1_passed}/{total} = {top1_rate:.0%}")
    print(f"Recall@3:          {top3_passed}/{total} = {top3_rate:.0%}")
    return 0 if top3_passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
