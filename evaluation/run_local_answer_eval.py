"""Run fixed answer-quality checks against the locally deployed Ollama model."""

from __future__ import annotations

import argparse
import json
import sys
import time
import re
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from birdlord.context import ContextBuilder
from birdlord.prompting import (
    DEFAULT_LOCAL_ANSWER_MODEL,
    GroundedAnswerService,
    OllamaAnswerClient,
    add_required_review_warning,
    build_prompt,
    validate_answer,
)
from birdlord.semantic import DEFAULT_SEMANTIC_INDEX_PATH, SemanticRetriever


CASES_PATH = Path(__file__).with_name("local_answer_cases.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the local BirdLord answer model")
    parser.add_argument("--model", default=DEFAULT_LOCAL_ANSWER_MODEL)
    parser.add_argument("--case", action="append", help="run only this named case; repeatable")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not (DEFAULT_SEMANTIC_INDEX_PATH / "index.faiss").exists():
        print("Semantic index is missing. Run: uv run python main.py semantic-index")
        return 2
    builder = ContextBuilder(SemanticRetriever.load(DEFAULT_SEMANTIC_INDEX_PATH))
    client = OllamaAnswerClient()
    service = GroundedAnswerService(client, model=args.model)
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if args.case:
        selected_names = set(args.case)
        cases = [case for case in cases if case["name"] in selected_names]
        missing_names = selected_names - {case["name"] for case in cases}
        if missing_names:
            print(f"Unknown case names: {', '.join(sorted(missing_names))}")
            return 2
    passed = 0
    category_counts: Counter[str] = Counter()
    category_passed: Counter[str] = Counter()
    started = time.perf_counter()
    for case in cases:
        bundle = builder.build(case["query"])
        case_started = time.perf_counter()
        try:
            if bundle.selected:
                prompt = build_prompt(bundle)
                answer = client.generate(
                    instructions=prompt.instructions,
                    input_text=prompt.input_text,
                    model=args.model,
                )
                answer = add_required_review_warning(answer, bundle)
                check = validate_answer(answer, bundle)
                status = "answered" if check.valid else "blocked"
                validation_errors = check.errors
            else:
                result = service.answer(bundle)
                answer = result.answer
                status = result.status
                validation_errors = result.validation_errors
            error = ""
        except Exception as exc:
            answer = ""
            status = "request_failed"
            validation_errors = ()
            error = f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - case_started
        if error:
            ok = False
            answer = error
        else:
            lowered = answer.casefold()
            groups_ok = all(
                any(option.casefold() in lowered for option in group)
                for group in case["required_any_groups"]
            )
            expects_chinese = bool(re.search(r"[\u4e00-\u9fff]", case["query"]))
            language_ok = bool(re.search(r"[\u4e00-\u9fff]", answer)) if expects_chinese else not bool(
                re.search(r"[\u4e00-\u9fff]", answer)
            )
            ok = status == case["expected_status"] and groups_ok and language_ok
        category = case["category"]
        category_counts[category] += 1
        category_passed[category] += int(ok)
        passed += int(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {case['name']} ({elapsed:.1f}s)")
        print(f"       status={status} errors={list(validation_errors)} answer={answer}")
    total_elapsed = time.perf_counter() - started
    print("\nBy category:")
    for category in category_counts:
        print(f"  {category:<22} {category_passed[category]}/{category_counts[category]}")
    print(f"\nLocal model answer checks: {passed}/{len(cases)} in {total_elapsed:.1f}s")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
