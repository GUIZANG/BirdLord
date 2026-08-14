"""Check deterministic answer safety rules without spending API credits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from birdlord.context import ContextBuilder
from birdlord.prompting import GroundedAnswerService
from birdlord.semantic import DEFAULT_SEMANTIC_INDEX_PATH, SemanticRetriever


CASES_PATH = Path(__file__).with_name("prompt_cases.json")


class SimulatedClient:
    def __init__(self, answer: str):
        self.answer = answer
        self.calls = 0

    def generate(self, **kwargs) -> str:
        self.calls += 1
        return self.answer


def main() -> int:
    if not (DEFAULT_SEMANTIC_INDEX_PATH / "index.faiss").exists():
        print("Semantic index is missing. Run: uv run python main.py semantic-index")
        return 2
    builder = ContextBuilder(SemanticRetriever.load(DEFAULT_SEMANTIC_INDEX_PATH))
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    passed = 0
    for case in cases:
        bundle = builder.build(case["query"])
        client = SimulatedClient(case["simulated_answer"])
        result = GroundedAnswerService(client).answer(bundle)
        expected_error = case.get("expected_error")
        ok = result.status == case["expected_status"] and (
            not expected_error or expected_error in result.validation_errors
        )
        if result.status == "insufficient_evidence":
            ok = ok and client.calls == 0
        passed += int(ok)
        print(
            f"[{'PASS' if ok else 'FAIL'}] {case['name']}: "
            f"expected={case['expected_status']} actual={result.status} "
            f"errors={list(result.validation_errors)} calls={client.calls}"
        )
    print(f"\nPrompt safety checks: {passed}/{len(cases)}")
    print("These checks use simulated model outputs; they do not measure a live model's answer quality.")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
