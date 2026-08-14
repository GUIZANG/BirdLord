"""Command-line entry point for the first BirdLord retrieval milestone."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from birdlord.retrieval import DEFAULT_INDEX_PATH, BirdRetriever, build_default_index
from birdlord.context import ContextBuilder, append_context_log
from birdlord.semantic import (
    DEFAULT_MODEL_NAME,
    DEFAULT_SEMANTIC_INDEX_PATH,
    SemanticRetriever,
    build_default_semantic_index,
    download_semantic_model,
)
from birdlord.prompting import (
    DEFAULT_ANSWER_MODEL,
    DEFAULT_LOCAL_ANSWER_MODEL,
    GroundedAnswerService,
    OllamaAnswerClient,
    OpenAIChatAnswerClient,
    append_answer_log,
    build_prompt,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BirdLord bird-knowledge retrieval")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="build the local retrieval index")
    index_parser.add_argument("--output", type=Path, default=DEFAULT_INDEX_PATH)

    search_parser = subparsers.add_parser("search", help="search the bird knowledge base")
    search_parser.add_argument("query", help="question or search terms")
    search_parser.add_argument("--top-k", type=int, default=5)
    search_parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    search_parser.add_argument("--json", action="store_true", help="machine-readable output")

    context_parser = subparsers.add_parser("context", help="select evidence for a later answer model")
    context_parser.add_argument("query", help="user question")
    context_parser.add_argument("--max-chunks", type=int, default=5)
    context_parser.add_argument("--max-chars", type=int, default=3000)
    context_parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    context_parser.add_argument(
        "--search-mode", choices=("keyword", "meaning"), default="keyword",
        help="keyword=match words; meaning=match sentence meaning",
    )
    context_parser.add_argument(
        "--semantic-index", type=Path, default=DEFAULT_SEMANTIC_INDEX_PATH,
        help="meaning-based index directory",
    )
    context_parser.add_argument("--json", action="store_true", help="machine-readable output")
    context_parser.add_argument("--no-log", action="store_true", help="do not append this run to the local log")

    semantic_index_parser = subparsers.add_parser("semantic-index", help="build the meaning-based FAISS index")
    semantic_index_parser.add_argument("--output", type=Path, default=DEFAULT_SEMANTIC_INDEX_PATH)
    semantic_index_parser.add_argument("--model", default=DEFAULT_MODEL_NAME)

    model_parser = subparsers.add_parser(
        "semantic-model-download", help="download the meaning model once"
    )
    model_parser.add_argument("--model", default=DEFAULT_MODEL_NAME)

    semantic_search_parser = subparsers.add_parser("semantic-search", help="search by sentence meaning")
    semantic_search_parser.add_argument("query", help="question or differently worded request")
    semantic_search_parser.add_argument("--top-k", type=int, default=5)
    semantic_search_parser.add_argument("--index", type=Path, default=DEFAULT_SEMANTIC_INDEX_PATH)
    semantic_search_parser.add_argument("--json", action="store_true", help="machine-readable output")

    answer_parser = subparsers.add_parser("answer", help="answer only from selected evidence")
    answer_parser.add_argument("query", help="user question")
    answer_parser.add_argument("--max-chunks", type=int, default=5)
    answer_parser.add_argument("--max-chars", type=int, default=3000)
    answer_parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    answer_parser.add_argument(
        "--search-mode", choices=("keyword", "meaning"), default="meaning"
    )
    answer_parser.add_argument("--semantic-index", type=Path, default=DEFAULT_SEMANTIC_INDEX_PATH)
    answer_parser.add_argument(
        "--provider", choices=("ollama", "openai"), default="ollama",
        help="ollama=local model; openai=remote API",
    )
    answer_parser.add_argument(
        "--model", default=None,
        help="defaults to qwen3:8b for Ollama or a pinned OpenAI model",
    )
    answer_parser.add_argument("--dry-run", action="store_true", help="show the prompt without calling a model")
    answer_parser.add_argument("--json", action="store_true", help="machine-readable output")
    answer_parser.add_argument("--no-log", action="store_true", help="do not save this answer run")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "index":
        retriever, path = build_default_index(args.output)
        print(f"Index built: {len(retriever.chunks)} chunks -> {path}")
        return 0

    if args.command == "semantic-index":
        retriever, path = build_default_semantic_index(args.output, model_name=args.model)
        print(f"Semantic index built: {len(retriever.chunks)} chunks -> {path}")
        return 0

    if args.command == "semantic-model-download":
        model = download_semantic_model(args.model)
        print(f"Semantic model downloaded: {args.model} ({model.get_sentence_embedding_dimension()} numbers)")
        return 0

    if args.command == "semantic-search":
        if not (args.index / "index.faiss").exists():
            print(f"Semantic index not found; building it first at {args.index}")
            build_default_semantic_index(args.index)
        results = SemanticRetriever.load(args.index).search(args.query, top_k=args.top_k)
        if args.json:
            print(json.dumps([result.to_dict() for result in results], ensure_ascii=False, indent=2))
        else:
            for rank, result in enumerate(results, start=1):
                chunk = result.chunk
                print(f"\n[{rank}] score={result.score:.3f} | {chunk.name} ({chunk.scientific_name})")
                print(f"field={chunk.field} | sources={', '.join(chunk.sources) or 'unknown'}")
                print(chunk.text)
        return 0

    if args.command in ("context", "answer") and args.search_mode == "meaning":
        if not (args.semantic_index / "index.faiss").exists():
            print(f"Semantic index not found; building it first at {args.semantic_index}")
            build_default_semantic_index(args.semantic_index)
        retriever = SemanticRetriever.load(args.semantic_index)
    else:
        if not args.index.exists():
            print(f"Index not found; building it first at {args.index}")
            build_default_index(args.index)
        retriever = BirdRetriever.load(args.index)
    if args.command in ("context", "answer"):
        bundle = ContextBuilder(retriever).build(
            args.query, max_chunks=args.max_chunks, max_chars=args.max_chars
        )
    if args.command == "context":
        if not args.no_log:
            append_context_log(bundle)
        if args.json:
            print(json.dumps(bundle.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"analysis={bundle.analysis}")
            print(f"warnings={list(bundle.warnings)}")
            print(bundle.context_text or "No suitable evidence was selected.")
        return 0

    if args.command == "answer":
        if args.dry_run:
            prompt = build_prompt(bundle)
            output = {
                "context_warnings": list(bundle.warnings),
                "selected_count": len(bundle.selected),
                **prompt.to_dict(),
            }
            if args.json:
                print(json.dumps(output, ensure_ascii=False, indent=2))
            else:
                print("=== INSTRUCTIONS ===")
                print(prompt.instructions)
                print("\n=== INPUT ===")
                print(prompt.input_text)
            return 0

        model = args.model or (
            DEFAULT_LOCAL_ANSWER_MODEL if args.provider == "ollama" else DEFAULT_ANSWER_MODEL
        )
        if bundle.selected and args.provider == "openai" and not os.environ.get("OPENAI_API_KEY"):
            print("OPENAI_API_KEY is not set. Use --dry-run to inspect the prompt without an API call.")
            return 2
        if not bundle.selected:
            client = None
        elif args.provider == "ollama":
            client = OllamaAnswerClient()
        else:
            client = OpenAIChatAnswerClient()
        try:
            result = GroundedAnswerService(client, model=model).answer(bundle)
        except Exception as error:
            print(f"Answer request failed: {type(error).__name__}: {error}")
            return 2
        if not args.no_log:
            append_answer_log(bundle, result)
        if args.json:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(result.answer)
            if result.validation_errors:
                print(f"validation_errors={list(result.validation_errors)}")
        return 0

    results = retriever.search(args.query, top_k=args.top_k)

    if args.json:
        print(json.dumps([result.to_dict() for result in results], ensure_ascii=False, indent=2))
        return 0
    if not results:
        print("No sufficiently relevant evidence found.")
        return 0
    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        print(f"\n[{rank}] score={result.score:.3f} | {chunk.name} ({chunk.scientific_name})")
        print(f"field={chunk.field} | sources={', '.join(chunk.sources) or 'unknown'}")
        print(f"method={chunk.extraction_method} | review_required={chunk.review_required}")
        if chunk.source_urls:
            print(f"source_url={chunk.source_urls[0]}")
        print(chunk.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
