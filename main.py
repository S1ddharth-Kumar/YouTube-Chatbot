"""CLI helpers for running retrieval and answer benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from youtube_chatbot.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNKING_STRATEGY,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_VECTOR_STORE,
    DEFAULT_LLM_MODELS,
    EVALUATION_DIR,
    PROJECT_ROOT,
)
from youtube_chatbot.services.chat_service import ChatService
from youtube_chatbot.services.evaluation_service import EvaluationService
from youtube_chatbot.services.vector_store import KnowledgeBaseService


def build_parser() -> argparse.ArgumentParser:
    """Create the small CLI for evaluation workflows."""
    parser = argparse.ArgumentParser(description="Run YouTube RAG evaluation experiments.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("datasets", help="List bundled evaluation datasets.")

    evaluate_parser = subparsers.add_parser("evaluate", help="Run one benchmark configuration.")
    compare_parser = subparsers.add_parser("compare", help="Compare fixed and recursive chunking.")
    for command_parser in (evaluate_parser, compare_parser):
        command_parser.add_argument(
            "--dataset",
            default=str(EVALUATION_DIR / "sc2eSujzrUY_benchmark.json"),
            help="Path to the benchmark dataset JSON file.",
        )
        command_parser.add_argument(
            "--model",
            default=DEFAULT_LLM_MODELS[0] if DEFAULT_LLM_MODELS else "openai/gpt-oss-20b",
            help="OpenAI-compatible model id for answer generation.",
        )
        command_parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
        command_parser.add_argument("--vector-store", default=DEFAULT_VECTOR_STORE, choices=("faiss", "chroma"))
        command_parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
        command_parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
        command_parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
        command_parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)

    evaluate_parser.add_argument(
        "--chunking-strategy",
        default=DEFAULT_CHUNKING_STRATEGY,
        choices=("fixed", "recursive"),
    )
    return parser


def build_settings(arguments: argparse.Namespace) -> dict:
    """Normalize CLI arguments into the settings dictionary used elsewhere."""
    return {
        "llm_model": arguments.model,
        "embedding_model": arguments.embedding_model,
        "vector_store_kind": arguments.vector_store,
        "chunk_size": arguments.chunk_size,
        "chunk_overlap": arguments.chunk_overlap,
        "top_k": arguments.top_k,
        "temperature": arguments.temperature,
        "chunking_strategy": getattr(arguments, "chunking_strategy", DEFAULT_CHUNKING_STRATEGY),
    }


def main() -> None:
    """Run the requested evaluation command."""
    load_dotenv(PROJECT_ROOT / ".env")
    parser = build_parser()
    arguments = parser.parse_args()
    evaluation_service = EvaluationService()

    if arguments.command == "datasets":
        print(json.dumps(evaluation_service.list_datasets(), indent=2))
        return

    dataset_path = Path(arguments.dataset)
    dataset_metadata, _ = evaluation_service.load_dataset(dataset_path)
    video_bundle = evaluation_service.load_cached_video_bundle(
        dataset_metadata["video_id"],
        dataset_metadata=dataset_metadata,
    )

    if arguments.command == "compare":
        comparison = evaluation_service.compare_chunking_strategies(
            dataset_path=dataset_path,
            video_bundle=video_bundle,
            settings=build_settings(arguments),
        )
        print(json.dumps(comparison, indent=2))
        return

    settings = build_settings(arguments)
    knowledge_base = KnowledgeBaseService().load_or_create(
        video_bundle=video_bundle,
        vector_store_kind=settings["vector_store_kind"],
        embedding_model=settings["embedding_model"],
        chunk_size=settings["chunk_size"],
        chunk_overlap=settings["chunk_overlap"],
        chunking_strategy=settings["chunking_strategy"],
    )
    chat_service = ChatService(
        model_name=settings["llm_model"],
        temperature=settings["temperature"],
        top_k=settings["top_k"],
    )
    report = evaluation_service.run_experiment(
        dataset_path=dataset_path,
        knowledge_base=knowledge_base,
        chat_service=chat_service,
    )
    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
