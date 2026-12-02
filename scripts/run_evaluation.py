"""Run the chunk-labelled retrieval benchmark in a selected retrieval mode.

Usage:
    python scripts/run_evaluation.py --mode bm25
    python scripts/run_evaluation.py --mode dense
    python scripts/run_evaluation.py --mode hybrid

Dense and hybrid modes require OPENAI_API_KEY. BM25-only does not.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Literal, Protocol, Sequence

# Make the repository importable when the script is run directly.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402
from langchain_openai import OpenAIEmbeddings  # noqa: E402

from rag_assistant.config import Settings  # noqa: E402
from rag_assistant.evaluation import (  # noqa: E402
    EvaluationBenchmark,
    RetrieverLike,
    evaluate_retrieval,
    load_evaluation_benchmark,
    validate_corpus_file_hashes,
    validate_relevance_labels,
)
from rag_assistant.ingestion import chunk_documents, load_file_payloads_from_paths  # noqa: E402
from rag_assistant.retrieval import HybridRetriever, RetrievedChunk  # noqa: E402

RetrievalMode = Literal["bm25", "dense", "hybrid"]
RETRIEVAL_MODES: tuple[RetrievalMode, ...] = ("bm25", "dense", "hybrid")


class DenseBackend(Protocol):
    top_k: int
    vector_error: str | None

    def search(self, query: str, *, top_k: int | None = None) -> list[RetrievedChunk]: ...


class _ModeAwareRetriever:
    def __init__(self, backend: DenseBackend, mode: Literal["dense", "hybrid"]):
        self.backend = backend
        self.mode = mode

    def search(self, query: str, *, top_k: int | None = None) -> list[RetrievedChunk]:
        results = self.backend.search(query, top_k=top_k)
        if self.backend.vector_error:
            raise RuntimeError(
                f"{self.mode} retrieval failed: {self.backend.vector_error}"
            )
        if self.mode == "hybrid":
            return results

        dense_results = [
            result for result in results if result.vector_rank is not None
        ]
        dense_results.sort(key=lambda result: result.vector_rank or 10**9)
        return [
            RetrievedChunk(
                document=result.document,
                score=result.score,
                vector_rank=result.vector_rank,
                bm25_rank=None,
                bm25_score=0.0,
            )
            for result in dense_results
        ]


def _require_provider_config(mode: str, settings: Settings) -> None:
    if mode == "bm25":
        return
    if not settings.openai_api_key or not settings.openai_api_key.strip():
        raise ValueError(f"retrieval mode {mode!r} requires OPENAI_API_KEY")
    if not settings.embeddings_model.strip():
        raise ValueError(
            f"retrieval mode {mode!r} requires a non-empty OPENAI_EMBEDDINGS_MODEL"
        )


def _build_retriever(
    mode: str,
    documents: list[Document],
    settings: Settings,
    *,
    embedding_factory: Callable[..., Embeddings] | None = None,
) -> tuple[RetrieverLike, HybridRetriever]:
    if mode not in RETRIEVAL_MODES:
        raise ValueError(
            f"invalid retrieval mode {mode!r}; choose from {', '.join(RETRIEVAL_MODES)}"
        )
    if mode == "bm25":
        retriever = HybridRetriever(
            documents,
            top_k=settings.top_k,
            vector_weight=0.0,
            bm25_weight=1.0,
        )
        return retriever, retriever

    _require_provider_config(mode, settings)
    factory = embedding_factory or OpenAIEmbeddings
    embeddings = factory(
        model=settings.embeddings_model,
        api_key=settings.openai_api_key,
    )
    if mode == "dense":
        backend = HybridRetriever(
            documents,
            embeddings,
            top_k=settings.top_k,
            vector_weight=1.0,
            bm25_weight=0.0,
            strict_vector=True,
        )
    else:
        backend = HybridRetriever(
            documents,
            embeddings,
            top_k=settings.top_k,
            strict_vector=True,
        )
    return _ModeAwareRetriever(backend, mode), backend


def _evaluation_configuration(
    mode: RetrievalMode,
    backend: HybridRetriever,
    settings: Settings,
    benchmark: EvaluationBenchmark,
) -> dict[str, object]:
    return {
        "retrieval_mode": mode,
        "embedding_model": settings.embeddings_model if mode != "bm25" else None,
        "vector_weight": backend.vector_weight,
        "bm25_weight": backend.bm25_weight,
        "rrf_k": backend.rrf_k if mode == "hybrid" else None,
        "chunk_size": benchmark.chunk_size,
        "chunk_overlap": benchmark.chunk_overlap,
        "top_k": settings.top_k,
        "benchmark_schema_version": benchmark.schema_version,
        "benchmark_case_count": len(benchmark.cases),
        "corpus_files": [
            {"filename": source.filename, "sha256": source.sha256}
            for source in benchmark.corpus_files
        ],
    }


def load_benchmark_corpus(
    root: str | Path,
) -> tuple[EvaluationBenchmark, list[Document], list[str]]:
    root_path = Path(root).resolve()
    benchmark = load_evaluation_benchmark(root_path / "evaluation" / "benchmark_cases.json")
    validate_corpus_file_hashes(benchmark, root_path)
    corpus_paths = [root_path / source.filename for source in benchmark.corpus_files]
    ingestion = load_file_payloads_from_paths(
        corpus_paths,
        max_file_size_mb=10,
        max_files=len(corpus_paths),
    )
    if ingestion.errors:
        errors = "; ".join(ingestion.errors)
        raise RuntimeError(f"benchmark corpus ingestion failed: {errors}")
    chunks = chunk_documents(
        ingestion.documents,
        chunk_size=benchmark.chunk_size,
        chunk_overlap=benchmark.chunk_overlap,
        max_chunks=6_000,
    )
    corpus_chunk_ids: list[str] = []
    for chunk in chunks:
        chunk_id = chunk.metadata.get("chunk_id")
        if not isinstance(chunk_id, str):
            raise ValueError("ingestion produced a chunk without a valid chunk_id")
        corpus_chunk_ids.append(chunk_id)
    validate_relevance_labels(benchmark.cases, corpus_chunk_ids)
    return benchmark, chunks, corpus_chunk_ids


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=RETRIEVAL_MODES,
        default="hybrid",
        help="retrieval mode to evaluate (default: hybrid)",
    )
    args = parser.parse_args(argv)
    mode: RetrievalMode = args.mode

    settings = Settings.from_environment()
    try:
        _require_provider_config(mode, settings)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    benchmark, chunks, corpus_chunk_ids = load_benchmark_corpus(ROOT)
    retriever, backend = _build_retriever(mode, chunks, settings)
    configuration = _evaluation_configuration(mode, backend, settings, benchmark)
    report = evaluate_retrieval(
        retriever,
        benchmark.cases,
        top_k=settings.top_k,
        corpus_chunk_ids=corpus_chunk_ids,
        configuration=configuration,
    )
    print(report.as_markdown())


if __name__ == "__main__":
    main()
