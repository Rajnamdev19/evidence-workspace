"""Run the chunk-labelled retrieval benchmark in a selected retrieval mode.

Usage:
    python scripts/run_evaluation.py --mode bm25
    python scripts/run_evaluation.py --mode dense
    python scripts/run_evaluation.py --mode hybrid
    python scripts/run_evaluation.py --mode hybrid --offline-fake-embeddings

Provider-backed dense and hybrid modes require OPENAI_API_KEY. BM25-only and
the deterministic fake-embedding smoke mode do not.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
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

from rag_assistant.abstention import (  # noqa: E402
    SCHEMA_VERSION as ABSTENTION_SCHEMA_VERSION,
)
from rag_assistant.abstention import (  # noqa: E402
    extract_retrieval_signals,
    retrieval_signature,
)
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


class _OfflineHashEmbeddings(Embeddings):
    """Deterministic lexical hash vectors for exercising the dense evaluation path."""

    dimensions = 64

    @classmethod
    def _embed(cls, text: str) -> list[float]:
        vector = [0.0] * cls.dimensions
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % cls.dimensions
            vector[index] += 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _offline_embedding_factory(**_kwargs: str) -> Embeddings:
    return _OfflineHashEmbeddings()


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
                dense_similarity=result.dense_similarity,
            )
            for result in dense_results
        ]


class _CapturingRetriever:
    """Keep the one-pass retrieval results needed for an opt-in diagnostics export."""

    def __init__(self, retriever: RetrieverLike):
        self.retriever = retriever
        self.results: list[list[RetrievedChunk]] = []

    def search(self, query: str, *, top_k: int | None = None) -> list[RetrievedChunk]:
        results = self.retriever.search(query, top_k=top_k)
        self.results.append(results)
        return results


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
    offline_fake_embeddings: bool = False,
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

    if offline_fake_embeddings:
        if embedding_factory is None:
            raise ValueError("offline fake embeddings require an embedding factory")
    else:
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
    *,
    embedding_model_label: str | None = None,
) -> dict[str, object]:
    return {
        "retrieval_mode": mode,
        "embedding_model": (
            (embedding_model_label or settings.embeddings_model)
            if mode != "bm25"
            else None
        ),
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


def write_abstention_template(
    path: str | Path,
    benchmark: EvaluationBenchmark,
    retrieved_cases: Sequence[Sequence[RetrievedChunk]],
    backend: HybridRetriever,
    settings: Settings,
    mode: RetrievalMode,
    *,
    embedding_model_label: str | None = None,
) -> None:
    """Write privacy-safe numeric diagnostics for independent human annotation."""

    if len(retrieved_cases) != len(benchmark.cases):
        raise ValueError("retrieval diagnostics must align with benchmark cases")
    signature = retrieval_signature(
        backend,
        settings,
        embedding_model_override=embedding_model_label,
        chunk_size_override=benchmark.chunk_size,
        chunk_overlap_override=benchmark.chunk_overlap,
    )
    corpus_identity = "\n".join(
        f"{source.filename}:{source.sha256}"
        for source in sorted(benchmark.corpus_files, key=lambda source: source.filename)
    )
    corpus_id = hashlib.sha256(corpus_identity.encode("utf-8")).hexdigest()
    intent_map = {
        "answerable": "answerable",
        "ambiguous": "ambiguous",
        "unanswerable": "unsupported",
        "out_of_domain": "out_of_domain",
    }
    cases = []
    for case, chunks in zip(benchmark.cases, retrieved_cases):
        query_features, passage_features = extract_retrieval_signals(
            case.question,
            chunks,
            mode=mode,
            bm25_idf=backend._bm25.idf,
            top_k=settings.top_k,
        )
        passages = []
        for chunk, features in zip(chunks[: settings.top_k], passage_features):
            chunk_id = chunk.document.metadata.get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id:
                raise ValueError("retrieval diagnostics contain a passage without chunk_id")
            passages.append(
                {"chunk_id": chunk_id, "relevance": None, "features": features}
            )
        cases.append(
            {
                "case_id": case.case_id,
                "corpus_id": corpus_id,
                "query_family": "",
                "split": "",
                "intent": intent_map[case.answerability],
                "ambiguous": case.answerability == "ambiguous",
                "answer_exists_in_corpus": case.answerability
                in {"answerable", "ambiguous"},
                "evidence_sufficient": None,
                "query_features": query_features,
                "passages": passages,
            }
        )
    template = {
        "schema_version": ABSTENTION_SCHEMA_VERSION,
        "dataset_status": "review_required",
        "retrieval_configuration": signature,
        "cases": cases,
    }
    Path(path).write_text(
        json.dumps(template, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=RETRIEVAL_MODES,
        default="hybrid",
        help="retrieval mode to evaluate (default: hybrid)",
    )
    parser.add_argument(
        "--offline-fake-embeddings",
        action="store_true",
        help=(
            "use deterministic lexical hash vectors for no-API dense or hybrid evaluation; "
            "not a proxy for semantic embedding quality"
        ),
    )
    parser.add_argument(
        "--abstention-template",
        type=Path,
        help=(
            "write numeric retrieval diagnostics for human labeling; the output "
            "is an incomplete template, not calibration data"
        ),
    )
    args = parser.parse_args(argv)
    mode: RetrievalMode = args.mode
    if args.offline_fake_embeddings and mode == "bm25":
        parser.error("--offline-fake-embeddings is only used with dense or hybrid mode")

    settings = Settings.from_environment()
    if not args.offline_fake_embeddings:
        try:
            _require_provider_config(mode, settings)
        except ValueError as error:
            raise SystemExit(str(error)) from error

    benchmark, chunks, corpus_chunk_ids = load_benchmark_corpus(ROOT)
    embedding_factory = (
        _offline_embedding_factory if args.offline_fake_embeddings else None
    )
    retriever, backend = _build_retriever(
        mode,
        chunks,
        settings,
        embedding_factory=embedding_factory,
        offline_fake_embeddings=args.offline_fake_embeddings,
    )
    configuration = _evaluation_configuration(
        mode,
        backend,
        settings,
        benchmark,
        embedding_model_label=(
            "offline-hash-v1" if args.offline_fake_embeddings else None
        ),
    )
    capturing = (
        _CapturingRetriever(retriever) if args.abstention_template is not None else None
    )
    report = evaluate_retrieval(
        capturing if capturing is not None else retriever,
        benchmark.cases,
        top_k=settings.top_k,
        corpus_chunk_ids=corpus_chunk_ids,
        configuration=configuration,
    )
    print(report.as_markdown())
    if args.abstention_template is not None and capturing is not None:
        try:
            write_abstention_template(
                args.abstention_template,
                benchmark,
                capturing.results,
                backend,
                settings,
                mode,
                embedding_model_label=(
                    "offline-hash-v1" if args.offline_fake_embeddings else None
                ),
            )
        except (OSError, ValueError) as error:
            parser.error(f"could not write abstention diagnostics: {error}")
        print(
            "Wrote review-required abstention diagnostics; this file is not "
            "calibration-ready."
        )


if __name__ == "__main__":
    main()
