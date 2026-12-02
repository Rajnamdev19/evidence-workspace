import json
import math
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag_assistant.config import Settings
from rag_assistant.evaluation import (
    Answerability,
    EvaluationCase,
    citation_metrics,
    evaluate_retrieval,
    load_evaluation_benchmark,
    validate_corpus_file_hashes,
    validate_relevance_labels,
)
from rag_assistant.ingestion import chunk_documents, load_file_payloads_from_paths
from rag_assistant.retrieval import RetrievedChunk
from scripts import run_evaluation


class FakeRetriever:
    def __init__(self, results_by_query: dict[str, list[RetrievedChunk]]):
        self.results_by_query = results_by_query
        self.queries: list[str] = []

    def search(self, query: str, *, top_k: int | None = None):
        self.queries.append(query)
        results = self.results_by_query.get(query, [])
        return results if top_k is None else results[:top_k]


def _chunk(chunk_id: str | None, source: str = "sample.md") -> RetrievedChunk:
    metadata = {"source": source, "page": 1}
    if chunk_id is not None:
        metadata["chunk_id"] = chunk_id
    return RetrievedChunk(
        document=Document(page_content=f"content for {chunk_id}", metadata=metadata),
        score=1.0,
    )


def _case(
    case_id: str,
    labels: dict[str, int],
    *,
    answerability: Answerability = "answerable",
) -> EvaluationCase:
    return EvaluationCase(
        case_id=case_id,
        question=case_id,
        relevant_chunks=labels,
        answerability=answerability,
    )


def _settings(api_key: str | None) -> Settings:
    return Settings(
        openai_api_key=api_key,
        chat_model="test-chat-model",
        embeddings_model="test-embedding-model",
        chunk_size=1_000,
        chunk_overlap=150,
        top_k=3,
        max_file_size_mb=10,
        max_files=10,
        max_chunks=6_000,
        temperature=0.0,
        app_access_code=None,
    )


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [
            [1.0, 0.0] if index % 2 == 0 else [0.0, 1.0]
            for index, _ in enumerate(texts)
        ]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def _sample_documents() -> list[Document]:
    return [
        Document(
            page_content="alpha technical retrieval passage",
            metadata={"source": "a.md", "page": 1, "chunk_id": "chunk-a"},
        ),
        Document(
            page_content="beta separate retrieval passage",
            metadata={"source": "b.md", "page": 1, "chunk_id": "chunk-b"},
        ),
    ]


class StubDenseBackend:
    top_k = 3
    vector_error: str | None = None

    def __init__(self, results: list[RetrievedChunk]):
        self.results = results

    def search(self, query: str, *, top_k: int | None = None):
        return self.results if top_k is None else self.results[:top_k]


def test_recall_mrr_ndcg_and_hit_rate_match_hand_calculated_example():
    case = _case("graded", {"relevant-a": 3, "relevant-b": 1})
    retriever = FakeRetriever(
        {
            "graded": [
                _chunk("irrelevant"),
                _chunk("relevant-b"),
                _chunk("relevant-a"),
            ]
        }
    )

    report = evaluate_retrieval(retriever, [case], top_k=3)

    expected_dcg = 1 / math.log2(3) + 7 / math.log2(4)
    ideal_dcg = 7 + 1 / math.log2(3)
    assert report.hit_rate == 1
    assert report.mean_reciprocal_rank == 0.5
    assert report.mean_recall_at_k == 1
    assert report.mean_ndcg_at_k == pytest.approx(expected_dcg / ideal_dcg)
    assert report.cases[0].first_relevant_rank == 2
    assert report.cases[0].retrieved_relevant_count == 2


def test_mrr_is_one_at_rank_one_and_one_half_at_rank_two():
    cases = [_case("first", {"a": 3}), _case("second", {"b": 2})]
    retriever = FakeRetriever(
        {
            "first": [_chunk("a")],
            "second": [_chunk("irrelevant"), _chunk("b")],
        }
    )

    report = evaluate_retrieval(retriever, cases, top_k=2)

    assert [case.reciprocal_rank for case in report.cases] == [1, 0.5]
    assert report.mean_reciprocal_rank == 0.75


def test_missing_relevant_chunks_count_as_zero_for_retrieval_metrics():
    case = _case("missing", {"not-retrieved": 3})

    report = evaluate_retrieval(
        FakeRetriever({"missing": [_chunk("other"), _chunk("not-retrieved")]}),
        [case],
        top_k=1,
    )

    result = report.cases[0]
    assert result.hit is False
    assert result.first_relevant_rank is None
    assert result.recall_at_k == 0
    assert result.reciprocal_rank == 0
    assert result.ndcg_at_k == 0


def test_empty_retrieval_returns_zero_metrics_for_answerable_case():
    case = _case("empty-result", {"relevant-chunk": 2})

    report = evaluate_retrieval(
        FakeRetriever({"empty-result": []}),
        [case],
        top_k=3,
    )

    assert report.hit_rate == 0
    assert report.mean_reciprocal_rank == 0
    assert report.mean_recall_at_k == 0
    assert report.mean_ndcg_at_k == 0


def test_ambiguous_cases_are_separate_and_unanswerable_cases_are_excluded():
    cases = [
        _case("answerable", {"answer-evidence": 3}),
        _case("ambiguous", {"ambiguous-evidence": 1}, answerability="ambiguous"),
        _case("unanswerable", {}, answerability="unanswerable"),
    ]
    retriever = FakeRetriever(
        {
            "answerable": [_chunk("answer-evidence")],
            "ambiguous": [_chunk("other")],
            "unanswerable": [_chunk("other")],
        }
    )

    report = evaluate_retrieval(retriever, cases, top_k=1)
    serialized = report.as_dict()

    assert serialized["scored_case_count"] == 2
    assert serialized["answerable_case_count"] == 1
    assert serialized["ambiguous_case_count"] == 1
    assert serialized["unanswerable_case_count"] == 1
    assert report.hit_rate == 0.5
    assert report.mean_reciprocal_rank == 0.5
    assert report.mean_recall_at_k == 0.5
    assert report.answerable_metrics.hit_rate == 1
    assert report.ambiguous_metrics.hit_rate == 0
    assert report.cases[2].recall_at_k is None
    assert serialized["cases"][2]["hit"] is None


def test_relevance_labels_must_exist_in_corpus():
    case = _case("bad-label", {"unknown-label": 2})

    with pytest.raises(ValueError, match="unknown corpus chunk ID"):
        validate_relevance_labels([case], ["known-id"])


def test_invalid_relevance_grades_are_rejected():
    case = _case("bad-grade", {"chunk-id": 4})

    with pytest.raises(ValueError, match="invalid relevance grade"):
        evaluate_retrieval(FakeRetriever({}), [case])


def test_unknown_retrieved_chunk_ids_are_rejected_when_corpus_is_known():
    case = _case("unknown-result", {"known-id": 2})

    with pytest.raises(ValueError, match="retriever returned unknown corpus chunk ID"):
        evaluate_retrieval(
            FakeRetriever({"unknown-result": [_chunk("not-in-corpus")]}),
            [case],
            corpus_chunk_ids=["known-id"],
        )


@pytest.mark.parametrize(
    ("retrieved", "message"),
    [
        ([_chunk(None)], "without a valid chunk_id"),
        ([_chunk("duplicate"), _chunk("duplicate")], "duplicate chunk ID"),
    ],
)
def test_invalid_or_duplicate_retrieved_chunk_ids_are_rejected(retrieved, message):
    case = _case("invalid-result", {"relevant": 1})

    with pytest.raises(ValueError, match=message):
        evaluate_retrieval(
            FakeRetriever({"invalid-result": retrieved}),
            [case],
            top_k=2,
        )


def test_new_benchmark_schema_loads_and_corpus_hashes_match():
    root = Path(__file__).resolve().parents[1]
    benchmark = load_evaluation_benchmark(root / "evaluation" / "benchmark_cases.json")
    validate_corpus_file_hashes(benchmark, root)
    ingestion = load_file_payloads_from_paths(
        [root / source.filename for source in benchmark.corpus_files]
    )
    chunks = chunk_documents(
        ingestion.documents,
        chunk_size=benchmark.chunk_size,
        chunk_overlap=benchmark.chunk_overlap,
    )
    validate_relevance_labels(
        benchmark.cases,
        [chunk.metadata.get("chunk_id") for chunk in chunks],
    )
    assert len(benchmark.cases) == 13
    assert sum(case.answerability == "unanswerable" for case in benchmark.cases) == 2


def test_empty_benchmark_returns_zero_metrics_without_searching(tmp_path):
    root = Path(__file__).resolve().parents[1]
    raw = json.loads(
        (root / "evaluation" / "benchmark_cases.json").read_text(encoding="utf-8")
    )
    raw["cases"] = []
    benchmark_path = tmp_path / "empty-benchmark.json"
    benchmark_path.write_text(json.dumps(raw), encoding="utf-8")
    benchmark = load_evaluation_benchmark(benchmark_path)
    retriever = FakeRetriever({})

    report = evaluate_retrieval(retriever, benchmark.cases, top_k=5)

    assert report.as_dict()["case_count"] == 0
    assert report.hit_rate == 0
    assert report.mean_reciprocal_rank == 0
    assert report.mean_recall_at_k == 0
    assert report.mean_ndcg_at_k == 0
    assert report.mean_latency_ms == 0
    assert retriever.queries == []


def test_citation_metrics_rejects_unknown_labels():
    sources = [{"source": "a.md"}, {"source": "b.md"}]

    metrics = citation_metrics("Answer [S1] and [S9].", sources)

    assert metrics["citation_count"] == 2
    assert metrics["valid_citation_count"] == 1
    assert metrics["citation_precision"] == 0.5


def test_bm25_runner_works_without_an_openai_key(monkeypatch, capsys):
    settings = _settings(None)
    monkeypatch.setattr(
        run_evaluation.Settings,
        "from_environment",
        classmethod(lambda cls: settings),
    )
    monkeypatch.setattr(
        run_evaluation,
        "OpenAIEmbeddings",
        lambda **kwargs: pytest.fail("BM25 mode must not initialize OpenAI embeddings"),
    )

    run_evaluation.main(["--mode", "bm25"])

    output = capsys.readouterr().out
    assert "Retrieval mode: **bm25**" in output
    assert "Embedding model: **none**" in output


def test_dense_only_filters_bm25_only_results_and_uses_dense_rank_order():
    backend = StubDenseBackend(
        [
            RetrievedChunk(
                document=Document(
                    page_content="lexical only",
                    metadata={"source": "lexical.md", "chunk_id": "lexical"},
                ),
                score=0.9,
                vector_rank=None,
                bm25_rank=1,
                bm25_score=3.0,
            ),
            RetrievedChunk(
                document=Document(
                    page_content="dense second",
                    metadata={"source": "dense.md", "chunk_id": "dense-2"},
                ),
                score=0.02,
                vector_rank=2,
                bm25_rank=1,
                bm25_score=4.0,
            ),
            RetrievedChunk(
                document=Document(
                    page_content="dense first",
                    metadata={"source": "dense.md", "chunk_id": "dense-1"},
                ),
                score=0.01,
                vector_rank=1,
                bm25_rank=3,
                bm25_score=1.0,
            ),
        ]
    )

    results = run_evaluation._ModeAwareRetriever(backend, "dense").search(
        "query", top_k=3
    )

    assert [result.document.metadata["chunk_id"] for result in results] == [
        "dense-1",
        "dense-2",
    ]
    assert all(result.bm25_rank is None for result in results)
    assert all(result.bm25_score == 0 for result in results)


def test_dense_and_hybrid_modes_require_provider_credentials():
    for mode in ("dense", "hybrid"):
        for api_key in (None, "   "):
            with pytest.raises(ValueError, match="requires OPENAI_API_KEY"):
                run_evaluation._build_retriever(
                    mode,
                    _sample_documents(),
                    _settings(api_key),
                    embedding_factory=lambda **kwargs: pytest.fail(
                        "embedding factory must not run without credentials"
                    ),
                )


def test_dense_cli_reports_missing_api_credentials(monkeypatch):
    settings = _settings(None)
    monkeypatch.setattr(
        run_evaluation.Settings,
        "from_environment",
        classmethod(lambda cls: settings),
    )

    with pytest.raises(SystemExit, match="requires OPENAI_API_KEY"):
        run_evaluation.main(["--mode", "dense"])


def test_hybrid_mode_uses_existing_rrf_defaults_and_dense_weight_isolated():
    settings = _settings("test-key")
    dense, dense_backend = run_evaluation._build_retriever(
        "dense",
        _sample_documents(),
        settings,
        embedding_factory=lambda **kwargs: FakeEmbeddings(),
    )
    hybrid, hybrid_backend = run_evaluation._build_retriever(
        "hybrid",
        _sample_documents(),
        settings,
        embedding_factory=lambda **kwargs: FakeEmbeddings(),
    )

    assert dense_backend.vector_weight == 1.0
    assert dense_backend.bm25_weight == 0.0
    assert isinstance(dense, run_evaluation._ModeAwareRetriever)
    assert dense.mode == "dense"
    assert hybrid_backend.vector_weight == 0.6
    assert hybrid_backend.bm25_weight == 0.4
    assert hybrid_backend.rrf_k == 60
    assert isinstance(hybrid, run_evaluation._ModeAwareRetriever)
    assert hybrid.mode == "hybrid"


def test_invalid_retrieval_modes_are_rejected():
    with pytest.raises(ValueError, match="invalid retrieval mode"):
        run_evaluation._build_retriever(
            "unknown", _sample_documents(), _settings(None)
        )
    with pytest.raises(SystemExit):
        run_evaluation.main(["--mode", "unknown"])


def test_all_modes_share_the_same_benchmark_corpus_and_report_config():
    root = Path(__file__).resolve().parents[1]
    benchmark, chunks, corpus_chunk_ids = run_evaluation.load_benchmark_corpus(root)
    common = {
        "chunk_size": benchmark.chunk_size,
        "chunk_overlap": benchmark.chunk_overlap,
        "top_k": 3,
        "benchmark_schema_version": benchmark.schema_version,
        "benchmark_case_count": len(benchmark.cases),
        "corpus_files": [
            {"filename": source.filename, "sha256": source.sha256}
            for source in benchmark.corpus_files
        ],
    }

    configurations = {}
    for mode in ("bm25", "dense", "hybrid"):
        settings = _settings(None if mode == "bm25" else "test-key")
        _, backend = run_evaluation._build_retriever(
            mode,
            chunks,
            settings,
            embedding_factory=lambda **kwargs: FakeEmbeddings(),
        )
        configuration = run_evaluation._evaluation_configuration(
            mode, backend, settings, benchmark
        )
        configurations[mode] = configuration
        assert [
            document.metadata["chunk_id"] for document in backend.documents
        ] == corpus_chunk_ids
        assert all(
            configuration[key] == value for key, value in common.items()
        )

    assert configurations["bm25"]["embedding_model"] is None
    assert configurations["hybrid"]["rrf_k"] == 60
    report = evaluate_retrieval(
        FakeRetriever({"direct-ui-evidence": [_chunk("expected")]}),
        [_case("report-config", {"expected": 3})],
        configuration=configurations["hybrid"],
    )
    assert report.as_dict()["configuration"] == configurations["hybrid"]
    json.dumps(report.as_dict())
    assert "Retrieval mode: **hybrid**" in report.as_markdown()
    assert "Embedding model: **test-embedding-model**" in report.as_markdown()
    assert "RRF weights: **vector=0.6, BM25=0.4, k=60**" in report.as_markdown()
