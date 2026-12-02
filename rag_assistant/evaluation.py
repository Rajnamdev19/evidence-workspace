"""Reproducible retrieval evaluation utilities."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Protocol

from .retrieval import RetrievedChunk

Answerability = Literal["answerable", "ambiguous", "unanswerable", "out_of_domain"]
_EXPECTED_ACTIONS: dict[str, str] = {
    "answerable": "answer",
    "ambiguous": "clarify",
    "unanswerable": "abstain",
    "out_of_domain": "abstain",
}


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    question: str
    relevant_chunks: Mapping[str, int]
    answerability: Answerability = "answerable"


@dataclass(frozen=True)
class CorpusFile:
    filename: str
    sha256: str


@dataclass(frozen=True)
class EvaluationBenchmark:
    schema_version: str
    chunk_size: int
    chunk_overlap: int
    fixture_location: str
    corpus_files: tuple[CorpusFile, ...]
    cases: tuple[EvaluationCase, ...]


class RetrieverLike(Protocol):
    def search(self, query: str, *, top_k: int | None = None) -> list[RetrievedChunk]: ...


def canonical_text_sha256(content: bytes) -> str:
    """Hash UTF-8 text after normalizing CRLF and CR line endings to LF."""

    text = content.decode("utf-8")
    canonical = text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@dataclass
class CaseResult:
    case_id: str
    question: str
    answerability: Answerability
    hit: bool
    first_relevant_rank: int | None
    retrieved_chunk_ids: list[str]
    retrieved_sources: list[str]
    retrieval_diagnostics: list[dict[str, Any]]
    relevant_chunk_count: int
    retrieved_relevant_count: int
    reciprocal_rank: float | None
    precision_at_k: float | None
    recall_at_k: float | None
    ndcg_at_k: float | None
    latency_ms: float


@dataclass(frozen=True)
class MetricSummary:
    case_count: int
    hit_rate: float
    mean_reciprocal_rank: float
    mean_precision_at_k: float
    mean_recall_at_k: float
    mean_ndcg_at_k: float

    def as_dict(self, *, top_k: int) -> dict[str, int | float]:
        return {
            "case_count": self.case_count,
            "hit_rate": round(self.hit_rate, 4),
            "mrr": round(self.mean_reciprocal_rank, 4),
            f"precision_at_{top_k}": round(self.mean_precision_at_k, 4),
            f"recall_at_{top_k}": round(self.mean_recall_at_k, 4),
            f"ndcg_at_{top_k}": round(self.mean_ndcg_at_k, 4),
        }


@dataclass
class EvaluationReport:
    cases: list[CaseResult]
    top_k: int
    hit_rate: float
    mean_reciprocal_rank: float
    mean_precision_at_k: float
    mean_recall_at_k: float
    mean_ndcg_at_k: float
    mean_latency_ms: float
    answerable_metrics: MetricSummary
    ambiguous_metrics: MetricSummary
    unanswerable_case_count: int
    unanswerable_with_results_count: int
    out_of_domain_case_count: int
    out_of_domain_with_results_count: int
    configuration: Mapping[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "case_count": len(self.cases),
            "top_k": self.top_k,
            "scored_case_count": self.answerable_metrics.case_count
            + self.ambiguous_metrics.case_count,
            "answerable_case_count": self.answerable_metrics.case_count,
            "ambiguous_case_count": self.ambiguous_metrics.case_count,
            "unanswerable_case_count": self.unanswerable_case_count,
            "unanswerable_with_results_count": self.unanswerable_with_results_count,
            "out_of_domain_case_count": self.out_of_domain_case_count,
            "out_of_domain_with_results_count": self.out_of_domain_with_results_count,
            "hit_rate": round(self.hit_rate, 4),
            "mrr": round(self.mean_reciprocal_rank, 4),
            f"precision_at_{self.top_k}": round(self.mean_precision_at_k, 4),
            f"recall_at_{self.top_k}": round(self.mean_recall_at_k, 4),
            f"ndcg_at_{self.top_k}": round(self.mean_ndcg_at_k, 4),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "configuration": (
                dict(self.configuration) if self.configuration is not None else None
            ),
            "latency_scope": (
                "Time spent inside retriever.search only; includes query embedding "
                "performed there and excludes index construction. Averaged over all cases."
            ),
            "by_answerability": {
                "answerable": self.answerable_metrics.as_dict(top_k=self.top_k),
                "ambiguous": self.ambiguous_metrics.as_dict(top_k=self.top_k),
                "unanswerable": {
                    "case_count": self.unanswerable_case_count,
                    "with_results": self.unanswerable_with_results_count,
                    "retrieval_rate": round(
                        self.unanswerable_with_results_count
                        / self.unanswerable_case_count,
                        4,
                    )
                    if self.unanswerable_case_count
                    else 0.0,
                },
                "out_of_domain": {
                    "case_count": self.out_of_domain_case_count,
                    "with_results": self.out_of_domain_with_results_count,
                    "retrieval_rate": round(
                        self.out_of_domain_with_results_count
                        / self.out_of_domain_case_count,
                        4,
                    )
                    if self.out_of_domain_case_count
                    else 0.0,
                },
            },
            "cases": [
                {
                    "case_id": case.case_id,
                    "question": case.question,
                    "answerability": case.answerability,
                    "hit": case.hit if case.recall_at_k is not None else None,
                    "first_relevant_rank": case.first_relevant_rank,
                    "retrieved_chunk_ids": case.retrieved_chunk_ids,
                    "retrieved_sources": case.retrieved_sources,
                    "retrieval_diagnostics": case.retrieval_diagnostics,
                    "relevant_chunk_count": case.relevant_chunk_count,
                    "retrieved_relevant_count": case.retrieved_relevant_count,
                    "mrr": (
                        round(case.reciprocal_rank, 4)
                        if case.reciprocal_rank is not None
                        else None
                    ),
                    f"recall_at_{self.top_k}": (
                        round(case.recall_at_k, 4)
                        if case.recall_at_k is not None
                        else None
                    ),
                    f"precision_at_{self.top_k}": (
                        round(case.precision_at_k, 4)
                        if case.precision_at_k is not None
                        else None
                    ),
                    f"ndcg_at_{self.top_k}": (
                        round(case.ndcg_at_k, 4)
                        if case.ndcg_at_k is not None
                        else None
                    ),
                    "latency_ms": round(case.latency_ms, 2),
                }
                for case in self.cases
            ],
        }

    def as_markdown(self) -> str:
        lines = ["# Retrieval evaluation", ""]
        if self.configuration is not None:
            config = self.configuration
            mode = config.get("retrieval_mode", "unspecified")
            model = config.get("embedding_model") or "none"
            lines.extend(
                [
                    f"- Retrieval mode: **{mode}**",
                    f"- Embedding model: **{model}**",
                ]
            )
            if "vector_weight" in config and "bm25_weight" in config:
                rrf_k = config.get("rrf_k")
                if rrf_k is not None:
                    lines.append(
                        f"- RRF weights: **vector={config['vector_weight']}, "
                        f"BM25={config['bm25_weight']}, k={rrf_k}**"
                    )
                else:
                    lines.append(
                        f"- Mode weights: **vector={config['vector_weight']}, "
                        f"BM25={config['bm25_weight']}**"
                    )
            if "chunk_size" in config and "chunk_overlap" in config:
                lines.append(
                    f"- Chunking: **{config['chunk_size']}** characters, "
                    f"**{config['chunk_overlap']}** overlap"
                )
            if "top_k" in config:
                lines.append(f"- Configured top K: **{config['top_k']}**")
            if "benchmark_schema_version" in config:
                lines.append(
                    f"- Benchmark schema: **{config['benchmark_schema_version']}** "
                    f"({config.get('benchmark_case_count', 'unknown')} cases)"
                )
            corpus_files = config.get("corpus_files")
            if corpus_files:
                files = ", ".join(
                    f"{source['filename']} ({source['sha256']})"
                    for source in corpus_files
                )
                lines.append(f"- Corpus files: {files}")
            lines.append("")
        lines.extend(
            [
                f"- Cases: **{len(self.cases)}**",
                "- Scored cases: "
                f"**{self.answerable_metrics.case_count + self.ambiguous_metrics.case_count}** "
                f"(answerable: {self.answerable_metrics.case_count}; "
                f"ambiguous: {self.ambiguous_metrics.case_count}; "
                f"unsupported excluded: {self.unanswerable_case_count}; "
                f"out-of-domain excluded: {self.out_of_domain_case_count})",
                f"- Hit rate@{self.top_k}: **{self.hit_rate:.1%}**",
                f"- MRR: **{self.mean_reciprocal_rank:.3f}**",
                f"- Precision@{self.top_k}: **{self.mean_precision_at_k:.3f}**",
                f"- Recall@{self.top_k}: **{self.mean_recall_at_k:.3f}**",
                f"- nDCG@{self.top_k}: **{self.mean_ndcg_at_k:.3f}**",
                f"- Mean search latency: **{self.mean_latency_ms:.1f} ms**",
                "- Latency measures `retriever.search` only, includes query embedding performed "
                "inside search, excludes index construction, and is averaged over all cases.",
                "",
                "## Metrics by answerability",
                "",
                "| Group | Cases | Hit rate | MRR | Precision | Recall | nDCG |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, metrics in (
            ("Answerable", self.answerable_metrics),
            ("Ambiguous", self.ambiguous_metrics),
        ):
            lines.append(
                f"| {label} | {metrics.case_count} | {metrics.hit_rate:.1%} | "
                f"{metrics.mean_reciprocal_rank:.3f} | "
                f"{metrics.mean_precision_at_k:.3f} | "
                f"{metrics.mean_recall_at_k:.3f} | {metrics.mean_ndcg_at_k:.3f} |"
            )
        lines.extend(
            [
                "",
                "| Case | Type | Hit | First relevant rank | Precision | Recall | nDCG | Sources |",
                "|---|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for case in self.cases:
            sources = ", ".join(case.retrieved_sources[:3]) or "—"
            hit = "—" if case.recall_at_k is None else ("yes" if case.hit else "no")
            rank = case.first_relevant_rank or "—"
            precision = (
                "—"
                if case.precision_at_k is None
                else f"{case.precision_at_k:.3f}"
            )
            recall = (
                "—" if case.recall_at_k is None else f"{case.recall_at_k:.3f}"
            )
            ndcg = "—" if case.ndcg_at_k is None else f"{case.ndcg_at_k:.3f}"
            lines.append(
                f"| {case.case_id} | {case.answerability} | {hit} | {rank} | "
                f"{precision} | {recall} | {ndcg} | {sources} |"
            )
        lines.extend(
            [
                "",
                "## Non-answerable retrieval coverage",
                "",
                "| Group | Cases | Returned results | Retrieval rate |",
                "|---|---:|---:|---:|",
                f"| Unsupported | {self.unanswerable_case_count} | "
                f"{self.unanswerable_with_results_count} | "
                f"{self.unanswerable_with_results_count / self.unanswerable_case_count:.1%}"
                if self.unanswerable_case_count
                else "| Unsupported | 0 | 0 | 0.0% |",
                f"| Out of domain | {self.out_of_domain_case_count} | "
                f"{self.out_of_domain_with_results_count} | "
                f"{self.out_of_domain_with_results_count / self.out_of_domain_case_count:.1%}"
                if self.out_of_domain_case_count
                else "| Out of domain | 0 | 0 | 0.0% |",
                "",
                "## Per-result retrieval diagnostics",
                "",
                "| Case | Rank | Labeled relevant | Chunk ID | BM25 rank | "
                "BM25 raw score | Dense rank | Dense similarity | Fused RRF score |",
                "|---|---:|:---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for case in self.cases:
            for diagnostic in case.retrieval_diagnostics:
                bm25_rank = diagnostic["bm25_rank"]
                bm25_score = diagnostic["bm25_score"]
                dense_rank = diagnostic["dense_rank"]
                dense_similarity = diagnostic["dense_similarity"]
                fused_rrf_score = diagnostic["fused_rrf_score"]
                bm25_rank_value = str(bm25_rank) if bm25_rank is not None else "—"
                bm25_value = f"{bm25_score:.8f}" if bm25_score is not None else "—"
                dense_rank_value = str(dense_rank) if dense_rank is not None else "—"
                dense_value = (
                    f"{dense_similarity:.8f}"
                    if dense_similarity is not None
                    else "—"
                )
                rrf_value = (
                    f"{fused_rrf_score:.8f}"
                    if fused_rrf_score is not None
                    else "—"
                )
                lines.append(
                    f"| {case.case_id} | {diagnostic['rank']} | "
                    f"{'yes' if diagnostic['labeled_relevant'] else 'no'} | "
                    f"`{diagnostic['chunk_id']}` | {bm25_rank_value} | "
                    f"{bm25_value} | {dense_rank_value} | {dense_value} | {rrf_value} |"
                )
        lines.extend(
            [
                "",
                "BM25 scores and dense similarities are retrieval signals, not "
                "calibrated confidence values. Fused RRF scores are rank-based.",
            ]
        )
        return "\n".join(lines)


def _validate_case(case: EvaluationCase) -> None:
    if not isinstance(case.case_id, str) or not case.case_id.strip():
        raise ValueError("evaluation case id must not be empty")
    if not isinstance(case.question, str) or not case.question.strip():
        raise ValueError(f"case {case.case_id!r} has an empty question")
    if not isinstance(case.answerability, str) or case.answerability not in _EXPECTED_ACTIONS:
        raise ValueError(f"case {case.case_id!r} has invalid answerability")
    for chunk_id, grade in case.relevant_chunks.items():
        if not isinstance(chunk_id, str) or not chunk_id or chunk_id != chunk_id.strip():
            raise ValueError(f"case {case.case_id!r} has an invalid relevant chunk ID")
        if isinstance(grade, bool) or not isinstance(grade, int) or grade not in (1, 2, 3):
            raise ValueError(
                f"case {case.case_id!r} has invalid relevance grade for {chunk_id!r}"
            )
    if case.answerability in {"unanswerable", "out_of_domain"} and case.relevant_chunks:
        raise ValueError(
            f"non-answerable case {case.case_id!r} must have no relevance labels"
        )
    if case.answerability in {"answerable", "ambiguous"} and not case.relevant_chunks:
        raise ValueError(f"case {case.case_id!r} requires at least one relevance label")


def load_evaluation_benchmark(path: str | Path) -> EvaluationBenchmark:
    """Load and validate the versioned, chunk-ID-labelled benchmark schema."""

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("benchmark must be a JSON object")
    if raw.get("schema_version") not in {"1.0", "1.1"}:
        raise ValueError("unsupported benchmark schema_version; expected '1.0' or '1.1'")

    chunk_size = raw.get("chunk_size")
    chunk_overlap = raw.get("chunk_overlap")
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size <= 0
        or isinstance(chunk_overlap, bool)
        or not isinstance(chunk_overlap, int)
        or chunk_overlap < 0
        or chunk_overlap >= chunk_size
    ):
        raise ValueError("benchmark chunk_size/chunk_overlap values are invalid")

    fixture_location = raw.get("fixture_location")
    if not isinstance(fixture_location, str) or not fixture_location.strip():
        raise ValueError("benchmark fixture_location must be a non-empty path")

    raw_corpus = raw.get("corpus_files")
    if not isinstance(raw_corpus, list) or not raw_corpus:
        raise ValueError("benchmark corpus_files must be a non-empty list")
    corpus_files: list[CorpusFile] = []
    filenames: set[str] = set()
    for item in raw_corpus:
        if not isinstance(item, dict):
            raise ValueError("each corpus_files entry must be an object")
        filename = item.get("filename")
        digest = item.get("sha256")
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("corpus filename must be a non-empty path")
        if filename in filenames:
            raise ValueError(f"duplicate corpus filename: {filename}")
        if (
            not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        ):
            raise ValueError(f"corpus file {filename!r} must have a full SHA-256 hash")
        filenames.add(filename)
        corpus_files.append(CorpusFile(filename=filename, sha256=digest))
    if fixture_location not in filenames:
        raise ValueError("fixture_location must name a file in corpus_files")

    raw_cases = raw.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError("benchmark cases must be a list")
    cases: list[EvaluationCase] = []
    case_ids: set[str] = set()
    for index, item in enumerate(raw_cases, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"case {index} must be an object")
        case_id = item.get("id")
        question = item.get("question")
        answerability = item.get("answerability")
        expected_action = item.get("expected_action")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"case {index} has an empty or invalid id")
        if case_id in case_ids:
            raise ValueError(f"duplicate evaluation case id: {case_id}")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"case {case_id!r} has an empty or invalid question")
        if not isinstance(answerability, str) or answerability not in _EXPECTED_ACTIONS:
            raise ValueError(f"case {case_id!r} has invalid answerability")
        if expected_action != _EXPECTED_ACTIONS[answerability]:
            raise ValueError(
                f"case {case_id!r} expected_action does not match answerability"
            )
        tags = item.get("tags")
        required_facts = item.get("required_facts")
        reference_answer = item.get("reference_answer")
        if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
            raise ValueError(f"case {case_id!r} tags must be a list of strings")
        if not isinstance(required_facts, list) or any(
            not isinstance(fact, str) for fact in required_facts
        ):
            raise ValueError(f"case {case_id!r} required_facts must be a list of strings")
        if not isinstance(reference_answer, str) or not reference_answer.strip():
            raise ValueError(f"case {case_id!r} reference_answer must be non-empty")
        raw_labels = item.get("relevant_chunks")
        if not isinstance(raw_labels, list):
            raise ValueError(f"case {case_id!r} relevant_chunks must be a list")
        labels: dict[str, int] = {}
        for label in raw_labels:
            if not isinstance(label, dict):
                raise ValueError(f"case {case_id!r} has an invalid relevance label")
            chunk_id = label.get("chunk_id")
            grade = label.get("relevance")
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError(f"case {case_id!r} has an empty or invalid chunk ID")
            if chunk_id in labels:
                raise ValueError(
                    f"case {case_id!r} has duplicate relevance label {chunk_id!r}"
                )
            if (
                isinstance(grade, bool)
                or not isinstance(grade, int)
                or grade not in (1, 2, 3)
            ):
                raise ValueError(
                    f"case {case_id!r} has invalid relevance grade for {chunk_id!r}"
                )
            labels[chunk_id] = grade
        case = EvaluationCase(
            case_id=case_id,
            question=question,
            relevant_chunks=labels,
            answerability=answerability,
        )
        _validate_case(case)
        case_ids.add(case_id)
        cases.append(case)

    return EvaluationBenchmark(
        schema_version=raw["schema_version"],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        fixture_location=fixture_location,
        corpus_files=tuple(corpus_files),
        cases=tuple(cases),
    )


def load_evaluation_cases(path: str | Path) -> list[EvaluationCase]:
    """Compatibility wrapper returning cases from the new benchmark schema."""

    return list(load_evaluation_benchmark(path).cases)


def validate_corpus_file_hashes(
    benchmark: EvaluationBenchmark, root: str | Path
) -> None:
    """Verify every benchmark corpus file against its recorded SHA-256 digest."""

    root_path = Path(root).resolve()
    for source in benchmark.corpus_files:
        path = (root_path / source.filename).resolve()
        try:
            path.relative_to(root_path)
        except ValueError as error:
            raise ValueError(f"corpus path escapes benchmark root: {source.filename}") from error
        if not path.is_file():
            raise ValueError(f"benchmark corpus file does not exist: {source.filename}")
        try:
            digest = canonical_text_sha256(path.read_bytes())
        except UnicodeDecodeError as error:
            raise ValueError(
                f"benchmark corpus file is not valid UTF-8 text: {source.filename}"
            ) from error
        if digest != source.sha256:
            raise ValueError(
                f"SHA-256 mismatch for {source.filename}: expected {source.sha256}, "
                f"found {digest}"
            )


def validate_relevance_labels(
    cases: Iterable[EvaluationCase], corpus_chunk_ids: Iterable[str]
) -> None:
    """Reject labels that do not refer to a chunk in the indexed corpus."""

    case_list = list(cases)
    corpus_ids = list(corpus_chunk_ids)
    if any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in corpus_ids):
        raise ValueError("corpus contains an invalid chunk ID")
    if len(corpus_ids) != len(set(corpus_ids)):
        raise ValueError("corpus contains duplicate chunk IDs")
    known_ids = set(corpus_ids)
    for case in case_list:
        _validate_case(case)
        unknown = set(case.relevant_chunks) - known_ids
        if unknown:
            chunk_id = sorted(unknown)[0]
            raise ValueError(
                f"case {case.case_id!r} references unknown corpus chunk ID {chunk_id!r}"
            )


def _ndcg_at_k(relevance: Mapping[str, int], retrieved_ids: list[str], top_k: int) -> float:
    def discounted_gain(grades: Iterable[int]) -> float:
        return sum(
            (2**grade - 1) / math.log2(rank + 1)
            for rank, grade in enumerate(grades, start=1)
        )

    actual = sum(
        (2**relevance[chunk_id] - 1) / math.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved_ids[:top_k], start=1)
        if chunk_id in relevance
    )
    ideal = discounted_gain(sorted(relevance.values(), reverse=True)[:top_k])
    return actual / ideal if ideal else 0.0


def _summarize(results: Iterable[CaseResult]) -> MetricSummary:
    scored = [result for result in results if result.recall_at_k is not None]
    count = len(scored)
    return MetricSummary(
        case_count=count,
        hit_rate=sum(result.hit for result in scored) / count if count else 0.0,
        mean_reciprocal_rank=(
            sum(result.reciprocal_rank or 0.0 for result in scored) / count if count else 0.0
        ),
        mean_precision_at_k=(
            sum(result.precision_at_k or 0.0 for result in scored) / count
            if count
            else 0.0
        ),
        mean_recall_at_k=(
            sum(result.recall_at_k or 0.0 for result in scored) / count if count else 0.0
        ),
        mean_ndcg_at_k=(
            sum(result.ndcg_at_k or 0.0 for result in scored) / count if count else 0.0
        ),
    )


def evaluate_retrieval(
    retriever: RetrieverLike,
    cases: Iterable[EvaluationCase],
    *,
    top_k: int = 5,
    corpus_chunk_ids: Iterable[str] | None = None,
    configuration: Mapping[str, Any] | None = None,
) -> EvaluationReport:
    """Evaluate chunk-ID relevance; latency covers search(), not index construction."""

    import time

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    case_list = list(cases)
    for case in case_list:
        _validate_case(case)
    known_ids: set[str] | None = None
    if corpus_chunk_ids is not None:
        corpus_ids = list(corpus_chunk_ids)
        validate_relevance_labels(case_list, corpus_ids)
        known_ids = set(corpus_ids)

    results: list[CaseResult] = []
    latencies: list[float] = []
    for case in case_list:
        started = time.perf_counter()
        retrieved = retriever.search(case.question, top_k=top_k)
        latency_ms = (time.perf_counter() - started) * 1_000
        chunks = list(retrieved)[:top_k]
        retrieved_ids: list[str] = []
        seen_ids: set[str] = set()
        for chunk in chunks:
            chunk_id = chunk.document.metadata.get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id or chunk_id != chunk_id.strip():
                raise ValueError("retriever returned a chunk without a valid chunk_id")
            if chunk_id in seen_ids:
                raise ValueError(f"retriever returned duplicate chunk ID {chunk_id!r}")
            if known_ids is not None and chunk_id not in known_ids:
                raise ValueError(f"retriever returned unknown corpus chunk ID {chunk_id!r}")
            seen_ids.add(chunk_id)
            retrieved_ids.append(chunk_id)

        relevant = case.relevant_chunks
        matched_ids = [chunk_id for chunk_id in retrieved_ids if chunk_id in relevant]
        first_relevant_rank = (
            retrieved_ids.index(matched_ids[0]) + 1 if matched_ids else None
        )
        is_scored = case.answerability in {"answerable", "ambiguous"}
        reciprocal_rank = (
            1 / first_relevant_rank if first_relevant_rank else 0.0
        ) if is_scored else None
        precision = len(matched_ids) / top_k if is_scored else None
        recall = len(matched_ids) / len(relevant) if is_scored else None
        ndcg = _ndcg_at_k(relevant, retrieved_ids, top_k) if is_scored else None
        retrieval_mode = (
            configuration.get("retrieval_mode") if configuration is not None else None
        )
        diagnostics = [
            {
                "rank": rank,
                "chunk_id": chunk.document.metadata["chunk_id"],
                "labeled_relevant": chunk.document.metadata["chunk_id"] in relevant,
                "bm25_rank": chunk.bm25_rank,
                "bm25_score": (
                    round(float(chunk.bm25_score), 8)
                    if chunk.bm25_rank is not None
                    else None
                ),
                "dense_rank": chunk.vector_rank,
                "dense_similarity": (
                    round(float(chunk.dense_similarity), 8)
                    if chunk.dense_similarity is not None
                    else None
                ),
                "retrieval_score": round(float(chunk.score), 8),
                "fused_rrf_score": (
                    round(float(chunk.score), 8)
                    if retrieval_mode == "hybrid"
                    else None
                ),
            }
            for rank, chunk in enumerate(chunks, start=1)
        ]
        latencies.append(latency_ms)
        results.append(
            CaseResult(
                case_id=case.case_id,
                question=case.question,
                answerability=case.answerability,
                hit=first_relevant_rank is not None,
                first_relevant_rank=first_relevant_rank,
                retrieved_chunk_ids=retrieved_ids,
                retrieved_sources=[chunk.source for chunk in chunks],
                retrieval_diagnostics=diagnostics,
                relevant_chunk_count=len(relevant),
                retrieved_relevant_count=len(matched_ids),
                reciprocal_rank=reciprocal_rank,
                precision_at_k=precision,
                recall_at_k=recall,
                ndcg_at_k=ndcg,
                latency_ms=latency_ms,
            )
        )

    answerable_metrics = _summarize(
        result for result in results if result.answerability == "answerable"
    )
    ambiguous_metrics = _summarize(
        result for result in results if result.answerability == "ambiguous"
    )
    overall_metrics = _summarize(results)
    unanswerable_count = sum(
        result.answerability == "unanswerable" for result in results
    )
    unanswerable_with_results_count = sum(
        result.answerability == "unanswerable" and bool(result.retrieved_chunk_ids)
        for result in results
    )
    out_of_domain_count = sum(
        result.answerability == "out_of_domain" for result in results
    )
    out_of_domain_with_results_count = sum(
        result.answerability == "out_of_domain" and bool(result.retrieved_chunk_ids)
        for result in results
    )
    return EvaluationReport(
        cases=results,
        top_k=top_k,
        hit_rate=overall_metrics.hit_rate,
        mean_reciprocal_rank=overall_metrics.mean_reciprocal_rank,
        mean_precision_at_k=overall_metrics.mean_precision_at_k,
        mean_recall_at_k=overall_metrics.mean_recall_at_k,
        mean_ndcg_at_k=overall_metrics.mean_ndcg_at_k,
        mean_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
        answerable_metrics=answerable_metrics,
        ambiguous_metrics=ambiguous_metrics,
        unanswerable_case_count=unanswerable_count,
        unanswerable_with_results_count=unanswerable_with_results_count,
        out_of_domain_case_count=out_of_domain_count,
        out_of_domain_with_results_count=out_of_domain_with_results_count,
        configuration=configuration,
    )


def citation_metrics(answer: str, sources: list[dict[str, Any]]) -> dict[str, float | int]:
    """Measure whether generated citations refer to retrieved source labels."""

    labels = re.findall(r"\[S(\d+)\]", answer)
    valid_labels = {str(index) for index in range(1, len(sources) + 1)}
    valid = [label for label in labels if label in valid_labels]
    unique_valid = set(valid)
    return {
        "citation_count": len(labels),
        "valid_citation_count": len(valid),
        "citation_precision": len(valid) / len(labels) if labels else 0.0,
        "source_coverage": len(unique_valid) / len(sources) if sources else 0.0,
    }
