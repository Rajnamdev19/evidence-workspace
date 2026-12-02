"""Mode-specific retrieval and evidence-sufficiency calibration.

Calibration inputs contain numeric retrieval diagnostics and reviewed labels,
not query text or document content.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .config import Settings
from .retrieval import HybridRetriever, RetrievedChunk, _tokenize

SCHEMA_VERSION = "1.2"
FEATURE_VERSION = "1"
INTENTS = {"answerable", "ambiguous", "unsupported", "out_of_domain"}
SPLITS = {"train", "calibration", "test"}
UNCERTAINTY_METHOD = "one-sided-exact-binomial-group-failure-v1"
CONFIDENCE_LEVEL = 0.95
MIN_INDEPENDENT_GROUPS = 20

QUERY_FEATURES = (
    "retrieved_fraction",
    "bm25_top_score",
    "bm25_score_gap",
    "bm25_score_mean",
    "bm25_score_std",
    "dense_top_similarity",
    "dense_similarity_gap",
    "dense_similarity_mean",
    "dense_similarity_std",
    "rrf_top_score",
    "rrf_score_gap",
    "rrf_score_mean",
    "rrf_score_std",
    "candidate_agreement",
    "query_term_coverage_top1",
    "query_term_coverage_topk",
    "idf_term_coverage_top1",
    "idf_term_coverage_topk",
    "query_component_count",
    "query_component_coverage",
)

PASSAGE_FEATURES = (
    "bm25_score",
    "bm25_reciprocal_rank",
    "dense_similarity",
    "dense_reciprocal_rank",
    "rrf_score",
    "candidate_agreement",
    "query_term_coverage",
    "idf_term_coverage",
)

_COMPONENT_SPLIT = re.compile(r"\b(?:and|or|but)\b|[?;]", re.IGNORECASE)


class AbstentionError(ValueError):
    """Raised when calibration data or an artifact is unsafe to use."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def signature_digest(signature: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(signature).encode("utf-8")).hexdigest()


def calibration_artifact_digest(payload: bytes) -> str:
    """Return the externally pinned SHA-256 digest for exact artifact bytes."""

    return hashlib.sha256(payload).hexdigest()


def retrieval_signature(
    retriever: HybridRetriever,
    settings: Settings,
    *,
    embedding_model_override: str | None = None,
    chunk_size_override: int | None = None,
    chunk_overlap_override: int | None = None,
) -> dict[str, Any]:
    """Return the configuration that an enforced artifact must match."""

    vector_available = (
        retriever.vector_store is not None and retriever.vector_error is None
    )
    if not vector_available or retriever.vector_weight == 0:
        mode = "bm25"
        embedding_model = None
        vector_weight, bm25_weight = 0.0, 1.0
    elif retriever.bm25_weight == 0:
        mode = "dense"
        embedding_model = embedding_model_override or settings.embeddings_model
        vector_weight, bm25_weight = 1.0, 0.0
    else:
        mode = "hybrid"
        embedding_model = embedding_model_override or settings.embeddings_model
        vector_weight = float(retriever.vector_weight)
        bm25_weight = float(retriever.bm25_weight)
    return {
        "feature_version": FEATURE_VERSION,
        "mode": mode,
        "embedding_model": embedding_model,
        "top_k": settings.top_k,
        "chunk_size": chunk_size_override or settings.chunk_size,
        "chunk_overlap": (
            settings.chunk_overlap
            if chunk_overlap_override is None
            else chunk_overlap_override
        ),
        "vector_weight": vector_weight,
        "bm25_weight": bm25_weight,
        "rrf_k": int(retriever.rrf_k),
        "bm25_implementation": "rank_bm25.BM25Okapi",
        "dense_metric": (
            "normalized-inner-product" if mode != "bm25" else None
        ),
    }


def _finite(value: float | int | None) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool):
        raise AbstentionError("retrieval diagnostics must be numeric, not boolean")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AbstentionError("retrieval diagnostics must be finite numbers") from exc
    if not math.isfinite(result):
        raise AbstentionError("retrieval diagnostics must be finite numbers")
    return result


def _artifact_number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AbstentionError("calibration artifact values must be numeric")
    return _finite(value)


def _score_summary(values: Sequence[float]) -> tuple[float, float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0, 0.0
    ordered = sorted(values, reverse=True)
    return (
        ordered[0],
        ordered[0] - ordered[1] if len(ordered) > 1 else 0.0,
        float(np.mean(values)),
        float(np.std(values)),
    )


def _term_coverage(
    query_tokens: set[str],
    document_tokens: set[str],
    idf: Mapping[str, float],
) -> tuple[float, float]:
    if not query_tokens:
        return 0.0, 0.0
    exact = len(query_tokens & document_tokens) / len(query_tokens)
    weights = {token: max(0.0, _finite(idf.get(token))) for token in query_tokens}
    total_weight = sum(weights.values())
    if total_weight:
        informative = sum(weights[token] for token in query_tokens & document_tokens)
        return exact, informative / total_weight
    return exact, exact


def extract_retrieval_signals(
    query: str,
    chunks: Sequence[RetrievedChunk],
    *,
    mode: str,
    bm25_idf: Mapping[str, float],
    top_k: int,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Build privacy-safe numeric features for a query and its retrieved passages."""

    if mode not in {"bm25", "dense", "hybrid"}:
        raise AbstentionError(f"unsupported retrieval mode: {mode!r}")
    if top_k < 1:
        raise AbstentionError("top_k must be positive")

    query_tokens = set(_tokenize(query))
    docs = list(chunks[:top_k])
    tokenized_docs = [set(_tokenize(chunk.document.page_content)) for chunk in docs]
    bm25_scores = [
        _finite(chunk.bm25_score)
        for chunk in docs
        if chunk.bm25_rank is not None
    ]
    dense_scores = [
        _finite(chunk.dense_similarity)
        for chunk in docs
        if chunk.dense_similarity is not None
    ]
    rrf_scores = [_finite(chunk.score) for chunk in docs] if mode == "hybrid" else []
    bm25_top, bm25_gap, bm25_mean, bm25_std = _score_summary(bm25_scores)
    dense_top, dense_gap, dense_mean, dense_std = _score_summary(dense_scores)
    rrf_top, rrf_gap, rrf_mean, rrf_std = _score_summary(rrf_scores)
    candidate_agreement = (
        sum(
            chunk.bm25_rank is not None and chunk.vector_rank is not None
            for chunk in docs
        )
        / len(docs)
        if docs
        else 0.0
    )

    passage_features: list[dict[str, float]] = []
    for chunk, tokens in zip(docs, tokenized_docs):
        exact, informative = _term_coverage(query_tokens, tokens, bm25_idf)
        passage_features.append(
            {
                "bm25_score": (
                    _finite(chunk.bm25_score) if chunk.bm25_rank is not None else 0.0
                ),
                "bm25_reciprocal_rank": (
                    1 / chunk.bm25_rank if chunk.bm25_rank is not None else 0.0
                ),
                "dense_similarity": _finite(chunk.dense_similarity),
                "dense_reciprocal_rank": (
                    1 / chunk.vector_rank if chunk.vector_rank is not None else 0.0
                ),
                "rrf_score": _finite(chunk.score) if mode == "hybrid" else 0.0,
                "candidate_agreement": float(
                    chunk.bm25_rank is not None and chunk.vector_rank is not None
                ),
                "query_term_coverage": exact,
                "idf_term_coverage": informative,
            }
        )

    top_tokens = tokenized_docs[0] if tokenized_docs else set()
    all_tokens = set().union(*tokenized_docs) if tokenized_docs else set()
    top_exact, top_informative = _term_coverage(query_tokens, top_tokens, bm25_idf)
    all_exact, all_informative = _term_coverage(query_tokens, all_tokens, bm25_idf)
    components = [
        set(_tokenize(part))
        for part in _COMPONENT_SPLIT.split(query)
        if len(_tokenize(part)) >= 2
    ]
    component_coverage = (
        sum(bool(component & all_tokens) for component in components) / len(components)
        if components
        else all_exact
    )
    query_features = {
        "retrieved_fraction": min(1.0, len(docs) / top_k),
        "bm25_top_score": bm25_top,
        "bm25_score_gap": bm25_gap,
        "bm25_score_mean": bm25_mean,
        "bm25_score_std": bm25_std,
        "dense_top_similarity": dense_top,
        "dense_similarity_gap": dense_gap,
        "dense_similarity_mean": dense_mean,
        "dense_similarity_std": dense_std,
        "rrf_top_score": rrf_top,
        "rrf_score_gap": rrf_gap,
        "rrf_score_mean": rrf_mean,
        "rrf_score_std": rrf_std,
        "candidate_agreement": candidate_agreement,
        "query_term_coverage_top1": top_exact,
        "query_term_coverage_topk": all_exact,
        "idf_term_coverage_top1": top_informative,
        "idf_term_coverage_topk": all_informative,
        "query_component_count": min(4, len(components)) / 4,
        "query_component_coverage": component_coverage,
    }
    return query_features, passage_features


def _feature_vector(
    values: Mapping[str, Any], names: Sequence[str], label: str
) -> list[float]:
    if set(values) != set(names):
        missing = sorted(set(names) - set(values))
        extra = sorted(set(values) - set(names))
        raise AbstentionError(
            f"{label} feature keys mismatch; missing={missing}, extra={extra}"
        )
    result = [_finite(values[name]) for name in names]
    return result


def _sigmoid(value: float) -> float:
    bounded = max(-40.0, min(40.0, value))
    return 1.0 / (1.0 + math.exp(-bounded))


def _fit_logistic(features: Sequence[Sequence[float]], labels: Sequence[int]) -> dict[str, Any]:
    matrix = np.asarray(features, dtype=np.float64)
    target = np.asarray(labels, dtype=np.float64)
    if matrix.ndim != 2 or not len(target) or matrix.shape[0] != len(target):
        raise AbstentionError("model training data must be a non-empty feature matrix")
    if set(target.tolist()) != {0.0, 1.0}:
        raise AbstentionError("each calibration head requires positive and negative labels")
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale < 1e-9] = 1.0
    normalized = (matrix - mean) / scale
    sample_weights = np.full(len(target), 1 / len(target), dtype=np.float64)
    weights = np.zeros(matrix.shape[1], dtype=np.float64)
    bias = 0.0
    regularization = 0.01
    learning_rate = 0.1
    for _ in range(2_000):
        logits = np.clip(normalized @ weights + bias, -40.0, 40.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        error = (probabilities - target) * sample_weights
        gradient = normalized.T @ error + regularization * weights
        bias_gradient = float(error.sum())
        weights -= learning_rate * gradient
        bias -= learning_rate * bias_gradient
    return {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": weights.tolist(),
        "bias": float(bias),
    }


def _logit(model: Mapping[str, Any], values: Sequence[float]) -> float:
    return float(
        np.dot(
            (np.asarray(values, dtype=np.float64) - np.asarray(model["mean"]))
            / np.asarray(model["scale"]),
            np.asarray(model["weights"]),
        )
        + float(model["bias"])
    )


def _fit_platt(logits: Sequence[float], labels: Sequence[int]) -> dict[str, float]:
    model = _fit_logistic([[value] for value in logits], labels)
    return {
        "mean": float(model["mean"][0]),
        "scale": float(model["scale"][0]),
        "weight": float(model["weights"][0]),
        "bias": float(model["bias"]),
    }


def _calibrated_probability(
    base_model: Mapping[str, Any],
    platt: Mapping[str, float],
    features: Sequence[float],
) -> float:
    raw_logit = _logit(base_model, features)
    calibrated_logit = (
        (raw_logit - float(platt["mean"])) / float(platt["scale"])
    ) * float(platt["weight"]) + float(platt["bias"])
    return _sigmoid(calibrated_logit)


def _binomial_upper_confidence_bound(
    failures: int,
    independent_groups: int,
    *,
    confidence_level: float = CONFIDENCE_LEVEL,
) -> float:
    """Exact one-sided Clopper-Pearson upper bound for independent group failures."""

    if (
        isinstance(failures, bool)
        or isinstance(independent_groups, bool)
        or not isinstance(failures, int)
        or not isinstance(independent_groups, int)
        or independent_groups < 1
        or not 0 <= failures <= independent_groups
        or not 0 < confidence_level < 1
    ):
        raise AbstentionError("invalid independent-group confidence-bound inputs")
    if failures == independent_groups:
        return 1.0
    alpha = 1 - confidence_level
    if failures == 0:
        return -math.expm1(math.log(alpha) / independent_groups)

    def binomial_cdf_at_failures(probability: float) -> float:
        if probability <= 0:
            return 1.0
        if probability >= 1:
            return 0.0
        log_terms = [
            math.lgamma(independent_groups + 1)
            - math.lgamma(count + 1)
            - math.lgamma(independent_groups - count + 1)
            + count * math.log(probability)
            + (independent_groups - count) * math.log1p(-probability)
            for count in range(failures + 1)
        ]
        maximum = max(log_terms)
        return math.exp(maximum) * sum(
            math.exp(value - maximum) for value in log_terms
        )

    lower, upper = 0.0, 1.0
    for _ in range(80):
        midpoint = (lower + upper) / 2
        if binomial_cdf_at_failures(midpoint) > alpha:
            lower = midpoint
        else:
            upper = midpoint
    return upper


def _group_failure_counts(
    outcomes: Sequence[bool],
    group_ids: Sequence[str],
    *,
    metric_name: str,
) -> tuple[int, int, int]:
    if len(outcomes) != len(group_ids) or not outcomes:
        raise AbstentionError(f"{metric_name} requires aligned non-empty observations")
    unique_groups = set(group_ids)
    _require_independent_groups(unique_groups, metric_name)
    failed_groups = {
        group_id for outcome, group_id in zip(outcomes, group_ids) if outcome
    }
    return len(failed_groups), len(unique_groups), len(outcomes)


def _minimum_independent_groups(tolerance: float) -> int:
    """Groups needed for a zero-failure exact upper bound to meet a tolerance."""

    if not math.isfinite(tolerance) or not 0 < tolerance < 1:
        raise AbstentionError("error tolerance must be explicitly set between 0 and 1")
    alpha = 1 - CONFIDENCE_LEVEL
    zero_failure_sample_size = math.ceil(math.log(alpha) / math.log1p(-tolerance))
    return max(MIN_INDEPENDENT_GROUPS, zero_failure_sample_size)


def _binary_error_counts(
    probabilities: Sequence[float], labels: Sequence[int], threshold: float
) -> tuple[int, int, int, int]:
    false_accepts = false_abstentions = negatives = positives = 0
    for probability, label in zip(probabilities, labels):
        accepted = probability >= threshold
        if label:
            positives += 1
            false_abstentions += not accepted
        else:
            negatives += 1
            false_accepts += accepted
    return false_accepts, negatives, false_abstentions, positives


def _group_error_report(
    errors: Sequence[bool],
    group_ids: Sequence[str],
    *,
    metric_name: str,
) -> dict[str, float | int | str]:
    if not errors:
        raise AbstentionError(f"{metric_name} has no labeled examples")
    group_failures, group_count, case_count = _group_failure_counts(
        errors, group_ids, metric_name=metric_name
    )
    upper = _binomial_upper_confidence_bound(group_failures, group_count)
    return {
        "errors": sum(errors),
        "count": case_count,
        "rate": sum(errors) / case_count,
        "case_error_rate": sum(errors) / case_count,
        "group_failures": group_failures,
        "group_failure_rate": group_failures / group_count,
        "independent_group_count": group_count,
        "group_failure_upper_95": upper,
        "uncertainty_method": UNCERTAINTY_METHOD,
    }


def _group_success_report(
    successes: Sequence[bool],
    group_ids: Sequence[str],
    *,
    metric_name: str,
) -> dict[str, float | int | str]:
    if not successes:
        raise AbstentionError(f"{metric_name} has no labeled examples")
    group_failures, group_count, case_count = _group_failure_counts(
        [not success for success in successes],
        group_ids,
        metric_name=metric_name,
    )
    upper = _binomial_upper_confidence_bound(group_failures, group_count)
    return {
        "successes": sum(successes),
        "count": case_count,
        "rate": sum(successes) / case_count,
        "case_success_rate": sum(successes) / case_count,
        "group_successes": group_count - group_failures,
        "group_success_rate": (group_count - group_failures) / group_count,
        "group_success_lower_95": 1 - upper,
        "group_failures": group_failures,
        "group_failure_upper_95": upper,
        "independent_group_count": group_count,
        "uncertainty_method": UNCERTAINTY_METHOD,
    }


def _choose_threshold(
    probabilities: Sequence[float],
    labels: Sequence[int],
    group_ids: Sequence[str],
    *,
    max_false_acceptance: float,
    max_false_abstention: float,
    name: str,
) -> float:
    if len(probabilities) != len(labels) or len(labels) != len(group_ids):
        raise AbstentionError(f"{name} values and groups are not aligned")
    _require_group_support(
        labels,
        group_ids,
        name,
        minimum_negative_groups=_minimum_independent_groups(max_false_acceptance),
        minimum_positive_groups=_minimum_independent_groups(max_false_abstention),
    )
    candidates = sorted({0.0, 1.0, *(float(value) for value in probabilities)})
    valid: list[tuple[int, int, float]] = []
    for threshold in candidates:
        accepted = [float(probability) >= threshold for probability in probabilities]
        negative_rows = [index for index, label in enumerate(labels) if not label]
        positive_rows = [index for index, label in enumerate(labels) if label]
        false_acceptance = _group_error_report(
            [accepted[index] for index in negative_rows],
            [group_ids[index] for index in negative_rows],
            metric_name=f"{name} false acceptance",
        )
        false_abstention = _group_error_report(
            [not accepted[index] for index in positive_rows],
            [group_ids[index] for index in positive_rows],
            metric_name=f"{name} false abstention",
        )
        if (
            false_acceptance["group_failure_upper_95"] <= max_false_acceptance
            and false_abstention["group_failure_upper_95"] <= max_false_abstention
        ):
            valid.append(
                (
                    int(false_abstention["errors"]),
                    int(false_acceptance["errors"]),
                    threshold,
                )
            )
    if not valid:
        raise AbstentionError(
            f"{name} cannot meet configured false-acceptance and "
            "false-abstention tolerances with calibration data"
        )
    return min(valid)[2]


def _validate_signature(signature: Any) -> dict[str, Any]:
    if not isinstance(signature, dict):
        raise AbstentionError("retrieval_configuration must be an object")
    required = {
        "feature_version",
        "mode",
        "embedding_model",
        "top_k",
        "chunk_size",
        "chunk_overlap",
        "vector_weight",
        "bm25_weight",
        "rrf_k",
        "bm25_implementation",
        "dense_metric",
    }
    if set(signature) != required:
        raise AbstentionError("retrieval_configuration has an unsupported shape")
    if signature["feature_version"] != FEATURE_VERSION:
        raise AbstentionError("retrieval feature version is unsupported")
    if not isinstance(signature["mode"], str):
        raise AbstentionError("retrieval mode is invalid")
    if signature["mode"] not in {"bm25", "dense", "hybrid"}:
        raise AbstentionError("retrieval mode is invalid")
    if signature["mode"] == "bm25" and signature["embedding_model"] is not None:
        raise AbstentionError("BM25 calibration must not name an embedding model")
    if signature["mode"] != "bm25" and not signature["embedding_model"]:
        raise AbstentionError("dense calibration requires an embedding model")
    if signature["mode"] != "bm25" and not isinstance(
        signature["embedding_model"], str
    ):
        raise AbstentionError("dense calibration requires an embedding model name")
    for key in ("top_k", "chunk_size", "rrf_k"):
        if isinstance(signature[key], bool) or not isinstance(signature[key], int):
            raise AbstentionError(f"retrieval configuration {key} must be an integer")
        if signature[key] < 1:
            raise AbstentionError(f"retrieval configuration {key} must be positive")
    overlap = _artifact_number(signature["chunk_overlap"])
    vector_weight = _artifact_number(signature["vector_weight"])
    bm25_weight = _artifact_number(signature["bm25_weight"])
    if overlap < 0 or overlap >= signature["chunk_size"]:
        raise AbstentionError("retrieval configuration chunk_overlap is invalid")
    if vector_weight < 0 or bm25_weight < 0:
        raise AbstentionError("retrieval weights cannot be negative")
    if signature["mode"] == "bm25":
        if vector_weight != 0 or bm25_weight <= 0 or signature["dense_metric"] is not None:
            raise AbstentionError("BM25 retrieval configuration is inconsistent")
    elif signature["dense_metric"] != "normalized-inner-product":
        raise AbstentionError("dense retrieval configuration has an unsupported metric")
    elif signature["mode"] == "dense" and (
        vector_weight <= 0 or bm25_weight != 0
    ):
        raise AbstentionError("dense retrieval weights are inconsistent")
    elif signature["mode"] == "hybrid" and (
        vector_weight <= 0 or bm25_weight <= 0
    ):
        raise AbstentionError("hybrid retrieval weights are inconsistent")
    return signature


def _read_dataset(
    path: str | Path, expected_signature: Mapping[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    try:
        raw_bytes = Path(path).read_bytes()
        dataset = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AbstentionError(f"cannot read calibration dataset: {exc}") from exc
    if not isinstance(dataset, dict) or dataset.get("schema_version") != SCHEMA_VERSION:
        raise AbstentionError(
            f"calibration dataset schema_version must be {SCHEMA_VERSION!r}"
        )
    if dataset.get("dataset_status") != "reviewed":
        raise AbstentionError(
            "calibration dataset must be marked reviewed after human label review"
        )
    signature = _validate_signature(dataset.get("retrieval_configuration"))
    if _canonical_json(signature) != _canonical_json(dict(expected_signature)):
        raise AbstentionError("calibration dataset retrieval configuration does not match")
    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise AbstentionError("calibration dataset must contain labeled cases")
    seen_ids: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise AbstentionError("each calibration case must be an object")
        required = {
            "case_id",
            "corpus_id",
            "query_family",
            "split",
            "intent",
            "ambiguous",
            "answer_exists_in_corpus",
            "evidence_sufficient",
            "query_features",
            "passages",
        }
        if not required.issubset(case):
            raise AbstentionError(
                "calibration case is missing independent intent, ambiguity, "
                "corpus answerability, sufficiency, split, corpus, family, "
                "feature, or passage labels"
            )
        case_id = case["case_id"]
        if not isinstance(case_id, str) or not case_id or case_id in seen_ids:
            raise AbstentionError("calibration case IDs must be unique non-empty strings")
        seen_ids.add(case_id)
        if not isinstance(case["corpus_id"], str) or not case["corpus_id"]:
            raise AbstentionError(f"case {case_id!r} has no corpus_id")
        if not isinstance(case["query_family"], str) or not case["query_family"]:
            raise AbstentionError(f"case {case_id!r} has no query_family")
        if case["split"] not in SPLITS:
            raise AbstentionError(f"case {case_id!r} has an invalid split")
        if case["intent"] not in INTENTS:
            raise AbstentionError(f"case {case_id!r} has an invalid intent label")
        if any(
            not isinstance(case[name], bool)
            for name in (
                "ambiguous",
                "answer_exists_in_corpus",
                "evidence_sufficient",
            )
        ):
            raise AbstentionError(
                f"case {case_id!r} requires explicit boolean corpus-answerability, "
                "ambiguity, and evidence-sufficiency labels"
            )
        if case["ambiguous"] != (case["intent"] == "ambiguous"):
            raise AbstentionError(f"case {case_id!r} ambiguity and intent labels conflict")
        if case["intent"] == "answerable" and not case["answer_exists_in_corpus"]:
            raise AbstentionError(
                f"case {case_id!r} is answerable but has no corpus answer"
            )
        if case["intent"] in {"unsupported", "out_of_domain"} and case[
            "answer_exists_in_corpus"
        ]:
            raise AbstentionError(
                f"case {case_id!r} has a corpus answer but is labeled unsupported"
            )
        if case["intent"] in {"unsupported", "out_of_domain", "ambiguous"} and case[
            "evidence_sufficient"
        ]:
            raise AbstentionError(
                f"case {case_id!r} cannot be evidence-sufficient with this intent"
            )
        _feature_vector(case["query_features"], QUERY_FEATURES, "query")
        passages = case["passages"]
        if not isinstance(passages, list):
            raise AbstentionError(f"case {case_id!r} passages must be a list")
        if case["evidence_sufficient"] and (
            case["intent"] != "answerable"
            or not case["answer_exists_in_corpus"]
            or not passages
        ):
            raise AbstentionError(
                f"case {case_id!r} cannot be evidence-sufficient without a corpus "
                "answer and retrieved passages"
            )
        passage_ids: set[str] = set()
        has_supporting_passage = False
        for passage in passages:
            if not isinstance(passage, dict) or not {
                "chunk_id",
                "relevance",
                "features",
            }.issubset(passage):
                raise AbstentionError(f"case {case_id!r} has an invalid passage label")
            chunk_id = passage["chunk_id"]
            if not isinstance(chunk_id, str) or not chunk_id or chunk_id in passage_ids:
                raise AbstentionError(f"case {case_id!r} has invalid or duplicate chunk IDs")
            passage_ids.add(chunk_id)
            grade = passage["relevance"]
            if isinstance(grade, bool) or grade not in (0, 1, 2, 3):
                raise AbstentionError(f"case {case_id!r} has an invalid relevance grade")
            has_supporting_passage = has_supporting_passage or grade > 0
            _feature_vector(passage["features"], PASSAGE_FEATURES, "passage")
        if case["evidence_sufficient"] and not has_supporting_passage:
            raise AbstentionError(
                f"case {case_id!r} is evidence-sufficient without a supporting "
                "retrieved passage"
            )
    return signature, cases, hashlib.sha256(raw_bytes).hexdigest()


def _validate_group_splits(cases: Sequence[Mapping[str, Any]]) -> None:
    by_split: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for case in cases:
        by_split[str(case["split"])].append(case)
    if set(by_split) != SPLITS:
        raise AbstentionError("dataset must provide train, calibration, and test splits")
    corpus_sets = {
        split: {str(case["corpus_id"]) for case in rows}
        for split, rows in by_split.items()
    }
    family_sets = {
        split: {str(case["query_family"]) for case in rows}
        for split, rows in by_split.items()
    }
    for left, right in (("train", "calibration"), ("train", "test"), ("calibration", "test")):
        if corpus_sets[left] & corpus_sets[right]:
            raise AbstentionError("corpus_id values must not cross data splits")
        if family_sets[left] & family_sets[right]:
            raise AbstentionError("query_family values must not cross data splits")


def _independent_group_ids(cases: Sequence[Mapping[str, Any]]) -> list[str]:
    """Cluster cases connected by either corpus or query-family identity."""

    parents = list(range(len(cases)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    first_by_corpus: dict[str, int] = {}
    first_by_family: dict[str, int] = {}
    for index, case in enumerate(cases):
        for key, first_by_group in (
            (str(case["corpus_id"]), first_by_corpus),
            (str(case["query_family"]), first_by_family),
        ):
            previous = first_by_group.setdefault(key, index)
            union(index, previous)

    roots: dict[int, str] = {}
    return [
        roots.setdefault(find(index), f"group-{len(roots)}")
        for index in range(len(cases))
    ]


def _require_independent_groups(
    group_ids: Sequence[str], label: str, minimum: int = MIN_INDEPENDENT_GROUPS
) -> None:
    count = len(set(group_ids))
    if count < minimum:
        raise AbstentionError(
            f"{label} has {count} independent corpus/query-family groups; "
            f"at least {minimum} are required for uncertainty estimation"
        )


def _require_group_support(
    labels: Sequence[int],
    group_ids: Sequence[str],
    label: str,
    *,
    minimum_negative_groups: int = MIN_INDEPENDENT_GROUPS,
    minimum_positive_groups: int = MIN_INDEPENDENT_GROUPS,
) -> None:
    if len(labels) != len(group_ids):
        raise AbstentionError(f"{label} labels and group IDs are not aligned")
    for value, name, minimum in (
        (0, "negative", minimum_negative_groups),
        (1, "positive", minimum_positive_groups),
    ):
        support = {
            group_id
            for target, group_id in zip(labels, group_ids)
            if target == value
        }
        _require_independent_groups(support, f"{label} {name} class", minimum)


def _case_passage_rows(cases: Iterable[Mapping[str, Any]]) -> tuple[list[list[float]], list[int]]:
    features: list[list[float]] = []
    labels: list[int] = []
    for case in cases:
        for passage in case["passages"]:
            features.append(_feature_vector(passage["features"], PASSAGE_FEATURES, "passage"))
            labels.append(int(passage["relevance"] > 0))
    return features, labels


def _query_rows(
    cases: Sequence[Mapping[str, Any]], feature_names: Sequence[str]
) -> tuple[list[list[float]], list[int]]:
    return (
        [
            _feature_vector(case["query_features"], feature_names, "query")
            for case in cases
        ],
        [int(case["evidence_sufficient"]) for case in cases]
        if feature_names == QUERY_FEATURES
        else [int(case["ambiguous"]) for case in cases],
    )


def _require_both_classes(labels: Sequence[int], split: str, name: str) -> None:
    counts = Counter(labels)
    if counts[0] < 1 or counts[1] < 1:
        raise AbstentionError(f"{split} split needs both labels for {name}")
    if split == "train" and (counts[0] < 2 or counts[1] < 2):
        raise AbstentionError(f"train split needs at least two examples per {name} label")


def _case_labels(cases: Sequence[Mapping[str, Any]]) -> dict[str, list[int]]:
    return {
        "relevance": [
            int(any(passage["relevance"] > 0 for passage in case["passages"]))
            for case in cases
        ],
        "sufficiency": [int(case["evidence_sufficient"]) for case in cases],
        "ambiguity": [int(case["ambiguous"]) for case in cases],
    }


def _max_passage_probabilities(
    cases: Sequence[Mapping[str, Any]],
    base_model: Mapping[str, Any],
    platt: Mapping[str, float],
) -> list[float]:
    result: list[float] = []
    for case in cases:
        probabilities = [
            _calibrated_probability(
                base_model,
                platt,
                _feature_vector(passage["features"], PASSAGE_FEATURES, "passage"),
            )
            for passage in case["passages"]
        ]
        result.append(max(probabilities, default=0.0))
    return result


def _policy_outcome(
    case: Mapping[str, Any],
    query_relevance_score: float,
    relevant_passage_count: int,
    sufficiency_probability: float,
    ambiguity_probability: float,
    thresholds: Mapping[str, float],
) -> str:
    if ambiguity_probability >= thresholds["ambiguity"]:
        return "ambiguous"
    if (
        not case["passages"]
        or relevant_passage_count == 0
        or query_relevance_score < thresholds["query_relevance"]
        or sufficiency_probability < thresholds["sufficiency"]
    ):
        return "abstain"
    return "sufficient"


def _evaluate_policy(
    cases: Sequence[Mapping[str, Any]],
    models: Mapping[str, Any],
    thresholds: Mapping[str, float],
) -> dict[str, Any]:
    group_ids = _independent_group_ids(cases)
    _require_independent_groups(group_ids, "held-out evaluation")
    outputs: list[tuple[Mapping[str, Any], str, str]] = []
    relevance_model = models["relevance"]
    for case, group_id in zip(cases, group_ids):
        passage_probabilities = [
            _calibrated_probability(
                relevance_model["base"],
                relevance_model["platt"],
                _feature_vector(passage["features"], PASSAGE_FEATURES, "passage"),
            )
            for passage in case["passages"]
        ]
        relevance = max(passage_probabilities, default=0.0)
        relevant_passage_count = sum(
            probability >= thresholds["passage_relevance"]
            for probability in passage_probabilities
        )
        sufficiency = _calibrated_probability(
            models["sufficiency"]["base"],
            models["sufficiency"]["platt"],
            _feature_vector(case["query_features"], QUERY_FEATURES, "query"),
        )
        ambiguity = _calibrated_probability(
            models["ambiguity"]["base"],
            models["ambiguity"]["platt"],
            _feature_vector(case["query_features"], QUERY_FEATURES, "query"),
        )
        outputs.append(
            (
                case,
                _policy_outcome(
                    case,
                    relevance,
                    relevant_passage_count,
                    sufficiency,
                    ambiguity,
                    thresholds,
                ),
                group_id,
            )
        )

    negatives = [row for row in outputs if row[0]["intent"] in {"unsupported", "out_of_domain"}]
    answerable_sufficient = [
        row for row in outputs
        if row[0]["intent"] == "answerable" and row[0]["evidence_sufficient"]
    ]
    evidence_sufficient_rows = [row for row in outputs if row[0]["evidence_sufficient"]]
    evidence_insufficient_rows = [row for row in outputs if not row[0]["evidence_sufficient"]]
    ambiguous_rows = [row for row in outputs if row[0]["ambiguous"]]
    clarifications = [row for row in outputs if row[1] == "ambiguous"]

    def error_report(
        rows: Sequence[tuple[Mapping[str, Any], str, str]],
        predicate: Callable[[Mapping[str, Any], str], bool],
        metric_name: str,
    ) -> dict[str, float | int | str]:
        return _group_error_report(
            [predicate(case, outcome) for case, outcome, _ in rows],
            [group_id for _, _, group_id in rows],
            metric_name=metric_name,
        )

    def success_report(
        rows: Sequence[tuple[Mapping[str, Any], str, str]],
        predicate: Callable[[Mapping[str, Any], str], bool],
        metric_name: str,
    ) -> dict[str, float | int | str]:
        return _group_success_report(
            [predicate(case, outcome) for case, outcome, _ in rows],
            [group_id for _, _, group_id in rows],
            metric_name=metric_name,
        )

    per_corpus: dict[str, Any] = {}
    for corpus_id in sorted({str(case["corpus_id"]) for case, _, _ in outputs}):
        rows = [
            (case, outcome, group_id)
            for case, outcome, group_id in outputs
            if case["corpus_id"] == corpus_id
        ]
        corpus_negative = [
            row for row in rows
            for case, outcome, _ in [row]
            if case["intent"] in {"unsupported", "out_of_domain"}
        ]
        corpus_positive = [
            row for row in rows
            for case, outcome, _ in [row]
            if case["intent"] == "answerable" and case["evidence_sufficient"]
        ]
        corpus_evidence_sufficient = [
            row for row in rows
            for case, _, _ in [row]
            if case["evidence_sufficient"]
        ]
        corpus_evidence_insufficient = [
            row for row in rows
            for case, _, _ in [row]
            if not case["evidence_sufficient"]
        ]
        corpus_ambiguous = [row for row in rows if row[0]["ambiguous"]]
        corpus_clarifications = [
            row for row in rows if row[1] == "ambiguous"
        ]

        def raw_rate(
            selected_rows: Sequence[tuple[Mapping[str, Any], str, str]],
            predicate: Callable[[Mapping[str, Any], str], bool],
        ) -> dict[str, int | float]:
            successes = sum(predicate(case, outcome) for case, outcome, _ in selected_rows)
            return {
                "successes": successes,
                "count": len(selected_rows),
                "rate": successes / len(selected_rows) if selected_rows else 0.0,
            }

        per_corpus[corpus_id] = {
            "case_count": len(rows),
            "false_acceptance": raw_rate(
                corpus_negative, lambda _case, outcome: outcome == "sufficient"
            )
            if corpus_negative
            else None,
            "false_abstention": raw_rate(
                corpus_positive, lambda _case, outcome: outcome != "sufficient"
            )
            if corpus_positive
            else None,
            "evidence_sufficiency_false_acceptance": (
                raw_rate(
                    corpus_evidence_insufficient,
                    lambda _case, outcome: outcome == "sufficient",
                )
                if corpus_evidence_insufficient
                else None
            ),
            "evidence_sufficiency_false_abstention": (
                raw_rate(
                    corpus_evidence_sufficient,
                    lambda _case, outcome: outcome != "sufficient",
                )
                if corpus_evidence_sufficient
                else None
            ),
            "answerable_pass_rate": (
                raw_rate(
                    corpus_positive, lambda _case, outcome: outcome == "sufficient"
                )
                if corpus_positive
                else None
            ),
            "selective_coverage": raw_rate(
                rows, lambda _case, outcome: outcome == "sufficient"
            ),
            "clarification_precision": (
                raw_rate(
                    corpus_clarifications,
                    lambda case, outcome: (
                        case["ambiguous"] and outcome == "ambiguous"
                    ),
                )
                if corpus_clarifications
                else None
            ),
            "clarification_recall": (
                raw_rate(
                    corpus_ambiguous,
                    lambda case, outcome: (
                        case["ambiguous"] and outcome == "ambiguous"
                    ),
                )
                if corpus_ambiguous
                else None
            ),
        }
    false_acceptance = error_report(
        negatives, lambda _case, outcome: outcome == "sufficient", "false acceptance"
    )
    false_abstention = error_report(
        answerable_sufficient,
        lambda _case, outcome: outcome != "sufficient",
        "false abstention",
    )
    evidence_false_acceptance = error_report(
        evidence_insufficient_rows,
        lambda _case, outcome: outcome == "sufficient",
        "evidence-sufficiency false acceptance",
    )
    evidence_false_abstention = error_report(
        evidence_sufficient_rows,
        lambda _case, outcome: outcome != "sufficient",
        "evidence-sufficiency false abstention",
    )
    clarification_precision = (
        success_report(
            clarifications,
            lambda case, outcome: case["ambiguous"] and outcome == "ambiguous",
            "clarification precision",
        )
        if clarifications
        else None
    )
    clarification_recall = success_report(
        ambiguous_rows,
        lambda case, outcome: case["ambiguous"] and outcome == "ambiguous",
        "clarification recall",
    )
    answerable_pass = success_report(
        answerable_sufficient,
        lambda _case, outcome: outcome == "sufficient",
        "answerable pass rate",
    )
    selective_coverage = success_report(
        outputs,
        lambda _case, outcome: outcome == "sufficient",
        "selective coverage",
    )
    return {
        "case_count": len(outputs),
        "independent_group_count": len(set(group_ids)),
        "false_acceptance": false_acceptance,
        "false_acceptance_by_intent": {
            intent: error_report(
                [
                    row for row in outputs if row[0]["intent"] == intent
                ],
                lambda _case, outcome: outcome == "sufficient",
                f"{intent} false acceptance",
            )
            for intent in ("unsupported", "out_of_domain")
        },
        "false_abstention": false_abstention,
        "evidence_sufficiency_false_acceptance": evidence_false_acceptance,
        "evidence_sufficiency_false_abstention": evidence_false_abstention,
        "answerable_pass_rate": answerable_pass["rate"],
        "answerable_pass_rate_interval": answerable_pass,
        "selective_coverage": selective_coverage["rate"],
        "selective_coverage_interval": selective_coverage,
        "clarification_precision": (
            clarification_precision["rate"] if clarification_precision else 0.0
        ),
        "clarification_recall": clarification_recall["rate"],
        "irrelevant_excerpt_presentation_rate": false_acceptance["rate"],
        "irrelevant_excerpt_presentation_interval": (
            false_acceptance
        ),
        "per_corpus": per_corpus,
        "intent_counts": dict(Counter(str(case["intent"]) for case, _, _ in outputs)),
        "clarification_precision_interval": clarification_precision,
        "clarification_recall_interval": clarification_recall,
    }


def _validate_error_metric(
    report: Any, *, name: str, tolerance: float
) -> None:
    if not isinstance(report, dict):
        raise AbstentionError(f"calibration artifact is missing {name} metrics")
    errors = report.get("errors")
    count = report.get("count")
    if (
        isinstance(errors, bool)
        or not isinstance(errors, int)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count < 1
        or not 0 <= errors <= count
    ):
        raise AbstentionError(f"calibration artifact has invalid {name} counts")
    group_count = report.get("independent_group_count")
    if (
        isinstance(group_count, bool)
        or not isinstance(group_count, int)
        or group_count < _minimum_independent_groups(tolerance)
        or report.get("uncertainty_method") != UNCERTAINTY_METHOD
    ):
        raise AbstentionError(
            f"calibration artifact has inadequate {name} group uncertainty"
        )
    rate = _artifact_number(report.get("rate"))
    group_failures = report.get("group_failures")
    group_rate = _artifact_number(report.get("group_failure_rate"))
    upper = _artifact_number(report.get("group_failure_upper_95"))
    expected_rate = errors / count
    expected_group_rate = (
        group_failures / group_count
        if isinstance(group_failures, int) and not isinstance(group_failures, bool)
        else -1.0
    )
    expected_upper = (
        _binomial_upper_confidence_bound(group_failures, group_count)
        if 0 <= expected_group_rate <= 1
        else -1.0
    )
    if (
        not math.isclose(rate, expected_rate, rel_tol=1e-9, abs_tol=1e-9)
        or not math.isclose(group_rate, expected_group_rate, rel_tol=1e-9, abs_tol=1e-9)
        or not math.isclose(upper, expected_upper, rel_tol=1e-9, abs_tol=1e-9)
    ):
        raise AbstentionError(f"calibration artifact has invalid {name} group bound")
    if upper > tolerance:
        raise AbstentionError(f"calibration artifact misses the {name} tolerance")


def _validate_success_metric(
    report: Any, *, name: str, minimum: float
) -> None:
    if not isinstance(report, dict):
        raise AbstentionError(f"calibration artifact is missing {name} metrics")
    successes = report.get("successes")
    count = report.get("count")
    if (
        isinstance(successes, bool)
        or not isinstance(successes, int)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count < 1
        or not 0 <= successes <= count
    ):
        raise AbstentionError(f"calibration artifact has invalid {name} counts")
    group_count = report.get("independent_group_count")
    failure_tolerance = 1 - minimum
    if (
        isinstance(group_count, bool)
        or not isinstance(group_count, int)
        or group_count < _minimum_independent_groups(failure_tolerance)
        or report.get("uncertainty_method") != UNCERTAINTY_METHOD
    ):
        raise AbstentionError(
            f"calibration artifact has inadequate {name} group uncertainty"
        )
    rate = _artifact_number(report.get("rate"))
    group_failures = report.get("group_failures")
    group_successes = report.get("group_successes")
    group_failure_upper = _artifact_number(report.get("group_failure_upper_95"))
    group_success_lower = _artifact_number(report.get("group_success_lower_95"))
    group_success_rate = _artifact_number(report.get("group_success_rate"))
    expected_rate = successes / count
    valid_group_counts = (
        isinstance(group_failures, int)
        and not isinstance(group_failures, bool)
        and isinstance(group_successes, int)
        and not isinstance(group_successes, bool)
        and group_failures + group_successes == group_count
    )
    expected_group_upper = (
        _binomial_upper_confidence_bound(group_failures, group_count)
        if valid_group_counts
        else -1.0
    )
    if (
        not math.isclose(rate, expected_rate, rel_tol=1e-9, abs_tol=1e-9)
        or not valid_group_counts
        or not math.isclose(
            group_failure_upper, expected_group_upper, rel_tol=1e-9, abs_tol=1e-9
        )
        or not math.isclose(
            group_success_lower,
            1 - expected_group_upper,
            rel_tol=1e-9,
            abs_tol=1e-9,
        )
        or not math.isclose(
            group_success_rate,
            group_successes / group_count,
            rel_tol=1e-9,
            abs_tol=1e-9,
        )
    ):
        raise AbstentionError(f"calibration artifact has invalid {name} group bound")
    if group_success_lower < minimum:
        raise AbstentionError(f"calibration artifact misses the {name} tolerance")


def calibrate_dataset(
    path: str | Path,
    *,
    expected_signature: Mapping[str, Any],
    max_false_acceptance: float,
    max_false_abstention: float,
) -> dict[str, Any]:
    """Fit mode-specific heads and return an artifact only after held-out validation."""

    for name, value in (
        ("max_false_acceptance", max_false_acceptance),
        ("max_false_abstention", max_false_abstention),
    ):
        if not math.isfinite(value) or not 0 < value < 1:
            raise AbstentionError(f"{name} must be explicitly set between 0 and 1")
    signature, cases, data_digest = _read_dataset(path, expected_signature)
    _validate_group_splits(cases)
    splits = {
        name: [case for case in cases if case["split"] == name] for name in SPLITS
    }
    split_groups: dict[str, list[str]] = {}
    passage_group_ids: dict[str, list[str]] = {}
    minimum_fa_groups = _minimum_independent_groups(max_false_acceptance)
    minimum_fab_groups = _minimum_independent_groups(max_false_abstention)
    minimum_split_groups = max(minimum_fa_groups, minimum_fab_groups)
    for split_name, rows in splits.items():
        group_ids = _independent_group_ids(rows)
        _require_independent_groups(
            group_ids, f"{split_name} split", minimum_split_groups
        )
        split_groups[split_name] = group_ids
        intent_counts = Counter(case["intent"] for case in rows)
        if any(intent_counts[intent] < 1 for intent in INTENTS):
            raise AbstentionError(
                f"{split_name} split must include every query intent label"
            )
        for intent in INTENTS:
            _require_independent_groups(
                [
                    group_id
                    for case, group_id in zip(rows, group_ids)
                    if case["intent"] == intent
                ],
                f"{split_name} {intent}",
                minimum_split_groups,
            )
        labels = _case_labels(rows)
        for name, values in labels.items():
            _require_both_classes(values, split_name, name)
            _require_group_support(
                values,
                group_ids,
                f"{split_name} {name}",
                minimum_negative_groups=minimum_fa_groups,
                minimum_positive_groups=minimum_fab_groups,
            )
        passage_labels = [
            int(passage["relevance"] > 0)
            for case in rows
            for passage in case["passages"]
        ]
        _require_both_classes(passage_labels, split_name, "passage relevance")
        passage_groups = [
            group_id
            for case, group_id in zip(rows, group_ids)
            for _ in case["passages"]
        ]
        _require_group_support(
            passage_labels,
            passage_groups,
            f"{split_name} passage relevance",
            minimum_negative_groups=minimum_fa_groups,
            minimum_positive_groups=minimum_fab_groups,
        )
        passage_group_ids[split_name] = passage_groups

    train_cases = splits["train"]
    calibration_cases = splits["calibration"]
    test_cases = splits["test"]
    train_passages, train_relevance = _case_passage_rows(train_cases)
    calibration_passages, calibration_relevance = _case_passage_rows(calibration_cases)
    if not train_passages or not calibration_passages:
        raise AbstentionError("all splits require labeled retrieved-passage examples")
    base_models = {
        "relevance": _fit_logistic(train_passages, train_relevance),
        "sufficiency": _fit_logistic(
            *_query_rows(train_cases, QUERY_FEATURES)
        ),
        "ambiguity": _fit_logistic(
            [
                _feature_vector(case["query_features"], QUERY_FEATURES, "query")
                for case in train_cases
            ],
            [int(case["ambiguous"]) for case in train_cases],
        ),
    }

    calibration_labels = _case_labels(calibration_cases)
    models: dict[str, Any] = {}
    for name, base in base_models.items():
        if name == "relevance":
            calibration_logits = [
                _logit(base, row) for row in calibration_passages
            ]
            platt_labels = calibration_relevance
        else:
            rows, labels = _query_rows(
                calibration_cases,
                QUERY_FEATURES,
            )
            if name == "ambiguity":
                labels = [int(case["ambiguous"]) for case in calibration_cases]
            calibration_logits = [_logit(base, row) for row in rows]
            platt_labels = labels
        platt = _fit_platt(calibration_logits, platt_labels)
        models[name] = {"base": base, "platt": platt}

    calibration_relevance_probabilities = _max_passage_probabilities(
        calibration_cases, models["relevance"]["base"], models["relevance"]["platt"]
    )
    calibration_passage_probabilities = [
        _calibrated_probability(
            models["relevance"]["base"],
            models["relevance"]["platt"],
            row,
        )
        for row in calibration_passages
    ]
    calibration_query_features, _ = _query_rows(calibration_cases, QUERY_FEATURES)
    calibration_sufficiency_probabilities = [
        _calibrated_probability(
            models["sufficiency"]["base"],
            models["sufficiency"]["platt"],
            row,
        )
        for row in calibration_query_features
    ]
    calibration_ambiguity_probabilities = [
        _calibrated_probability(
            models["ambiguity"]["base"],
            models["ambiguity"]["platt"],
            row,
        )
        for row in calibration_query_features
    ]
    thresholds = {
        "passage_relevance": _choose_threshold(
            calibration_passage_probabilities,
            calibration_relevance,
            passage_group_ids["calibration"],
            max_false_acceptance=max_false_acceptance,
            max_false_abstention=max_false_abstention,
            name="passage relevance",
        ),
        "query_relevance": _choose_threshold(
            calibration_relevance_probabilities,
            calibration_labels["relevance"],
            split_groups["calibration"],
            max_false_acceptance=max_false_acceptance,
            max_false_abstention=max_false_abstention,
            name="query relevance",
        ),
        "sufficiency": _choose_threshold(
            calibration_sufficiency_probabilities,
            calibration_labels["sufficiency"],
            split_groups["calibration"],
            max_false_acceptance=max_false_acceptance,
            max_false_abstention=max_false_abstention,
            name="evidence sufficiency",
        ),
        "ambiguity": _choose_threshold(
            calibration_ambiguity_probabilities,
            calibration_labels["ambiguity"],
            split_groups["calibration"],
            max_false_acceptance=max_false_acceptance,
            max_false_abstention=max_false_abstention,
            name="ambiguity",
        ),
    }
    holdout = _evaluate_policy(test_cases, models, thresholds)
    false_acceptance = holdout["false_acceptance"]
    false_abstention = holdout["false_abstention"]
    intent_false_acceptance = holdout["false_acceptance_by_intent"]
    if (
        false_acceptance["group_failure_upper_95"] > max_false_acceptance
        or false_abstention["group_failure_upper_95"] > max_false_abstention
        or holdout["evidence_sufficiency_false_acceptance"]["group_failure_upper_95"]
        > max_false_acceptance
        or holdout["evidence_sufficiency_false_abstention"]["group_failure_upper_95"]
        > max_false_abstention
        or any(
            metrics["group_failure_upper_95"] > max_false_acceptance
            for metrics in intent_false_acceptance.values()
        )
        or holdout["clarification_precision_interval"] is None
        or holdout["clarification_recall_interval"] is None
        or holdout["clarification_precision_interval"]["group_success_lower_95"]
        < 1 - max_false_acceptance
        or holdout["clarification_recall_interval"]["group_success_lower_95"]
        < 1 - max_false_abstention
    ):
        raise AbstentionError(
            "held-out confidence bounds do not meet the configured operating tolerances"
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "validated",
        "retrieval_configuration": signature,
        "retrieval_signature": signature_digest(signature),
        "feature_version": FEATURE_VERSION,
        "uncertainty_method": UNCERTAINTY_METHOD,
        "trained_data_sha256": data_digest,
        "false_acceptance_tolerance": max_false_acceptance,
        "false_abstention_tolerance": max_false_abstention,
        "thresholds": thresholds,
        "models": models,
        "validation": {
            "passed": True,
            "split_counts": {
                split: len(rows) for split, rows in splits.items()
            },
            "split_independent_group_counts": {
                split: len(set(group_ids))
                for split, group_ids in split_groups.items()
            },
            "test": holdout,
        },
    }


def _validate_model(model: Any, feature_count: int) -> None:
    if not isinstance(model, dict) or not {"mean", "scale", "weights", "bias"} <= set(model):
        raise AbstentionError("calibration artifact contains an invalid model")
    for key in ("mean", "scale", "weights"):
        values = model[key]
        if not isinstance(values, list) or len(values) != feature_count:
            raise AbstentionError("calibration artifact model dimensions do not match")
        for value in values:
            _artifact_number(value)
    if any(_artifact_number(value) <= 0 for value in model["scale"]):
        raise AbstentionError("calibration artifact has invalid feature scales")
    _artifact_number(model["bias"])


def load_calibration_artifact(
    path: str | Path,
    expected_signature: Mapping[str, Any],
    *,
    expected_sha256: str,
) -> dict[str, Any]:
    """Load only a pinned artifact validated for the active retrieval configuration."""

    try:
        raw_bytes = Path(path).read_bytes()
    except OSError as exc:
        raise AbstentionError(f"cannot load abstention calibration artifact: {exc}") from exc
    if not isinstance(expected_sha256, str) or not re.fullmatch(
        r"[a-fA-F0-9]{64}", expected_sha256
    ):
        raise AbstentionError(
            "an externally pinned 64-character artifact digest is required"
        )
    actual_sha256 = calibration_artifact_digest(raw_bytes)
    if not hmac.compare_digest(actual_sha256, expected_sha256.lower()):
        raise AbstentionError("abstention calibration artifact digest does not match")
    try:
        artifact = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AbstentionError(f"cannot parse abstention calibration artifact: {exc}") from exc
    if not isinstance(artifact, dict) or artifact.get("schema_version") != SCHEMA_VERSION:
        raise AbstentionError("abstention calibration artifact schema is invalid")
    signature = _validate_signature(artifact.get("retrieval_configuration"))
    if artifact.get("status") != "validated":
        raise AbstentionError("abstention calibration artifact is not validated")
    validation = artifact.get("validation")
    if not isinstance(validation, dict) or validation.get("passed") is not True:
        raise AbstentionError("abstention calibration artifact did not pass held-out checks")
    if artifact.get("retrieval_signature") != signature_digest(signature):
        raise AbstentionError("abstention calibration artifact signature is corrupt")
    if artifact.get("uncertainty_method") != UNCERTAINTY_METHOD:
        raise AbstentionError("abstention calibration uncertainty method is unsupported")
    if _canonical_json(signature) != _canonical_json(dict(expected_signature)):
        raise AbstentionError(
            "abstention calibration artifact does not match active retrieval settings"
        )
    false_acceptance_tolerance = _artifact_number(
        artifact.get("false_acceptance_tolerance")
    )
    false_abstention_tolerance = _artifact_number(
        artifact.get("false_abstention_tolerance")
    )
    if not (
        0 < false_acceptance_tolerance < 1
        and 0 < false_abstention_tolerance < 1
    ):
        raise AbstentionError("abstention calibration tolerances are invalid")
    data_digest = artifact.get("trained_data_sha256")
    if not isinstance(data_digest, str) or not re.fullmatch(r"[a-f0-9]{64}", data_digest):
        raise AbstentionError("abstention calibration data digest is invalid")
    split_counts = validation.get("split_counts")
    if (
        not isinstance(split_counts, dict)
        or set(split_counts) != SPLITS
        or any(
            isinstance(count, bool) or not isinstance(count, int) or count < 1
            for count in split_counts.values()
        )
    ):
        raise AbstentionError("abstention calibration split counts are invalid")
    split_group_counts = validation.get("split_independent_group_counts")
    if (
        not isinstance(split_group_counts, dict)
        or set(split_group_counts) != SPLITS
        or any(
            isinstance(count, bool)
            or not isinstance(count, int)
            or count
            < max(
                _minimum_independent_groups(false_acceptance_tolerance),
                _minimum_independent_groups(false_abstention_tolerance),
            )
            for count in split_group_counts.values()
        )
    ):
        raise AbstentionError(
            "abstention calibration lacks sufficient independent split groups"
        )
    test_metrics = validation.get("test")
    if not isinstance(test_metrics, dict):
        raise AbstentionError("abstention calibration held-out report is invalid")
    _validate_error_metric(
        test_metrics.get("false_acceptance"),
        name="false acceptance",
        tolerance=false_acceptance_tolerance,
    )
    _validate_error_metric(
        test_metrics.get("false_abstention"),
        name="false abstention",
        tolerance=false_abstention_tolerance,
    )
    _validate_error_metric(
        test_metrics.get("evidence_sufficiency_false_acceptance"),
        name="evidence-sufficiency false acceptance",
        tolerance=false_acceptance_tolerance,
    )
    _validate_error_metric(
        test_metrics.get("evidence_sufficiency_false_abstention"),
        name="evidence-sufficiency false abstention",
        tolerance=false_abstention_tolerance,
    )
    intent_metrics = test_metrics.get("false_acceptance_by_intent")
    if (
        not isinstance(intent_metrics, dict)
        or set(intent_metrics) != {"unsupported", "out_of_domain"}
    ):
        raise AbstentionError("abstention artifact lacks per-intent holdout results")
    for intent, report in intent_metrics.items():
        _validate_error_metric(
            report,
            name=f"{intent} false acceptance",
            tolerance=false_acceptance_tolerance,
        )
    _validate_success_metric(
        test_metrics.get("clarification_precision_interval"),
        name="clarification precision",
        minimum=1 - false_acceptance_tolerance,
    )
    _validate_success_metric(
        test_metrics.get("clarification_recall_interval"),
        name="clarification recall",
        minimum=1 - false_abstention_tolerance,
    )
    models = artifact.get("models")
    if not isinstance(models, dict) or set(models) != {"relevance", "sufficiency", "ambiguity"}:
        raise AbstentionError("abstention calibration artifact is missing model heads")
    for name, feature_count in (
        ("relevance", len(PASSAGE_FEATURES)),
        ("sufficiency", len(QUERY_FEATURES)),
        ("ambiguity", len(QUERY_FEATURES)),
    ):
        head = models[name]
        if not isinstance(head, dict) or not {"base", "platt"} <= set(head):
            raise AbstentionError(f"abstention calibration artifact has invalid {name} head")
        _validate_model(head["base"], feature_count)
        platt = head["platt"]
        if not isinstance(platt, dict) or any(
            key not in platt for key in ("mean", "scale", "weight", "bias")
        ):
            raise AbstentionError(f"abstention calibration artifact has invalid {name} calibrator")
        for key in ("mean", "scale", "weight", "bias"):
            _artifact_number(platt[key])
        if _artifact_number(platt["scale"]) <= 0:
            raise AbstentionError(f"abstention calibration artifact has invalid {name} scale")
    thresholds = artifact.get("thresholds")
    if not isinstance(thresholds, dict) or set(thresholds) != {
        "passage_relevance",
        "query_relevance",
        "sufficiency",
        "ambiguity",
    }:
        raise AbstentionError("abstention calibration artifact thresholds are invalid")
    if any(
        not 0 <= _artifact_number(value) <= 1
        for value in thresholds.values()
    ):
        raise AbstentionError("abstention calibration artifact has invalid thresholds")
    return artifact


class CalibratedAbstentionGate:
    def __init__(self, artifact: Mapping[str, Any]) -> None:
        self.artifact = artifact
        self.thresholds = artifact["thresholds"]
        self.models = artifact["models"]

    def decide(
        self,
        query_features: Mapping[str, float],
        passage_features: Sequence[Mapping[str, float]],
    ) -> dict[str, Any]:
        relevance_probabilities = [
            _calibrated_probability(
                self.models["relevance"]["base"],
                self.models["relevance"]["platt"],
                _feature_vector(features, PASSAGE_FEATURES, "passage"),
            )
            for features in passage_features
        ]
        relevance = max(relevance_probabilities, default=0.0)
        query_vector = _feature_vector(query_features, QUERY_FEATURES, "query")
        sufficiency = _calibrated_probability(
            self.models["sufficiency"]["base"],
            self.models["sufficiency"]["platt"],
            query_vector,
        )
        ambiguity = _calibrated_probability(
            self.models["ambiguity"]["base"],
            self.models["ambiguity"]["platt"],
            query_vector,
        )
        if ambiguity >= self.thresholds["ambiguity"]:
            outcome = "ambiguous"
            reason = "clarification_required"
        elif (
            not passage_features
            or not any(
                probability >= self.thresholds["passage_relevance"]
                for probability in relevance_probabilities
            )
            or relevance < self.thresholds["query_relevance"]
            or sufficiency < self.thresholds["sufficiency"]
        ):
            outcome = "insufficient"
            reason = "relevance_or_evidence_insufficient"
        else:
            outcome = "sufficient"
            reason = "calibrated_evidence_pass"
        return {
            "outcome": outcome,
            "reason": reason,
            "query_relevance_score": relevance,
            "passage_relevance_probabilities": relevance_probabilities,
            "sufficiency_probability": sufficiency,
            "ambiguity_probability": ambiguity,
            "relevant_passage_indices": [
                index
                for index, probability in enumerate(relevance_probabilities)
                if probability >= self.thresholds["passage_relevance"]
            ],
        }


def evaluate_calibrated_decisions(
    cases: Sequence[Mapping[str, Any]],
    decisions: Sequence[str],
) -> dict[str, Any]:
    """Report privacy-safe metrics and exact bounds over independent groups."""

    if len(cases) != len(decisions) or not cases:
        raise AbstentionError("decision evaluation requires aligned non-empty cases")
    if not set(decisions) <= {"sufficient", "insufficient", "ambiguous"}:
        raise AbstentionError("decisions must be sufficient, insufficient, or ambiguous")
    if any(
        not {"intent", "evidence_sufficient", "ambiguous", "corpus_id", "query_family"}
        .issubset(case)
        for case in cases
    ):
        raise AbstentionError("decision evaluation requires labels and independent group IDs")
    group_ids = _independent_group_ids(cases)
    negatives = [
        index
        for index, case in enumerate(cases)
        if case["intent"] in {"unsupported", "out_of_domain"}
    ]
    answerable = [
        index
        for index, case in enumerate(cases)
        if case["intent"] == "answerable" and case["evidence_sufficient"]
    ]
    evidence_sufficient = [
        index for index, case in enumerate(cases) if case["evidence_sufficient"]
    ]
    evidence_insufficient = [
        index for index, case in enumerate(cases) if not case["evidence_sufficient"]
    ]
    ambiguous = [index for index, case in enumerate(cases) if case["ambiguous"]]
    if (
        not negatives
        or not answerable
        or not ambiguous
        or not evidence_sufficient
        or not evidence_insufficient
    ):
        raise AbstentionError(
            "decision evaluation requires negative, answerable, ambiguous, and "
            "both evidence-sufficiency labels"
        )

    def report(
        indexes: Sequence[int], is_success: Callable[[int], bool], name: str
    ) -> dict[str, Any]:
        outcomes = [is_success(index) for index in indexes]
        selected_groups = [group_ids[index] for index in indexes]
        if len(set(selected_groups)) >= MIN_INDEPENDENT_GROUPS:
            return _group_success_report(
                outcomes, selected_groups, metric_name=name
            )
        if not outcomes:
            raise AbstentionError(f"{name} has no labeled examples")
        successes = sum(outcomes)
        return {
            "successes": successes,
            "count": len(outcomes),
            "rate": successes / len(outcomes),
            "case_success_rate": successes / len(outcomes),
            "independent_group_count": len(set(selected_groups)),
            "group_success_lower_95": None,
            "group_failure_upper_95": None,
            "uncertainty_status": "not_estimable_insufficient_independent_groups",
        }

    def error_report(
        indexes: Sequence[int], is_error: Callable[[int], bool], name: str
    ) -> dict[str, Any]:
        outcomes = [is_error(index) for index in indexes]
        selected_groups = [group_ids[index] for index in indexes]
        if len(set(selected_groups)) >= MIN_INDEPENDENT_GROUPS:
            return _group_error_report(
                outcomes, selected_groups, metric_name=name
            )
        if not outcomes:
            raise AbstentionError(f"{name} has no labeled examples")
        errors = sum(outcomes)
        return {
            "errors": errors,
            "count": len(outcomes),
            "rate": errors / len(outcomes),
            "case_error_rate": errors / len(outcomes),
            "independent_group_count": len(set(selected_groups)),
            "group_failure_upper_95": None,
            "uncertainty_status": "not_estimable_insufficient_independent_groups",
        }

    by_intent = {}
    for intent in ("unsupported", "out_of_domain"):
        ids = [index for index, case in enumerate(cases) if case["intent"] == intent]
        if ids:
            by_intent[intent] = error_report(
                ids,
                lambda index: decisions[index] == "sufficient",
                f"{intent} false acceptance",
            )
    clarified = [
        index for index, decision in enumerate(decisions) if decision == "ambiguous"
    ]
    clarification_precision = (
        report(
            clarified,
            lambda index: cases[index]["ambiguous"],
            "clarification precision",
        )
        if clarified
        else None
    )
    clarification_recall = report(
        ambiguous,
        lambda index: decisions[index] == "ambiguous",
        "clarification recall",
    )
    per_corpus: dict[str, Any] = {}
    for corpus_id in sorted({str(case["corpus_id"]) for case in cases}):
        indexes = [
            index
            for index, case in enumerate(cases)
            if str(case["corpus_id"]) == corpus_id
        ]
        predicted_clarifications = [
            index for index in indexes if decisions[index] == "ambiguous"
        ]
        actual_ambiguous = [
            index for index in indexes if cases[index]["ambiguous"]
        ]

        def case_rate(
            selected: Sequence[int], predicate: Callable[[int], bool]
        ) -> dict[str, int | float] | None:
            if not selected:
                return None
            successes = sum(predicate(index) for index in selected)
            return {
                "successes": successes,
                "count": len(selected),
                "rate": successes / len(selected),
            }

        per_corpus[corpus_id] = {
            "clarification_precision": case_rate(
                predicted_clarifications,
                lambda index: cases[index]["ambiguous"],
            ),
            "clarification_recall": case_rate(
                actual_ambiguous,
                lambda index: decisions[index] == "ambiguous",
            ),
        }
    answerable_pass = report(
        answerable,
        lambda index: decisions[index] == "sufficient",
        "answerable pass rate",
    )
    selective_coverage = report(
        list(range(len(cases))),
        lambda index: decisions[index] == "sufficient",
        "selective coverage",
    )
    false_acceptance = error_report(
        negatives,
        lambda index: decisions[index] == "sufficient",
        "false acceptance",
    )
    return {
        "case_count": len(cases),
        "independent_group_count": len(set(group_ids)),
        "false_acceptance": false_acceptance,
        "false_acceptance_by_intent": by_intent,
        "false_abstention": error_report(
            answerable,
            lambda index: decisions[index] != "sufficient",
            "false abstention",
        ),
        "evidence_sufficiency_false_acceptance": error_report(
            evidence_insufficient,
            lambda index: decisions[index] == "sufficient",
            "evidence-sufficiency false acceptance",
        ),
        "evidence_sufficiency_false_abstention": error_report(
            evidence_sufficient,
            lambda index: decisions[index] != "sufficient",
            "evidence-sufficiency false abstention",
        ),
        "answerable_pass_rate": answerable_pass["rate"],
        "answerable_pass_rate_interval": answerable_pass,
        "selective_coverage": selective_coverage["rate"],
        "selective_coverage_interval": selective_coverage,
        "clarification_precision": (
            clarification_precision["rate"] if clarification_precision else 0.0
        ),
        "clarification_recall": clarification_recall["rate"],
        "clarification_precision_interval": clarification_precision,
        "clarification_recall_interval": clarification_recall,
        "per_corpus": per_corpus,
        "irrelevant_excerpt_presentation_rate": false_acceptance["rate"],
        "irrelevant_excerpt_presentation_interval": false_acceptance,
    }
