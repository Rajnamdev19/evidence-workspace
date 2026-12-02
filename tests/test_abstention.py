import json
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

import rag_assistant.assistant as assistant_module
from rag_assistant.abstention import (
    MIN_INDEPENDENT_GROUPS,
    PASSAGE_FEATURES,
    QUERY_FEATURES,
    SCHEMA_VERSION,
    UNCERTAINTY_METHOD,
    AbstentionError,
    CalibratedAbstentionGate,
    _binomial_upper_confidence_bound,
    _group_error_report,
    _minimum_independent_groups,
    _read_dataset,
    calibrate_dataset,
    calibration_artifact_digest,
    evaluate_calibrated_decisions,
    extract_retrieval_signals,
    load_calibration_artifact,
    retrieval_signature,
    signature_digest,
)
from rag_assistant.assistant import AssistantError, RAGAssistant
from rag_assistant.config import Settings
from rag_assistant.observability import record_from_result
from rag_assistant.retrieval import HybridRetriever, RetrievedChunk


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class FakeLLM:
    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return AIMessage(content="A grounded response [S1].")


class SequenceLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=self.responses.pop(0))


def _settings(
    *,
    mode="disabled",
    artifact=None,
    artifact_sha256=None,
    api_key="test-key",
    model="test-model",
    top_k=2,
):
    return Settings(
        openai_api_key=api_key,
        chat_model="test-chat",
        embeddings_model=model,
        chunk_size=1_000,
        chunk_overlap=150,
        top_k=top_k,
        max_file_size_mb=10,
        max_files=10,
        max_chunks=100,
        temperature=0.0,
        app_access_code=None,
        abstention_mode=mode,
        abstention_artifact_path=str(artifact) if artifact else None,
        abstention_artifact_sha256=(
            artifact_sha256
            if artifact_sha256 is not None
            else (
                calibration_artifact_digest(Path(artifact).read_bytes())
                if artifact and Path(artifact).exists()
                else None
            )
        ),
    )


def _retriever(*, dense=False, two_documents=False):
    documents = [
        Document(
            page_content="Deployment uses Streamlit Cloud for the application.",
            metadata={"source": "deployment.md", "page": 1, "chunk_id": "deployment"},
        )
    ]
    documents.extend(
        [
            Document(
                page_content=(
                    "The office has five desks and two meeting rooms."
                    if two_documents
                    else "The office has five desks."
                ),
                metadata={"source": "office.md", "page": 1, "chunk_id": "office"},
            ),
            Document(
                page_content="The handbook describes team meeting etiquette.",
                metadata={"source": "handbook.md", "page": 1, "chunk_id": "handbook"},
            ),
        ]
    )
    return HybridRetriever(
        documents,
        FakeEmbeddings() if dense else None,
        top_k=2,
    )


def _head(feature_names, *, bias, weighted_feature=None, weight=0.0):
    weights = [0.0] * len(feature_names)
    if weighted_feature is not None:
        weights[feature_names.index(weighted_feature)] = weight
    return {
        "base": {
            "mean": [0.0] * len(feature_names),
            "scale": [1.0] * len(feature_names),
            "weights": weights,
            "bias": 0.0,
        },
        "platt": {"mean": 0.0, "scale": 1.0, "weight": 1.0, "bias": bias},
    }


def _artifact(
    retriever,
    settings,
    *,
    relevance_bias=4.0,
    relevance_weight=0.0,
    sufficiency_bias=4.0,
    ambiguity_bias=-4.0,
):
    signature = retrieval_signature(retriever, settings)

    def error_report(errors, count):
        independent_groups = 100
        group_failures = 0
        return {
            "errors": errors,
            "count": count,
            "rate": errors / count,
            "group_failures": group_failures,
            "group_failure_rate": group_failures / independent_groups,
            "independent_group_count": independent_groups,
            "group_failure_upper_95": _binomial_upper_confidence_bound(
                group_failures, independent_groups
            ),
            "uncertainty_method": UNCERTAINTY_METHOD,
        }

    def success_report(successes, count):
        independent_groups = 100
        group_failures = 0
        return {
            "successes": successes,
            "count": count,
            "rate": successes / count,
            "group_successes": independent_groups - group_failures,
            "group_success_rate": 1.0,
            "group_failures": group_failures,
            "group_failure_upper_95": _binomial_upper_confidence_bound(
                group_failures, independent_groups
            ),
            "group_success_lower_95": 1
            - _binomial_upper_confidence_bound(group_failures, independent_groups),
            "independent_group_count": independent_groups,
            "uncertainty_method": UNCERTAINTY_METHOD,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "validated",
        "retrieval_configuration": signature,
        "retrieval_signature": signature_digest(signature),
        "feature_version": "1",
        "uncertainty_method": UNCERTAINTY_METHOD,
        "trained_data_sha256": "0" * 64,
        "false_acceptance_tolerance": 0.05,
        "false_abstention_tolerance": 0.1,
        "thresholds": {
            "passage_relevance": 0.5,
            "query_relevance": 0.5,
            "sufficiency": 0.5,
            "ambiguity": 0.5,
        },
        "models": {
            "relevance": _head(
                PASSAGE_FEATURES,
                bias=relevance_bias,
                weighted_feature="query_term_coverage" if relevance_weight else None,
                weight=relevance_weight,
            ),
            "sufficiency": _head(QUERY_FEATURES, bias=sufficiency_bias),
            "ambiguity": _head(QUERY_FEATURES, bias=ambiguity_bias),
        },
        "validation": {
            "passed": True,
            "split_counts": {"train": 100, "calibration": 100, "test": 100},
            "split_independent_group_counts": {
                "train": 100,
                "calibration": 100,
                "test": 100,
            },
            "test": {
                "false_acceptance": error_report(0, 100),
                "false_abstention": error_report(0, 100),
                "evidence_sufficiency_false_acceptance": error_report(0, 100),
                "evidence_sufficiency_false_abstention": error_report(0, 100),
                "false_acceptance_by_intent": {
                    "unsupported": error_report(0, 100),
                    "out_of_domain": error_report(0, 100),
                },
                "clarification_precision_interval": success_report(100, 100),
                "clarification_recall_interval": success_report(100, 100),
            },
        },
    }


def _write_artifact(path, artifact):
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


def _synthetic_calibration_dataset(path, signature):
    cases = []
    kinds = (
        ("answerable-sufficient", "answerable", True, True, False, True),
        ("answerable-not-retrieved", "answerable", True, False, False, False),
        ("ambiguous", "ambiguous", True, False, True, True),
        ("unsupported-overlap", "unsupported", False, False, False, True),
        ("out-of-domain", "out_of_domain", False, False, False, False),
    )
    for split in ("train", "calibration", "test"):
        for kind, intent, exists, sufficient, ambiguous, relevant in kinds:
            for index in range(MIN_INDEPENDENT_GROUPS):
                query_features = {name: 0.0 for name in QUERY_FEATURES}
                query_features["retrieved_fraction"] = 1.0
                query_features["bm25_top_score"] = 4.0 if relevant else 0.0
                query_features["query_term_coverage_topk"] = 1.0 if relevant else 0.0
                query_features["idf_term_coverage_topk"] = (
                    1.0 if sufficient else 0.0
                )
                query_features["query_component_count"] = 1.0 if ambiguous else 0.0
                query_features["query_component_coverage"] = (
                    1.0 if sufficient else 0.0
                )
                passage_features = {name: 0.0 for name in PASSAGE_FEATURES}
                if relevant:
                    passage_features.update(
                        {
                            "bm25_score": 4.0,
                            "bm25_reciprocal_rank": 1.0,
                            "query_term_coverage": 1.0,
                            "idf_term_coverage": 1.0,
                        }
                    )
                case_id = f"{split}-{kind}-{index}"
                cases.append(
                    {
                        "case_id": case_id,
                        "corpus_id": f"{split}-corpus-{kind}-{index}",
                        "query_family": f"{split}-family-{kind}-{index}",
                        "split": split,
                        "intent": intent,
                        "ambiguous": ambiguous,
                        "answer_exists_in_corpus": exists,
                        "evidence_sufficient": sufficient,
                        "query_features": query_features,
                        "passages": [
                            {
                                "chunk_id": f"{case_id}-chunk",
                                "relevance": 1 if relevant else 0,
                                "features": passage_features,
                            }
                        ],
                    }
                )
    dataset = {
        "schema_version": SCHEMA_VERSION,
        "dataset_status": "reviewed",
        "retrieval_configuration": signature,
        "cases": cases,
    }
    path.write_text(json.dumps(dataset, sort_keys=True), encoding="utf-8")
    return dataset


def test_retrieval_signals_cover_bm25_dense_and_rrf_modes():
    chunks = [
        RetrievedChunk(
            document=Document(page_content="deployment streamlit cloud"),
            score=0.02,
            vector_rank=1,
            bm25_rank=1,
            bm25_score=3.0,
            dense_similarity=0.9,
        ),
        RetrievedChunk(
            document=Document(page_content="office desks"),
            score=0.01,
            vector_rank=2,
            bm25_rank=2,
            bm25_score=1.0,
            dense_similarity=0.4,
        ),
    ]

    bm25, passages = extract_retrieval_signals(
        "deployment cloud", chunks, mode="bm25", bm25_idf={}, top_k=2
    )
    hybrid, _ = extract_retrieval_signals(
        "deployment cloud", chunks, mode="hybrid", bm25_idf={}, top_k=2
    )
    dense, _ = extract_retrieval_signals(
        "deployment cloud", chunks, mode="dense", bm25_idf={}, top_k=2
    )

    assert bm25["bm25_top_score"] == 3.0
    assert hybrid["rrf_top_score"] == 0.02
    assert hybrid["candidate_agreement"] == 1.0
    assert dense["dense_top_similarity"] == 0.9
    assert passages[0]["query_term_coverage"] == 1.0


def test_low_raw_scores_can_pass_when_the_calibrated_model_accepts():
    retriever = _retriever()
    settings = _settings()
    gate = CalibratedAbstentionGate(_artifact(retriever, settings))
    query_features = {name: 0.0 for name in QUERY_FEATURES}
    passage_features = [{name: 0.0 for name in PASSAGE_FEATURES}]

    decision = gate.decide(query_features, passage_features)

    assert decision["outcome"] == "sufficient"
    assert decision["relevant_passage_indices"] == [0]
    assert decision["query_relevance_score"] > 0.9
    assert decision["sufficiency_probability"] > 0.9
    assert decision["ambiguity_probability"] < 0.1


def test_calibrated_gate_requests_clarification_before_acceptance():
    retriever = _retriever()
    settings = _settings()
    gate = CalibratedAbstentionGate(
        _artifact(retriever, settings, ambiguity_bias=4.0)
    )

    decision = gate.decide(
        {name: 0.0 for name in QUERY_FEATURES},
        [{name: 0.0 for name in PASSAGE_FEATURES}],
    )

    assert decision["outcome"] == "ambiguous"
    assert decision["reason"] == "clarification_required"


def test_enforce_rejects_before_generation_and_keyless_excerpt_paths(
    tmp_path, monkeypatch
):
    retriever = _retriever()
    artifact_path = _write_artifact(
        tmp_path / "reject.json",
        _artifact(retriever, _settings(), relevance_bias=-4.0),
    )
    actual_search = retriever.search
    monkeypatch.setattr(
        retriever,
        "search",
        lambda _query, top_k=None: actual_search("What is deployment?", top_k=top_k),
    )
    llm = FakeLLM()
    assistant = RAGAssistant(
        retriever, _settings(mode="enforce", artifact=artifact_path), llm=llm
    )

    result = assistant.answer("What is the fastest animal?")

    assert result.answer_status == "abstained"
    assert result.sources == []
    assert result.generation_mode == "abstention_gate"
    assert llm.calls == 0
    assert "Retrieved evidence excerpts" not in result.answer

    keyless = RAGAssistant(
        retriever,
        _settings(mode="enforce", artifact=artifact_path, api_key=None),
    ).answer("What is the fastest animal?")
    assert keyless.answer_status == "abstained"
    assert keyless.generation_mode == "abstention_gate"
    assert "Retrieved evidence excerpts" not in keyless.answer


def test_enforce_clarifies_ambiguous_queries_without_generation(tmp_path):
    retriever = _retriever()
    artifact_path = _write_artifact(
        tmp_path / "ambiguous.json",
        _artifact(retriever, _settings(), ambiguity_bias=4.0),
    )
    llm = FakeLLM()
    assistant = RAGAssistant(
        retriever, _settings(mode="enforce", artifact=artifact_path), llm=llm
    )

    result = assistant.answer("What should I know?")

    assert result.answer_status == "clarification"
    assert "clarify" in result.answer.lower()
    assert result.sources == []
    assert llm.calls == 0


@pytest.mark.parametrize(
    "question",
    [
        "Where is the app deployed?",
        "Which hosting platform runs the application?",
        "Which FAISS identifier is used for this chunk?",
        "Which platform is used and which file documents it?",
    ],
)
def test_answerable_query_families_are_not_suppressed(tmp_path, monkeypatch, question):
    retriever = _retriever()
    artifact_path = _write_artifact(
        tmp_path / "answerable.json", _artifact(retriever, _settings())
    )
    matching_results = retriever.search("What is deployment?")
    monkeypatch.setattr(
        retriever,
        "search",
        lambda _query, top_k=None: matching_results[:top_k],
    )
    llm = FakeLLM()
    assistant = RAGAssistant(
        retriever, _settings(mode="enforce", artifact=artifact_path), llm=llm
    )

    result = assistant.answer(question)

    assert result.answer_status == "answered"
    assert result.sources
    assert llm.calls == 1


def test_relevant_retrieval_can_still_be_rejected_for_insufficient_evidence(
    tmp_path, monkeypatch
):
    retriever = _retriever()
    artifact_path = _write_artifact(
        tmp_path / "insufficient.json",
        _artifact(retriever, _settings(), sufficiency_bias=-4.0),
    )
    matching_results = retriever.search("What is deployment?")
    monkeypatch.setattr(
        retriever,
        "search",
        lambda _query, top_k=None: matching_results[:top_k],
    )
    llm = FakeLLM()
    assistant = RAGAssistant(
        retriever, _settings(mode="enforce", artifact=artifact_path), llm=llm
    )

    result = assistant.answer("What is deployment?")

    assert result.answer_status == "abstained"
    assert not result.sources
    assert llm.calls == 0


def test_enforce_rejects_unsupported_question_with_lexical_overlap(
    tmp_path, monkeypatch
):
    retriever = _retriever()
    artifact_path = _write_artifact(
        tmp_path / "lexical-overlap.json",
        _artifact(retriever, _settings(), relevance_bias=-4.0),
    )
    matching_results = retriever.search("What is deployment?")
    monkeypatch.setattr(
        retriever,
        "search",
        lambda _query, top_k=None: matching_results[:top_k],
    )
    llm = FakeLLM()
    assistant = RAGAssistant(
        retriever, _settings(mode="enforce", artifact=artifact_path), llm=llm
    )

    result = assistant.answer("Which PostgreSQL version does deployment use?")

    assert result.answer_status == "abstained"
    assert not result.sources
    assert llm.calls == 0


def test_shadow_scores_without_blocking_answer(tmp_path, monkeypatch):
    retriever = _retriever()
    artifact_path = _write_artifact(
        tmp_path / "shadow.json",
        _artifact(retriever, _settings(), relevance_bias=-4.0),
    )
    llm = FakeLLM()
    assistant = RAGAssistant(
        retriever, _settings(mode="shadow", artifact=artifact_path), llm=llm
    )
    actual_search = retriever.search
    monkeypatch.setattr(
        retriever,
        "search",
        lambda _query, top_k=None: actual_search("What is deployment?", top_k=top_k),
    )

    result = assistant.answer("What is the fastest animal?")

    assert result.answer_status == "answered"
    assert result.sources
    assert result.abstention["outcome"] == "insufficient"
    assert llm.calls == 1


def test_shadow_evaluation_exception_does_not_block_answer(
    tmp_path, monkeypatch, caplog
):
    retriever = _retriever()
    artifact_path = _write_artifact(
        tmp_path / "shadow-error.json", _artifact(retriever, _settings())
    )
    llm = FakeLLM()
    assistant = RAGAssistant(
        retriever, _settings(mode="shadow", artifact=artifact_path), llm=llm
    )

    def fail_evaluation(*_args, **_kwargs):
        raise RuntimeError("private query text must not be logged")

    monkeypatch.setattr(assistant_module, "extract_retrieval_signals", fail_evaluation)
    result = assistant.answer("What is deployment?")

    assert result.answer_status == "answered"
    assert result.abstention == {"mode": "shadow", "status": "evaluation_failed"}
    assert llm.calls == 1
    assert "private query text" not in caplog.text


def test_enforce_fails_closed_when_evaluation_raises(tmp_path, monkeypatch):
    retriever = _retriever()
    artifact_path = _write_artifact(
        tmp_path / "enforce-error.json", _artifact(retriever, _settings())
    )
    assistant = RAGAssistant(
        retriever,
        _settings(mode="enforce", artifact=artifact_path),
        llm=FakeLLM(),
    )

    def fail_evaluation(*_args, **_kwargs):
        raise RuntimeError("unexpected evaluator failure")

    monkeypatch.setattr(assistant_module, "extract_retrieval_signals", fail_evaluation)
    with pytest.raises(AssistantError, match="cannot evaluate"):
        assistant.answer("What is deployment?")


def test_self_contained_question_skips_unnecessary_rewrite_call(tmp_path, monkeypatch):
    retriever = _retriever()
    artifact_path = _write_artifact(
        tmp_path / "self-contained.json", _artifact(retriever, _settings())
    )
    queried = []
    actual_search = retriever.search

    def capture_search(query, *, top_k=None):
        queried.append(query)
        return actual_search(query, top_k=top_k)

    monkeypatch.setattr(retriever, "search", capture_search)
    llm = FakeLLM()
    assistant = RAGAssistant(
        retriever,
        _settings(mode="enforce", artifact=artifact_path),
        llm=llm,
    )

    result = assistant.answer(
        "Where is the application deployed?",
        history=[{"role": "assistant", "content": "The project uses Streamlit Cloud."}],
    )

    assert result.standalone_query == "Where is the application deployed?"
    assert queried == ["Where is the application deployed?"]
    assert llm.calls == 1


@pytest.mark.parametrize(
    "question",
    [
        "Did it deploy before Alpha or after Beta?",
        "Was it not enabled?",
        "Did it happen before Alpha and after Beta?",
        "Was it greater than Alpha or less than Beta?",
        "Should it run before Alpha, after Beta, or between them?",
        "Did it use at least two but fewer than five files?",
        "Did Alpha call it, or did it call Beta?",
    ],
)
def test_enforce_never_rewrites_reference_questions(
    tmp_path, monkeypatch, question
):
    retriever = _retriever()
    artifact_path = _write_artifact(
        tmp_path / "reference.json", _artifact(retriever, _settings())
    )
    searches = []
    monkeypatch.setattr(
        retriever,
        "search",
        lambda *args, **kwargs: searches.append((args, kwargs)) or [],
    )
    llm = SequenceLLM(["Did it deploy before Beta or after Alpha?"])
    assistant = RAGAssistant(
        retriever,
        _settings(mode="enforce", artifact=artifact_path),
        llm=llm,
    )

    result = assistant.answer(
        question,
        history=[
            {
                "role": "assistant",
                "content": (
                    "Alpha and Beta are deployment stages; the application is "
                    "deployed on Streamlit Cloud."
                ),
            }
        ],
    )

    assert result.standalone_query == question
    assert not searches or searches[0][0][0] == question
    assert llm.calls == []


def test_enforce_uses_original_nonreferential_question_for_search_and_generation(
    tmp_path, monkeypatch
):
    retriever = _retriever()
    artifact_path = _write_artifact(
        tmp_path / "original-query.json", _artifact(retriever, _settings())
    )
    queried = []
    monkeypatch.setattr(
        retriever,
        "search",
        lambda query, *, top_k=None: (
            queried.append(query)
            or [
                RetrievedChunk(
                    document=retriever.documents[0],
                    score=1.0,
                    bm25_rank=1,
                    bm25_score=1.0,
                )
            ]
        ),
    )
    question = "Did deployment occur before Alpha or after Beta?"
    llm = SequenceLLM(["The indexed document covers deployment [S1]."])
    assistant = RAGAssistant(
        retriever,
        _settings(mode="enforce", artifact=artifact_path),
        llm=llm,
    )

    assistant.answer(
        question,
        history=[
            {"role": "assistant", "content": "The deployment uses Streamlit Cloud."}
        ],
    )

    assert queried == [question]
    answer_prompt = "\n".join(str(message.content) for message in llm.calls[0])
    assert f"Question:\n{question}" in answer_prompt


def test_enforce_preserves_source_mapping_after_acceptance(tmp_path, monkeypatch):
    retriever = _retriever(two_documents=True)
    base_settings = _settings()
    artifact_path = _write_artifact(
        tmp_path / "filter.json",
        _artifact(
            retriever,
            base_settings,
            relevance_bias=-2.0,
            relevance_weight=10.0,
        ),
    )
    assistant = RAGAssistant(
        retriever,
        _settings(mode="enforce", artifact=artifact_path),
        llm=FakeLLM(),
    )
    monkeypatch.setattr(
        retriever,
        "search",
        lambda _query, top_k=None: [
            RetrievedChunk(
                document=retriever.documents[0],
                score=0.02,
                bm25_rank=1,
                bm25_score=2.0,
            ),
            RetrievedChunk(
                document=retriever.documents[1],
                score=0.01,
                bm25_rank=2,
                bm25_score=1.0,
            ),
        ][:top_k],
    )

    result = assistant.answer("deployment streamlit cloud")

    assert result.answer_status == "answered"
    assert [source.document.metadata["chunk_id"] for source in result.sources] == [
        "deployment",
    ]


def test_keyless_enforce_fallback_preserves_sources_after_acceptance(tmp_path):
    retriever = _retriever(two_documents=True)
    artifact_path = _write_artifact(
        tmp_path / "keyless-filter.json",
        _artifact(
            retriever,
            _settings(api_key=None),
            relevance_bias=-2.0,
            relevance_weight=10.0,
        ),
    )
    assistant = RAGAssistant(
        retriever,
        _settings(mode="enforce", artifact=artifact_path, api_key=None),
    )
    assistant.retriever.search = lambda _query, top_k=None: [
        RetrievedChunk(
            document=assistant.retriever.documents[0],
            score=0.02,
            bm25_rank=1,
            bm25_score=2.0,
        ),
        RetrievedChunk(
            document=assistant.retriever.documents[1],
            score=0.01,
            bm25_rank=2,
            bm25_score=1.0,
        ),
    ][:top_k]

    result = assistant.answer("deployment streamlit cloud")

    assert result.answer_status == "evidence_only"
    assert [source.document.metadata["chunk_id"] for source in result.sources] == [
        "deployment",
    ]
    assert "[S1]" in result.answer
    assert "five desks" not in result.answer


@pytest.mark.parametrize("api_key", ["test-key", None])
def test_enforce_filters_irrelevant_passages_for_both_answer_paths(
    tmp_path, monkeypatch, api_key
):
    retriever = _retriever(two_documents=True)
    artifact_path = _write_artifact(
        tmp_path / "mixed.json",
        _artifact(
            retriever,
            _settings(api_key=api_key),
            relevance_bias=-2.0,
            relevance_weight=10.0,
        ),
    )
    irrelevant = RetrievedChunk(
        document=retriever.documents[1],
        score=0.01,
        bm25_rank=2,
        bm25_score=0.5,
    )
    relevant = RetrievedChunk(
        document=retriever.documents[0],
        score=0.02,
        bm25_rank=1,
        bm25_score=2.0,
    )
    monkeypatch.setattr(
        retriever,
        "search",
        lambda _query, top_k=None: [relevant, irrelevant][:top_k],
    )
    assistant = RAGAssistant(
        retriever,
        _settings(mode="enforce", artifact=artifact_path, api_key=api_key),
        llm=FakeLLM() if api_key else None,
    )

    result = assistant.answer("deployment streamlit cloud")

    assert result.answer_status in {"answered", "evidence_only"}
    assert [source.document.metadata["chunk_id"] for source in result.sources] == [
        "deployment"
    ]
    assert "five desks" not in result.answer
    if api_key:
        assert "[S1]" in result.answer


@pytest.mark.parametrize(
    "artifact_data",
    [
        None,
        {"schema_version": "0"},
        {"schema_version": "1.0", "status": "unvalidated"},
    ],
)
def test_enforce_refuses_missing_or_invalid_calibration_artifacts(
    tmp_path, artifact_data
):
    retriever = _retriever()
    artifact_path = None
    if artifact_data is not None:
        artifact_path = _write_artifact(tmp_path / "invalid.json", artifact_data)

    with pytest.raises(AssistantError, match="requires"):
        RAGAssistant(
            retriever,
            _settings(mode="enforce", artifact=artifact_path),
            llm=FakeLLM(),
        )


def test_enforce_refuses_artifact_without_external_digest(tmp_path):
    retriever = _retriever()
    artifact_path = _write_artifact(
        tmp_path / "unpinned.json", _artifact(retriever, _settings())
    )
    with pytest.raises(AssistantError, match="valid artifact"):
        RAGAssistant(
            retriever,
            _settings(
                mode="enforce",
                artifact=artifact_path,
                artifact_sha256="",
            ),
            llm=FakeLLM(),
        )


def test_enforce_refuses_artifacts_from_another_embedding_model(tmp_path):
    retriever = _retriever(dense=True)
    original_settings = _settings(model="embedding-a")
    artifact_path = _write_artifact(
        tmp_path / "hybrid.json", _artifact(retriever, original_settings)
    )

    with pytest.raises(AssistantError, match="matching"):
        RAGAssistant(
            retriever,
            _settings(mode="enforce", artifact=artifact_path, model="embedding-b"),
            llm=FakeLLM(),
        )


def test_enforce_refuses_artifact_when_retrieval_mode_changes(tmp_path):
    bm25_retriever = _retriever()
    artifact_path = _write_artifact(
        tmp_path / "bm25.json", _artifact(bm25_retriever, _settings())
    )

    with pytest.raises(AssistantError, match="matching"):
        RAGAssistant(
            _retriever(dense=True),
            _settings(mode="enforce", artifact=artifact_path),
            llm=FakeLLM(),
        )


def test_enforce_refuses_artifact_when_top_k_changes(tmp_path):
    retriever = _retriever()
    artifact_path = _write_artifact(
        tmp_path / "top-k.json", _artifact(retriever, _settings())
    )

    with pytest.raises(AssistantError, match="matching"):
        RAGAssistant(
            retriever,
            _settings(mode="enforce", artifact=artifact_path, top_k=3),
            llm=FakeLLM(),
        )


def test_shadow_without_artifact_is_reported_but_does_not_block():
    assistant = RAGAssistant(_retriever(), _settings(mode="shadow"), llm=FakeLLM())

    result = assistant.answer("What is the deployment?")

    assert result.answer_status == "answered"
    assert result.abstention == {"mode": "shadow", "status": "artifact_missing"}


def test_telemetry_excludes_queries_and_document_content():
    assistant = RAGAssistant(_retriever(), _settings(), llm=FakeLLM())
    result = assistant.answer("private query text")
    telemetry = record_from_result(result)
    message_metrics = result.as_message()["metrics"]

    assert "private query text" not in json.dumps(telemetry)
    assert "standalone_query" not in telemetry
    assert "standalone_query" not in message_metrics
    assert "Deployment uses Streamlit" not in json.dumps(telemetry)


def test_calibration_rejects_the_17_case_benchmark(tmp_path):
    retriever = _retriever()
    signature = retrieval_signature(retriever, _settings())
    with pytest.raises(AbstentionError, match="schema_version"):
        calibrate_dataset(
            "evaluation/benchmark_cases.json",
            expected_signature=signature,
            max_false_acceptance=0.05,
            max_false_abstention=0.1,
        )


def test_calibration_refuses_an_unreviewed_diagnostics_template(tmp_path):
    retriever = _retriever()
    signature = retrieval_signature(retriever, _settings())
    template = tmp_path / "template.json"
    template.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "dataset_status": "review_required",
                "retrieval_configuration": signature,
                "cases": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(AbstentionError, match="marked reviewed"):
        calibrate_dataset(
            template,
            expected_signature=signature,
            max_false_acceptance=0.05,
            max_false_abstention=0.1,
        )


def test_calibration_rejects_operating_point_without_confidence_support():
    from rag_assistant.abstention import _choose_threshold

    with pytest.raises(AbstentionError, match="at least 59"):
        _choose_threshold(
            [0.1] * MIN_INDEPENDENT_GROUPS + [0.9] * MIN_INDEPENDENT_GROUPS,
            [1] * MIN_INDEPENDENT_GROUPS + [0] * MIN_INDEPENDENT_GROUPS,
            [f"case-group-{index}" for index in range(2 * MIN_INDEPENDENT_GROUPS)],
            max_false_acceptance=0.05,
            max_false_abstention=0.05,
            name="test head",
        )


def test_group_confidence_bound_handles_zero_all_and_mixed_errors():
    groups = [f"independent-{index}" for index in range(MIN_INDEPENDENT_GROUPS)]
    zero_errors = _group_error_report(
        [False] * len(groups), groups, metric_name="zero-error"
    )
    assert zero_errors["rate"] == 0
    assert zero_errors["group_failure_rate"] == 0
    assert zero_errors["group_failure_upper_95"] == pytest.approx(
        1 - 0.05 ** (1 / len(groups))
    )
    assert zero_errors["group_failure_upper_95"] > 0

    all_errors = _group_error_report(
        [True] * len(groups), groups, metric_name="all-error"
    )
    assert all_errors["group_failure_rate"] == 1
    assert all_errors["group_failure_upper_95"] == 1

    mixed = _group_error_report(
        [True] + [False] * (len(groups) - 1),
        groups,
        metric_name="mixed-error",
    )
    assert mixed["group_failures"] == 1
    assert mixed["case_error_rate"] == pytest.approx(1 / len(groups))
    assert 0 < mixed["group_failure_upper_95"] < 1


def test_group_confidence_bounds_require_tolerance_dependent_sample_sizes():
    assert _minimum_independent_groups(0.2) == MIN_INDEPENDENT_GROUPS
    assert _minimum_independent_groups(0.1) == 29
    assert _minimum_independent_groups(0.05) == 59
    assert _binomial_upper_confidence_bound(0, 58) > 0.05
    assert _binomial_upper_confidence_bound(0, 59) <= 0.05


def test_case_rates_are_not_reported_as_group_error_rates():
    group_ids = ["large-group"] * 4 + [
        f"clean-group-{index}" for index in range(MIN_INDEPENDENT_GROUPS - 1)
    ]
    errors = [True, False, False, False] + [False] * (MIN_INDEPENDENT_GROUPS - 1)
    report = _group_error_report(errors, group_ids, metric_name="clustered errors")

    assert report["rate"] == pytest.approx(1 / len(errors))
    assert report["group_failure_rate"] == pytest.approx(1 / MIN_INDEPENDENT_GROUPS)
    assert report["independent_group_count"] == MIN_INDEPENDENT_GROUPS


def test_calibration_rejects_inconsistent_sufficiency_labels(tmp_path):
    retriever = _retriever()
    signature = retrieval_signature(retriever, _settings())
    dataset_path = tmp_path / "synthetic.json"
    dataset = _synthetic_calibration_dataset(dataset_path, signature)
    sufficient = next(
        case
        for case in dataset["cases"]
        if case["evidence_sufficient"]
    )

    empty_passages = json.loads(json.dumps(dataset))
    empty_case = next(
        case
        for case in empty_passages["cases"]
        if case["case_id"] == sufficient["case_id"]
    )
    empty_case["passages"] = []
    dataset_path.write_text(json.dumps(empty_passages), encoding="utf-8")
    with pytest.raises(AbstentionError, match="without a corpus answer and retrieved"):
        _read_dataset(dataset_path, signature)

    no_supporting_passage = json.loads(json.dumps(dataset))
    unsupported_case = next(
        case
        for case in no_supporting_passage["cases"]
        if case["case_id"] == sufficient["case_id"]
    )
    unsupported_case["passages"][0]["relevance"] = 0
    dataset_path.write_text(json.dumps(no_supporting_passage), encoding="utf-8")
    with pytest.raises(AbstentionError, match="without a supporting retrieved passage"):
        _read_dataset(dataset_path, signature)


def test_grouped_calibration_rejects_insufficient_independent_holdout_groups(
    tmp_path,
):
    retriever = _retriever()
    signature = retrieval_signature(retriever, _settings())
    dataset_path = tmp_path / "few-groups.json"
    dataset = _synthetic_calibration_dataset(dataset_path, signature)
    for case in dataset["cases"]:
        if case["split"] == "test":
            case["corpus_id"] = "one-shared-test-corpus"
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

    with pytest.raises(AbstentionError, match="independent corpus/query-family groups"):
        calibrate_dataset(
            dataset_path,
            expected_signature=signature,
            max_false_acceptance=0.2,
            max_false_abstention=0.2,
        )


def test_successful_synthetic_calibration_and_pinned_runtime_enforcement(
    tmp_path, monkeypatch
):
    retriever = _retriever()
    settings = _settings()
    signature = retrieval_signature(retriever, settings)
    dataset_path = tmp_path / "reviewed-synthetic.json"
    dataset = _synthetic_calibration_dataset(dataset_path, signature)
    valid_signature, valid_cases, _ = _read_dataset(dataset_path, signature)
    assert valid_signature == signature
    assert all(
        case["answer_exists_in_corpus"] and not case["evidence_sufficient"]
        and not any(passage["relevance"] > 0 for passage in case["passages"])
        for case in valid_cases
        if case["case_id"].endswith("answerable-not-retrieved-0")
    )

    artifact = calibrate_dataset(
        dataset_path,
        expected_signature=signature,
        max_false_acceptance=0.2,
        max_false_abstention=0.2,
    )
    assert artifact["status"] == "validated"
    assert artifact["uncertainty_method"] == UNCERTAINTY_METHOD
    assert set(artifact["validation"]["split_independent_group_counts"].values()) == {
        100
    }
    test_metrics = artifact["validation"]["test"]
    assert (
        test_metrics["false_acceptance"]["group_failure_upper_95"] > 0
    )
    assert test_metrics["false_abstention"]["group_failure_upper_95"] > 0
    ambiguous_corpus = next(
        case["corpus_id"]
        for case in dataset["cases"]
        if case["split"] == "test" and case["intent"] == "ambiguous"
    )
    assert (
        test_metrics["per_corpus"][ambiguous_corpus]["clarification_precision"]["rate"]
        == 1
    )

    repeated_artifact = calibrate_dataset(
        dataset_path,
        expected_signature=signature,
        max_false_acceptance=0.2,
        max_false_abstention=0.2,
    )
    assert json.dumps(artifact, sort_keys=True) == json.dumps(
        repeated_artifact, sort_keys=True
    )

    artifact_bytes = (
        json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    artifact_path = tmp_path / "calibrated.json"
    artifact_path.write_bytes(artifact_bytes)
    digest = calibration_artifact_digest(artifact_bytes)
    loaded = load_calibration_artifact(
        artifact_path, signature, expected_sha256=digest
    )
    assert loaded["trained_data_sha256"] == artifact["trained_data_sha256"]

    answerable_case = next(
        case
        for case in dataset["cases"]
        if case["split"] == "test"
        and case["intent"] == "answerable"
        and case["evidence_sufficient"]
    )
    monkeypatch.setattr(
        assistant_module,
        "extract_retrieval_signals",
        lambda *_args, **_kwargs: (
            answerable_case["query_features"],
            [answerable_case["passages"][0]["features"]],
        ),
    )
    assistant = RAGAssistant(
        retriever,
        _settings(
            mode="enforce",
            artifact=artifact_path,
            artifact_sha256=digest,
        ),
        llm=FakeLLM(),
    )
    result = assistant.answer("What is deployment?")
    assert result.answer_status == "answered"
    assert result.abstention["outcome"] == "sufficient"


def test_decision_evaluation_reports_stratified_rates_and_intervals():
    patterns = [
        {"intent": "answerable", "evidence_sufficient": True, "ambiguous": False},
        {"intent": "answerable", "evidence_sufficient": False, "ambiguous": False},
        {"intent": "unsupported", "evidence_sufficient": False, "ambiguous": False},
        {"intent": "out_of_domain", "evidence_sufficient": False, "ambiguous": False},
        {"intent": "ambiguous", "evidence_sufficient": False, "ambiguous": True},
    ]
    cases = [
        {
            **pattern,
            "corpus_id": f"corpus-{index}",
            "query_family": f"family-{index}",
        }
        for index in range(20)
        for pattern in patterns
    ]
    report = evaluate_calibrated_decisions(
        cases,
        [
            decision
            for _ in range(20)
            for decision in (
                "sufficient",
                "sufficient",
                "sufficient",
                "insufficient",
                "ambiguous",
            )
        ],
    )

    assert report["false_acceptance_by_intent"]["unsupported"]["rate"] == 1
    assert report["false_acceptance_by_intent"]["out_of_domain"]["rate"] == 0
    assert report["answerable_pass_rate"] == 1
    assert report["clarification_recall"] == 1
    assert report["evidence_sufficiency_false_acceptance"]["rate"] == 0.5
    assert report["selective_coverage_interval"]["count"] == 100
    assert report["irrelevant_excerpt_presentation_interval"]["count"] == 40


def test_per_corpus_clarification_metrics_count_false_positives_and_negatives():
    cases = [
        {
            "intent": "ambiguous",
            "evidence_sufficient": False,
            "ambiguous": True,
            "corpus_id": "corpus-0",
            "query_family": "family-0",
        },
        {
            "intent": "ambiguous",
            "evidence_sufficient": False,
            "ambiguous": True,
            "corpus_id": "corpus-0",
            "query_family": "family-0",
        },
        {
            "intent": "answerable",
            "evidence_sufficient": True,
            "ambiguous": False,
            "corpus_id": "corpus-0",
            "query_family": "family-0",
        },
        {
            "intent": "unsupported",
            "evidence_sufficient": False,
            "ambiguous": False,
            "corpus_id": "corpus-0",
            "query_family": "family-0",
        },
    ]
    decisions = ["ambiguous", "insufficient", "ambiguous", "insufficient"]
    for index in range(1, MIN_INDEPENDENT_GROUPS):
        cases.extend(
            [
                {
                    "intent": "answerable",
                    "evidence_sufficient": True,
                    "ambiguous": False,
                    "corpus_id": f"corpus-{index}",
                    "query_family": f"family-{index}",
                },
                {
                    "intent": "unsupported",
                    "evidence_sufficient": False,
                    "ambiguous": False,
                    "corpus_id": f"corpus-{index}",
                    "query_family": f"family-{index}",
                },
            ]
        )
        decisions.extend(["sufficient", "insufficient"])

    report = evaluate_calibrated_decisions(cases, decisions)
    corpus_metrics = report["per_corpus"]["corpus-0"]

    assert corpus_metrics["clarification_precision"] == {
        "successes": 1,
        "count": 2,
        "rate": 0.5,
    }
    assert corpus_metrics["clarification_recall"] == {
        "successes": 1,
        "count": 2,
        "rate": 0.5,
    }
    assert (
        report["clarification_precision_interval"]["uncertainty_status"]
        == "not_estimable_insufficient_independent_groups"
    )
    assert (
        report["clarification_precision_interval"]["group_success_lower_95"]
        is None
    )


def test_artifact_loader_rejects_signature_mismatch(tmp_path):
    retriever = _retriever()
    artifact = _artifact(retriever, _settings())
    path = _write_artifact(tmp_path / "artifact.json", artifact)
    expected = dict(artifact["retrieval_configuration"])
    expected["top_k"] += 1

    with pytest.raises(AbstentionError, match="does not match"):
        load_calibration_artifact(
            path,
            expected,
            expected_sha256=calibration_artifact_digest(path.read_bytes()),
        )


@pytest.mark.parametrize(
    "tamper",
    ["models", "thresholds", "report"],
)
def test_artifact_digest_rejects_tampered_protected_contents(tmp_path, tamper):
    retriever = _retriever()
    artifact = _artifact(retriever, _settings())
    path = _write_artifact(tmp_path / "artifact.json", artifact)
    pinned_digest = calibration_artifact_digest(path.read_bytes())

    if tamper == "models":
        artifact["models"]["relevance"]["base"]["bias"] += 0.25
    elif tamper == "thresholds":
        artifact["thresholds"]["sufficiency"] = 0.99
    else:
        artifact["validation"]["test"]["false_abstention"]["errors"] = 1
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(AbstentionError, match="digest does not match"):
        load_calibration_artifact(
            path, artifact["retrieval_configuration"], expected_sha256=pinned_digest
        )


@pytest.mark.parametrize("digest", ["", "not-a-digest", "0" * 64])
def test_artifact_loader_requires_matching_external_digest(tmp_path, digest):
    retriever = _retriever()
    artifact = _artifact(retriever, _settings())
    path = _write_artifact(tmp_path / "artifact.json", artifact)

    with pytest.raises(AbstentionError, match="digest"):
        load_calibration_artifact(
            path, artifact["retrieval_configuration"], expected_sha256=digest
        )
