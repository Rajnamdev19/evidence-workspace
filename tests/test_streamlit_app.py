import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

import rag_assistant.abstention as abstention_module
import streamlit_app as streamlit_app_module
from rag_assistant.abstention import AbstentionError
from rag_assistant.config import Settings


def test_product_branding_uses_accessible_local_svg(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"

    app = AppTest.from_file(str(app_path)).run()

    assert not app.exception
    assert (app_path.parent / "assets" / "evidence_workspace.svg").is_file()
    branding = [element.value for element in app.markdown]
    assert any("Evidence Workspace" in value for value in branding)
    assert any("AI Document Assistant" in value for value in branding)
    accessible_logo = 'alt="Evidence Workspace — AI Document Assistant"'
    assert sum(accessible_logo in value for value in branding) == 1
    assert all(
        "data:image/svg+xml;base64," in value
        for value in branding
        if accessible_logo in value
    )


def test_appearance_defaults_to_light_and_uses_light_tokens(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"

    app = AppTest.from_file(str(app_path)).run()

    assert not app.exception
    assert app.session_state["appearance_mode"] == "Light"
    assert app.radio[0].value == "Light"
    styles = "\n".join(element.value for element in app.markdown)
    assert 'data-testid="stBottom"' in styles
    assert 'data-testid="stChatInput"' in styles
    assert 'section[data-testid="stFileUploaderDropzone"]' in styles
    for selector in (
        'header[data-testid="stHeader"]',
        'button[data-testid="stExpandSidebarButton"]',
        '[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"]',
        'div[data-testid="stBottom"] > div',
        'div[data-testid="stChatInput"] > div',
        'div[data-testid="stChatMessageAvatarCustom"]',
    ):
        assert selector in styles
    assert "button:hover:not(:disabled)" in styles
    assert ":focus-within" in styles
    for token in (
        "--da-canvas: #FAFAF8;",
        "--da-sidebar: #F3F4F6;",
        "--da-surface: #FFFFFF;",
        "--da-text: #202124;",
        "--da-muted: #6B7280;",
        "--da-blue: #2563EB;",
        "--da-border: #E5E7EB;",
        "--da-success: #15803D;",
        "--da-warning: #B7791F;",
        "--da-error: #B42318;",
        "--da-composer-shell: #FAFAF8;",
    ):
        assert token in styles
    assert ".stExpander details > summary" not in styles


def test_dark_appearance_persists_and_preserves_chat_and_index(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run()
    retriever = SimpleNamespace(chunk_count=3, vector_error=None, documents=[])
    message = {"role": "user", "content": "Keep this question"}
    app.session_state["retriever"] = retriever
    app.session_state["ingestion_summary"] = {
        "label": "Test knowledge base",
        "files_processed": 1,
        "pages_processed": 2,
        "characters": 80,
    }
    app.session_state["messages"].append(message)
    app.run()

    app.radio[0].set_value("Dark")
    app.run()

    assert not app.exception
    assert app.session_state["appearance_mode"] == "Dark"
    assert app.session_state["retriever"] is retriever
    assert app.session_state["messages"] == [message]
    dark_styles = "\n".join(element.value for element in app.markdown)
    for token in (
        "--da-canvas: #111318;",
        "--da-sidebar: #191D25;",
        "--da-surface: #202630;",
        "--da-surface-raised: #252C37;",
        "--da-text: #F3F4F6;",
        "--da-muted: #A0A9B8;",
        "--da-border: #343B48;",
        "--da-blue: #7AA2FF;",
        "--da-success: #4CC38A;",
        "--da-warning: #E3B341;",
        "--da-error: #F87171;",
        "--da-citation-surface: #252C37;",
        "--da-composer-shell: #111318;",
        ".stExpander details > summary",
        "color: var(--da-text) !important;",
    ):
        assert token in dark_styles

    app.run()

    assert app.session_state["appearance_mode"] == "Dark"
    assert app.session_state["retriever"] is retriever
    assert app.session_state["messages"] == [message]


def _configure_valid_artifact(monkeypatch, *, mode="disabled"):
    monkeypatch.setenv("ABSTENTION_MODE", mode)
    monkeypatch.setenv("ABSTENTION_ARTIFACT_PATH", "configured-artifact.json")
    monkeypatch.setenv("ABSTENTION_ARTIFACT_SHA256", "a" * 64)
    loader = Mock(return_value={})
    monkeypatch.setattr(abstention_module, "load_calibration_artifact", loader)
    return loader


def _app_test_retriever():
    return SimpleNamespace(
        chunk_count=1,
        documents=[],
        vector_error=None,
        vector_store=None,
        vector_weight=0.0,
        bm25_weight=1.0,
        rrf_k=60,
    )


def test_abstention_artifact_availability_uses_pinned_validator(monkeypatch):
    settings = replace(
        Settings.from_environment(),
        abstention_artifact_path="configured-artifact.json",
        abstention_artifact_sha256="b" * 64,
    )
    signature = {"mode": "bm25"}
    retriever = object()
    signature_builder = Mock(return_value=signature)
    artifact_loader = Mock(return_value={})
    monkeypatch.setattr(
        streamlit_app_module, "retrieval_signature", signature_builder
    )
    monkeypatch.setattr(
        streamlit_app_module, "load_calibration_artifact", artifact_loader
    )

    assert streamlit_app_module._abstention_artifact_is_available(
        settings, retriever
    )
    signature_builder.assert_called_once_with(retriever, settings)
    artifact_loader.assert_called_once_with(
        "configured-artifact.json",
        signature,
        expected_sha256="b" * 64,
    )

    artifact_loader.reset_mock()
    assert not streamlit_app_module._abstention_artifact_is_available(
        replace(settings, abstention_artifact_path=None), retriever
    )
    assert not streamlit_app_module._abstention_artifact_is_available(
        replace(settings, abstention_artifact_sha256=None), retriever
    )
    assert not streamlit_app_module._abstention_artifact_is_available(
        settings, None
    )
    artifact_loader.assert_not_called()

    artifact_loader.side_effect = AbstentionError("artifact validation failed")
    assert not streamlit_app_module._abstention_artifact_is_available(
        settings, retriever
    )


def test_evidence_abstention_toggle_defaults_off_and_persists(monkeypatch):
    _configure_valid_artifact(monkeypatch)
    app = _app_with_local_access(monkeypatch)
    app.session_state["retriever"] = _app_test_retriever()
    app.run()

    toggle = next(
        item for item in app.checkbox if item.label == "Experimental — Evidence Abstention"
    )
    assert not toggle.disabled
    assert toggle.value is False
    assert app.session_state["experimental_evidence_abstention"] is False
    assert any(
        "may occasionally reject answerable questions" in item.value
        for item in app.caption
    )

    toggle.set_value(True)
    app.run()

    assert not app.exception
    assert app.session_state["experimental_evidence_abstention"] is True
    assert next(
        item for item in app.checkbox if item.label == "Experimental — Evidence Abstention"
    ).value is True


def test_evidence_abstention_toggle_isolated_between_streamlit_sessions(monkeypatch):
    _configure_valid_artifact(monkeypatch)
    first_session = _app_with_local_access(monkeypatch)
    second_session = _app_with_local_access(monkeypatch)
    first_session.session_state["retriever"] = _app_test_retriever()
    second_session.session_state["retriever"] = _app_test_retriever()
    first_session.run()
    second_session.run()

    next(
        item
        for item in first_session.checkbox
        if item.label == "Experimental — Evidence Abstention"
    ).set_value(True)
    first_session.run()

    assert first_session.session_state["experimental_evidence_abstention"] is True
    assert second_session.session_state["experimental_evidence_abstention"] is False


def test_invalid_artifact_disables_toggle_and_clears_stale_session_choice(
    monkeypatch,
):
    artifact_loader = _configure_valid_artifact(monkeypatch)
    app = _app_with_local_access(monkeypatch)
    app.session_state["retriever"] = _app_test_retriever()
    app.run()

    toggle = next(
        item for item in app.checkbox if item.label == "Experimental — Evidence Abstention"
    )
    assert not toggle.disabled
    toggle.set_value(True)
    app.run()
    assert app.session_state["experimental_evidence_abstention"] is True

    artifact_loader.side_effect = AbstentionError("artifact digest mismatch")
    app.run()

    assert not app.exception
    assert app.session_state["experimental_evidence_abstention"] is False
    toggle = next(
        item for item in app.checkbox if item.label == "Experimental — Evidence Abstention"
    )
    assert toggle.disabled
    assert not toggle.value
    assert any(
        item.value
        == (
            "Evidence Abstention is currently unavailable because the administrator "
            "has not configured a valid calibration artifact."
        )
        for item in app.info
    )


def test_administrator_enforcement_cannot_be_disabled_by_session(monkeypatch):
    _configure_valid_artifact(monkeypatch, mode="enforce")
    app = _app_with_local_access(monkeypatch)
    app.session_state["retriever"] = _app_test_retriever()
    app.run()

    toggle = next(
        item for item in app.checkbox if item.label == "Experimental — Evidence Abstention"
    )
    assert toggle.disabled
    assert not toggle.value
    assert any(
        "cannot disable that policy" in item.value for item in app.caption
    )


def test_session_abstention_override_is_local_and_preserves_admin_enforcement(
    monkeypatch,
):
    monkeypatch.setenv("ABSTENTION_MODE", "disabled")
    settings = Settings.from_environment()
    effective_settings = streamlit_app_module._settings_for_abstention_session(
        settings, enabled=True
    )

    assert settings.abstention_mode == "disabled"
    assert (
        streamlit_app_module._settings_for_abstention_session(
            settings, enabled=False
        )
        is settings
    )
    assert effective_settings.abstention_mode == "enforce"
    assert effective_settings is not settings
    assert os.environ["ABSTENTION_MODE"] == "disabled"

    monkeypatch.setenv("ABSTENTION_MODE", "enforce")
    enforced_settings = Settings.from_environment()
    assert (
        streamlit_app_module._settings_for_abstention_session(
            enforced_settings, enabled=False
        )
        is enforced_settings
    )


def test_abstention_setup_errors_are_explained_to_users():
    assert "calibration artifact" in streamlit_app_module._friendly_error(
        streamlit_app_module.AssistantError(
            "Enforced abstention requires ABSTENTION_ARTIFACT_PATH."
        )
    )
    assert "no answer was generated" in streamlit_app_module._friendly_error(
        streamlit_app_module.AssistantError(
            "Enforced abstention cannot evaluate the active retrieval result."
        )
    )


def test_openai_data_transmission_notice_is_visible_before_upload(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"

    app = AppTest.from_file(str(app_path)).run()

    assert not app.exception
    assert any("AI Document Assistant" in text.value for text in app.markdown)
    assert any("Provider settings" in expander.label for expander in app.expander)
    assert any("Keyword-only mode" in text.value for text in app.markdown)
    provider_copy = "\n".join(text.value for text in app.markdown).lower()
    assert "retrieved evidence excerpts" in provider_copy
    assert "fallback answers" not in provider_copy
    assert any("Provider data use" in text.value for text in app.markdown)
    markdown = [text.value for text in app.markdown]
    captions = [text.value for text in app.caption]
    privacy_text = markdown + captions
    assert any(
        "uploaded document text and chunks may be sent to OpenAI" in text
        for text in privacy_text
    )
    assert any(
        "retrieved passages may be sent for answer generation" in text
        for text in privacy_text
    )
    assert any(
        "recent conversation history may be sent" in text for text in privacy_text
    )
    assert any(
        "authorized to share with the configured provider" in text
        for text in privacy_text
    )
    assert any("Knowledge base" in text.value for text in app.markdown)
    assert any("Empty" in text.value for text in app.markdown)
    assert not any(
        '<div class="da-composer-clearance" aria-hidden="true"></div>' in text.value
        for text in app.markdown
    )


def test_upload_limits_are_visible_in_sidebar(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"

    app = AppTest.from_file(str(app_path)).run()

    assert not app.exception
    upload_copy = "\n".join(item.value for item in app.markdown)
    assert "10 MB per file" in upload_copy
    assert "up to 10 files" in upload_copy
    assert "50 MB total" in upload_copy


def test_openai_enabled_provider_status(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run()

    assert not app.exception
    assert any("OpenAI enabled" in text.value for text in app.markdown)
    assert any(
        "semantic retrieval and synthesized answers" in text.value.lower()
        for text in app.markdown
    )


def test_ready_and_partial_knowledge_base_status_cards(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"

    app = AppTest.from_file(str(app_path)).run()
    app.session_state["retriever"] = SimpleNamespace(chunk_count=8, vector_error=None)
    app.session_state["ingestion_summary"] = {
        "label": "Uploaded documents",
        "files_processed": 2,
        "pages_processed": 6,
        "characters": 12345,
        "errors": [],
    }
    app.run()
    assert any("Ready" in text.value for text in app.markdown)
    assert any("12,345" in text.value for text in app.markdown)

    app.session_state["ingestion_summary"]["errors"] = ["bad.pdf: extraction failed"]
    app.run()
    assert any("Partially ready" in text.value for text in app.markdown)
    assert any("Ingestion messages" in expander.label for expander in app.expander)


def test_failed_knowledge_base_status_card(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run()
    app.session_state["retriever"] = None
    app.session_state["ingestion_summary"] = {
        "label": "Uploaded documents",
        "files_processed": 0,
        "pages_processed": 0,
        "characters": 0,
        "errors": ["No readable documents were found."],
    }

    app.run()

    assert not app.exception
    assert any("Index failed" in text.value for text in app.markdown)


def test_load_samples_still_builds_a_knowledge_base(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run()

    load_samples = next(button for button in app.button if button.label == "Load samples")
    load_samples.click()
    app.run()

    assert not app.exception
    retriever = app.session_state["retriever"]
    assert retriever is not None
    assert retriever.chunk_count > 0
    assert any("Ready" in text.value for text in app.markdown)


def test_source_expander_displays_each_citation_chunk_id(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run()
    markdown_preview = "## Evidence heading\n\nA **bold** source passage."
    full_passage = markdown_preview + "\n\nAdditional source text not shown in the preview."
    app.session_state["retriever"] = SimpleNamespace(
        chunk_count=2,
        vector_error=None,
        documents=[
            SimpleNamespace(
                metadata={"chunk_id": "first-chunk"},
                page_content=full_passage,
            ),
            SimpleNamespace(
                metadata={"chunk_id": "second-chunk"},
                page_content="second evidence",
            ),
        ],
    )
    app.session_state["messages"].append(
        {
            "role": "assistant",
            "content": "Evidence from [S1] and [S2].",
            "sources": [
                {
                    "source": "first.md",
                    "location": "page 1",
                    "score": 0.9,
                    "preview": markdown_preview,
                    "chunk_id": "first-chunk",
                },
                {
                    "source": "second.md",
                    "location": "page 2",
                    "score": 0.8,
                    "preview": "second evidence",
                    "chunk_id": "second-chunk",
                },
            ],
            "metrics": {},
        }
    )

    app.run()

    assert not app.exception
    assert any(element.value == markdown_preview for element in app.markdown)
    assert any(element.value == full_passage for element in app.markdown)
    expander_labels = [expander.label for expander in app.expander]
    assert "Sources used for this answer" in expander_labels
    assert "Full original passage" in expander_labels
    assert "Technical details" in expander_labels
    technical_ids = [element.value for element in app.code]
    assert "first-chunk" in technical_ids
    assert "second-chunk" in technical_ids


def test_new_chat_clears_messages_without_removing_knowledge_base(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run()
    retriever = SimpleNamespace(chunk_count=3, vector_error=None, documents=[])
    app.session_state["retriever"] = retriever
    app.session_state["ingestion_summary"] = {
        "files_processed": 1,
        "pages_processed": 1,
        "characters": 80,
    }
    app.session_state["messages"].append(
        {"role": "user", "content": "Question to clear"}
    )
    app.run()

    next(button for button in app.button if button.label == "New chat").click()
    app.run()

    assert not app.exception
    assert app.session_state["messages"] == []
    assert app.session_state["retriever"] is retriever


def test_ready_workspace_shows_starting_prompt_buttons(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run()
    app.session_state["retriever"] = SimpleNamespace(chunk_count=8, vector_error=None)
    app.session_state["ingestion_summary"] = {
        "label": "Uploaded documents",
        "files_processed": 2,
        "pages_processed": 6,
        "characters": 12345,
        "errors": [],
    }

    app.run()

    assert not app.exception
    assert any("Knowledge base ready" in text.value for text in app.markdown)
    assert any(
        "What are the main principles in the documents?" == button.label
        for button in app.button
    )


def test_suggested_question_uses_extractive_answer_without_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    monkeypatch.setenv("ABSTENTION_MODE", "disabled")
    monkeypatch.setenv("ABSTENTION_ARTIFACT_PATH", "")
    monkeypatch.setenv("ABSTENTION_ARTIFACT_SHA256", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run()

    next(button for button in app.button if button.label == "Load samples").click()
    app.run()
    toggle = next(
        item for item in app.checkbox if item.label == "Experimental — Evidence Abstention"
    )
    assert toggle.disabled
    assert any(
        item.value
        == (
            "Evidence Abstention is currently unavailable because the administrator "
            "has not configured a valid calibration artifact."
        )
        for item in app.info
    )
    next(
        button
        for button in app.button
        if button.label == "What are the main principles in the documents?"
    ).click()
    app.run()

    assert not app.exception
    messages = app.session_state["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[-1]["metrics"]["generation_mode"] == "extractive_fallback"
    assert messages[-1]["metrics"]["answer_status"] == "evidence_only"
    assert "OpenAI generation is not configured" in messages[-1]["content"]
    assert "authentication is unavailable" not in messages[-1]["content"].lower()
    assert "Retrieved evidence excerpts (not a generated answer):" in messages[-1]["content"]
    assert messages[-1]["sources"]


def test_answer_message_displays_compact_metadata(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run()
    app.session_state["retriever"] = SimpleNamespace(
        chunk_count=8,
        vector_error=None,
        vector_store=None,
    )
    app.session_state["messages"].append(
        {
            "role": "assistant",
            "content": "Grounded answer [S1].",
            "sources": [
                {
                    "source": "first.md",
                    "location": "page 1",
                    "score": 0.9,
                    "preview": "first evidence",
                    "chunk_id": "first-chunk",
                }
            ],
            "metrics": {
                "retrieved_chunks": 1,
                "latency_ms": 12,
                "generation_mode": "extractive_fallback",
                "answer_status": "evidence_only",
            },
        }
    )

    app.run()

    assert not app.exception
    markdown = [text.value for text in app.markdown]
    assert any("BM25" in text for text in markdown)
    assert any("Extractive fallback (evidence only)" in text for text in markdown)
    assert any(
        '<div class="da-composer-clearance" aria-hidden="true"></div>' in text
        for text in markdown
    )


def test_gate_abstention_is_not_attributed_to_language_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run()
    app.session_state["retriever"] = SimpleNamespace(
        chunk_count=0,
        vector_error=None,
        vector_store=None,
    )
    app.session_state["messages"].append(
        {
            "role": "assistant",
            "content": "The uploaded documents do not provide enough evidence.",
            "sources": [],
            "metrics": {
                "retrieved_chunks": 0,
                "latency_ms": 1,
                "generation_mode": "abstention_gate",
                "answer_status": "abstained",
            },
        }
    )

    app.run()

    assert not app.exception
    markdown = [text.value for text in app.markdown]
    assert any("Evidence gate abstained" in text for text in markdown)
    assert not any("Model abstained" in text for text in markdown)
    assert any("do not provide enough evidence" in text for text in markdown)


def test_development_mode_without_access_code_remains_usable(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"

    app = AppTest.from_file(str(app_path)).run()

    assert not app.exception
    assert any(button.label == "New chat" for button in app.button)
    assert "messages" in app.session_state


def test_production_mode_without_access_code_fails_closed(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("APP_ACCESS_CODE", " ")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"

    app = AppTest.from_file(str(app_path)).run()

    assert not app.exception
    assert any("APP_ACCESS_CODE is configured" in item.value for item in app.error)
    assert not any(button.label == "New chat" for button in app.button)
    assert not app.file_uploader
    assert "messages" not in app.session_state


def test_production_access_gate_rejects_wrong_code_and_preserves_session(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("APP_ACCESS_CODE", "correct-test-code")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run()

    assert not app.exception
    assert any(item.label == "Shared access code" for item in app.text_input)
    assert not any(button.label == "New chat" for button in app.button)

    next(item for item in app.text_input if item.label == "Shared access code").set_value(
        "incorrect"
    )
    app.run()
    assert not any(button.label == "New chat" for button in app.button)
    assert any("shared access code" in item.value.lower() for item in app.info)

    next(item for item in app.text_input if item.label == "Shared access code").set_value(
        "correct-test-code"
    )
    app.run()

    assert not app.exception
    assert any(button.label == "New chat" for button in app.button)
    assert any(item.value == "Access code accepted." for item in app.success)
    rendered_messages = [
        item.value
        for collection in (app.markdown, app.info, app.success, app.error)
        for item in collection
    ]
    assert all("correct-test-code" not in message for message in rendered_messages)

    retriever = SimpleNamespace(chunk_count=1, vector_error=None, documents=[])
    message = {"role": "user", "content": "Preserve this session"}
    app.session_state["retriever"] = retriever
    app.session_state["messages"].append(message)
    app.run()

    assert not app.exception
    assert app.session_state["retriever"] is retriever
    assert app.session_state["messages"] == [message]


def _upload_settings(monkeypatch) -> Settings:
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "10")
    monkeypatch.setenv("MAX_FILES", "10")
    monkeypatch.setenv("MAX_TOTAL_UPLOAD_MB", "50")
    monkeypatch.setattr("streamlit.get_option", lambda name: 10)
    return Settings.from_environment()


def test_upload_selection_accepts_files_within_all_limits(monkeypatch):
    settings = _upload_settings(monkeypatch)
    files = [
        SimpleNamespace(name=f"{index}.txt", size=10 * 1024 * 1024)
        for index in range(5)
    ]

    assert streamlit_app_module._validate_upload_selection(files, settings) is None


def test_upload_selection_rejects_more_than_ten_files(monkeypatch):
    settings = _upload_settings(monkeypatch)
    files = [SimpleNamespace(name=f"{index}.txt", size=1) for index in range(11)]

    error = streamlit_app_module._validate_upload_selection(files, settings)

    assert error is not None
    assert "limit is 10" in error


def test_upload_selection_rejects_individual_file_over_ten_mb(monkeypatch):
    settings = _upload_settings(monkeypatch)
    files = [SimpleNamespace(name="large.txt", size=10 * 1024 * 1024 + 1)]

    error = streamlit_app_module._validate_upload_selection(files, settings)

    assert error is not None
    assert "per-file limit" in error


def test_upload_selection_rejects_aggregate_size_over_fifty_mb(monkeypatch):
    settings = _upload_settings(monkeypatch)
    files = [
        SimpleNamespace(name=f"{index}.txt", size=9 * 1024 * 1024)
        for index in range(6)
    ]

    error = streamlit_app_module._validate_upload_selection(files, settings)

    assert error is not None
    assert "aggregate limit" in error


def test_rejected_uploads_skip_copy_and_index(monkeypatch):
    settings = _upload_settings(monkeypatch)
    rejected_selections = [
        [SimpleNamespace(name="large.txt", size=10 * 1024 * 1024 + 1)],
        [SimpleNamespace(name=f"{index}.txt", size=1) for index in range(11)],
        [
            SimpleNamespace(name=f"{index}.txt", size=9 * 1024 * 1024)
            for index in range(6)
        ],
    ]
    payload_from_upload = Mock()
    build_index = Mock()
    monkeypatch.setattr(streamlit_app_module, "payload_from_upload", payload_from_upload)
    monkeypatch.setattr(streamlit_app_module, "_build_index", build_index)

    for selection in rejected_selections:
        assert streamlit_app_module._process_upload_selection(selection, settings)
    payload_from_upload.assert_not_called()
    build_index.assert_not_called()


def test_rejected_upload_preserves_existing_knowledge_base(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "1")
    monkeypatch.setenv("MAX_TOTAL_UPLOAD_MB", "50")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run()
    existing_index = SimpleNamespace(chunk_count=1, vector_error=None, documents=[])
    existing_summary = {
        "label": "Existing index",
        "files_processed": 1,
        "pages_processed": 1,
        "characters": 10,
        "errors": [],
    }
    app.session_state["retriever"] = existing_index
    app.session_state["ingestion_summary"] = existing_summary
    app.run()

    app.file_uploader[0].set_value(
        ("too-large.txt", b"x" * (1024 * 1024 + 1), "text/plain")
    )
    app.run()
    next(button for button in app.button if button.label == "Build index").click()
    app.run()

    assert not app.exception
    assert any("per-file limit" in item.value for item in app.error)
    assert app.session_state["retriever"] is existing_index
    assert app.session_state["ingestion_summary"] == existing_summary


def _app_with_local_access(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    return AppTest.from_file(str(app_path)).run()


def test_unreadable_upload_preserves_active_index_and_conversation(monkeypatch):
    app = _app_with_local_access(monkeypatch)
    existing_index = SimpleNamespace(chunk_count=1, vector_error=None, documents=[])
    existing_summary = {
        "label": "Existing index",
        "files_processed": 1,
        "pages_processed": 1,
        "characters": 10,
        "errors": [],
    }
    existing_messages = [{"role": "user", "content": "Keep this conversation"}]
    app.session_state["retriever"] = existing_index
    app.session_state["ingestion_summary"] = existing_summary
    app.session_state["index_label"] = "Existing index"
    app.session_state["messages"] = existing_messages
    app.run()

    app.file_uploader[0].set_value(("broken.txt", b"\xff", "text/plain"))
    app.run()
    next(button for button in app.button if button.label == "Build index").click()
    app.run()

    assert not app.exception
    assert any("remains active" in item.value for item in app.error)
    assert app.session_state["retriever"] is existing_index
    assert app.session_state["ingestion_summary"] == existing_summary
    assert app.session_state["messages"] == existing_messages


def test_unreadable_upload_without_active_index_reports_failure(monkeypatch):
    app = _app_with_local_access(monkeypatch)

    app.file_uploader[0].set_value(("broken.txt", b"\xff", "text/plain"))
    app.run()
    next(button for button in app.button if button.label == "Build index").click()
    app.run()

    assert not app.exception
    assert app.session_state["retriever"] is None
    assert app.session_state["ingestion_summary"]["errors"]
    assert any("No readable documents were found" in item.value for item in app.error)


def test_successful_upload_replaces_active_index_and_clears_conversation(
    monkeypatch,
):
    app = _app_with_local_access(monkeypatch)
    existing_index = SimpleNamespace(chunk_count=1, vector_error=None, documents=[])
    app.session_state["retriever"] = existing_index
    app.session_state["index_label"] = "Previous index"
    app.session_state["messages"] = [{"role": "user", "content": "Old question"}]
    app.run()

    app.file_uploader[0].set_value(
        ("replacement.md", b"The replacement document contains new evidence.", "text/markdown")
    )
    app.run()
    next(button for button in app.button if button.label == "Build index").click()
    app.run()

    assert not app.exception
    assert app.session_state["retriever"] is not existing_index
    assert app.session_state["ingestion_summary"]["label"] == "Uploaded documents"
    assert app.session_state["messages"] == []


def test_partial_ingestion_still_replaces_active_index(monkeypatch):
    app = _app_with_local_access(monkeypatch)
    existing_index = SimpleNamespace(chunk_count=1, vector_error=None, documents=[])
    app.session_state["retriever"] = existing_index
    app.session_state["index_label"] = "Previous index"
    app.run()

    app.file_uploader[0].set_value(
        [
            ("replacement.txt", b"Readable replacement content.", "text/plain"),
            ("unreadable.txt", b"\xff", "text/plain"),
        ]
    )
    app.run()
    next(button for button in app.button if button.label == "Build index").click()
    app.run()

    assert not app.exception
    assert app.session_state["retriever"] is not existing_index
    errors = app.session_state["ingestion_summary"]["errors"]
    assert len(errors) == 1
    assert errors[0].startswith("unreadable.txt:")


def test_clear_knowledge_base_removes_index_and_conversation(monkeypatch):
    app = _app_with_local_access(monkeypatch)
    app.session_state["retriever"] = SimpleNamespace(chunk_count=2, documents=[])
    app.session_state["ingestion_summary"] = {"label": "Test index"}
    app.session_state["index_label"] = "Test index"
    app.session_state["messages"] = [{"role": "user", "content": "Question"}]
    app.run()

    next(button for button in app.button if button.label == "Clear knowledge base").click()
    app.run()

    assert not app.exception
    assert app.session_state["retriever"] is None
    assert app.session_state["ingestion_summary"] is None
    assert app.session_state["index_label"] is None
    assert app.session_state["messages"] == []


def test_feedback_and_transcript_download_controls_are_available(monkeypatch):
    app = _app_with_local_access(monkeypatch)
    app.session_state["retriever"] = SimpleNamespace(
        chunk_count=1,
        vector_store=None,
        documents=[],
    )
    app.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Evidence-backed answer.",
            "sources": [],
            "metrics": {
                "retrieved_chunks": 0,
                "latency_ms": 1,
                "generation_mode": "openai",
                "answer_status": "answered",
            },
        }
    ]
    app.session_state["metrics"] = [{}]
    app.run()

    assert not app.exception
    assert any(button.label == "Helpful" for button in app.button)
    assert len(app.download_button) == 1
    assert app.download_button[0].label == "Download"

    next(button for button in app.button if button.label == "Helpful").click()
    app.run()

    assert app.session_state["messages"][0]["feedback"] == "helpful"
    assert app.session_state["metrics"][-1]["feedback"] == "helpful"
