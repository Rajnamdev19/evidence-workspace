"""Streamlit entrypoint for the AI Document Assistant."""

from __future__ import annotations

import base64
import hmac
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from rag_assistant.abstention import (
    AbstentionError,
    load_calibration_artifact,
    retrieval_signature,
)
from rag_assistant.assistant import AssistantError, RAGAssistant
from rag_assistant.config import OPENAI_MAX_RETRIES, Settings
from rag_assistant.ingestion import (
    FilePayload,
    UploadedFileLike,
    chunk_documents,
    load_file_payloads,
    payload_from_upload,
)
from rag_assistant.observability import record_from_result, summarize
from rag_assistant.retrieval import HybridRetriever

load_dotenv()
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = BASE_DIR / "data" / "samples"
LOGO_PATH = BASE_DIR / "assets" / "evidence_workspace.svg"
EVIDENCE_ABSTENTION_STATE_KEY = "experimental_evidence_abstention"
LOGO_DATA_URI = (
    "data:image/svg+xml;base64," + base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
)
_OPENAI_PRIVACY_NOTICE = (
    "OpenAI data use: When OpenAI features are enabled, uploaded document text and chunks may "
    "be sent to OpenAI for embedding generation. User questions and retrieved passages may be "
    "sent for answer generation; recent conversation history may be sent when follow-up query "
    "rewriting is used. Only upload documents you are authorized to share with the configured "
    "provider."
)

_DESIGN_CSS = """
<style>
:root {
    --da-canvas: #FAFAF8;
    --da-sidebar: #F3F4F6;
    --da-surface: #FFFFFF;
    --da-surface-raised: #F3F4F6;
    --da-text: #202124;
    --da-muted: #6B7280;
    --da-blue: #2563EB;
    --da-border: #E5E7EB;
    --da-success: #15803D;
    --da-warning: #B7791F;
    --da-error: #B42318;
    --da-hover: #F3F4F6;
    --da-primary-contrast: #FFFFFF;
    --da-citation-surface: #F3F4F6;
    --da-composer-shell: #FAFAF8;
    --da-info-surface: rgba(37, 99, 235, 0.05);
    --da-selection: rgba(37, 99, 235, 0.18);
    --da-shadow: 0 5px 22px rgba(32, 33, 36, 0.08);
    --da-radius: 12px;
    --da-font: Inter, ui-sans-serif, system-ui, -apple-system,
        BlinkMacSystemFont, "Segoe UI", sans-serif;
    --primary-color: var(--da-blue);
    --background-color: var(--da-canvas);
    --secondary-background-color: var(--da-sidebar);
    --text-color: var(--da-text);
    color-scheme: light;
}

.stApp {
    background: var(--da-canvas);
    color: var(--da-text);
    overflow-x: clip;
    font-family: var(--da-font);
    --primary-color: var(--da-blue);
    --background-color: var(--da-canvas);
    --secondary-background-color: var(--da-sidebar);
    --text-color: var(--da-text);
}

section.stSidebar,
section.stSidebar > div {
    background: var(--da-sidebar);
    color: var(--da-text);
    --primary-color: var(--da-blue);
    --background-color: var(--da-canvas);
    --secondary-background-color: var(--da-sidebar);
    --text-color: var(--da-text);
}

@media (min-width: 769px) {
    section.stSidebar {
        width: 16.25rem !important;
        min-width: 16.25rem !important;
    }
}

.block-container {
    box-sizing: border-box;
    max-width: 920px;
    padding: 0.85rem 1.5rem 8rem;
    width: 100%;
}

.stApp :focus-visible,
section.stSidebar :focus-visible {
    outline: 3px solid var(--da-blue) !important;
    outline-offset: 2px !important;
}

.stApp p,
.stApp li {
    overflow-wrap: anywhere;
}

.stApp pre,
section.stSidebar pre {
    box-sizing: border-box;
    max-width: 100%;
    overflow-wrap: anywhere;
    white-space: pre-wrap;
}

.stApp pre code,
section.stSidebar pre code {
    overflow-wrap: anywhere !important;
    white-space: pre-wrap !important;
}

.stApp code,
section.stSidebar code {
    overflow-wrap: anywhere;
    word-break: break-word;
}

.da-brand-logo {
    display: block;
    flex: 0 0 auto;
    width: 38px;
    height: 38px;
}

.da-sidebar-brand strong {
    margin: 0;
    color: var(--da-text);
    font-size: 0.9rem;
    line-height: 1.25;
    letter-spacing: -0.02em;
}

.da-sidebar-brand span {
    display: block;
    margin: 0.18rem 0 0;
    color: var(--da-muted);
    font-size: 0.72rem;
}

.da-header-rule {
    margin: 0.75rem 0 1rem;
    border-color: var(--da-border);
}

.da-status-chip {
    display: inline-block;
    border: 1px solid var(--da-border);
    border-radius: 999px;
    background: var(--da-surface);
    color: var(--da-text);
    padding: 0.38rem 0.68rem;
    font-size: 0.76rem;
    font-weight: 700;
    text-align: center;
}

.da-sidebar-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    margin: 0 0 0.9rem;
    padding: 0.35rem 0 0.8rem;
    border-bottom: 1px solid var(--da-border);
}

.da-sidebar-brand .da-brand-logo {
    width: 38px;
    height: 38px;
}

.da-section-label {
    margin: 1.15rem 0 0.45rem;
    color: var(--da-muted);
    font-size: 0.69rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.da-upload-area {
    margin: 0.5rem 0 0.55rem;
    padding: 0.65rem 0;
    border-bottom: 1px solid var(--da-border);
}

.da-upload-area strong {
    display: block;
    color: var(--da-text);
    font-size: 0.8rem;
    font-weight: 650;
}

.da-upload-area span {
    display: block;
    margin-top: 0.2rem;
    color: var(--da-muted);
    font-size: 0.72rem;
    line-height: 1.4;
}

.da-privacy-card {
    margin: 0.45rem 0;
    padding: 0.55rem 0.65rem;
    border-left: 3px solid var(--da-blue);
    border-radius: 4px;
    background: var(--da-info-surface);
}

.da-privacy-card p {
    margin: 0.2rem 0 0;
    color: var(--da-muted);
    font-size: 0.72rem;
    line-height: 1.45;
}

.da-privacy-card strong {
    color: var(--da-text);
    font-size: 0.74rem;
}

.da-provider-card {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    padding: 0.55rem 0;
    color: var(--da-text);
    font-size: 0.76rem;
}

.da-status-dot {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    color: inherit;
    font-size: 0.74rem;
    font-weight: 700;
}

.da-status-dot::before {
    content: "";
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--da-muted);
}

.da-status-dot.ready::before {
    background: var(--da-success);
}

.da-status-dot.warning::before {
    background: var(--da-warning);
}

.da-status-dot.failed::before {
    background: var(--da-error);
}

.da-kb-metrics {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.65rem 0.75rem;
    margin: 0.7rem 0 0.3rem;
}

.da-kb-metric {
    min-width: 0;
}

.da-kb-metric strong,
.da-kb-metric span {
    display: block;
}

.da-kb-metric strong {
    color: var(--da-text);
    font-size: 0.92rem;
    font-weight: 650;
}

.da-kb-metric span {
    margin-top: 0.1rem;
    color: var(--da-muted);
    font-size: 0.66rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.da-kb-card {
    margin-top: 0.9rem;
    padding: 0.75rem 0;
    border-top: 1px solid var(--da-border);
}

.da-card-title {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    color: var(--da-text);
    font-size: 0.78rem;
    font-weight: 650;
}

.da-kb-card p {
    margin: 0.28rem 0 0;
    color: var(--da-muted);
    font-size: 0.74rem;
    line-height: 1.45;
}

.da-provider-detail {
    margin: 0 0 0.5rem;
    color: var(--da-muted);
    font-size: 0.72rem;
    line-height: 1.45;
}

.da-empty-state,
.da-ready-state {
    max-width: 720px;
    margin: 2rem auto 1.5rem;
    padding: 0.25rem 0;
}

.da-empty-state h2,
.da-ready-state h2 {
    margin: 0 0 0.45rem;
    color: var(--da-text);
    font-size: clamp(1.5rem, 3vw, 2rem);
    letter-spacing: -0.025em;
}

.da-empty-state p,
.da-ready-state p {
    color: var(--da-muted);
    font-size: 0.97rem;
    line-height: 1.65;
}

.da-ready-context {
    margin: 0 0 1.5rem;
    color: var(--da-muted);
    font-size: 0.84rem;
}

.da-message-role {
    margin: 0 0 0.35rem;
    color: var(--da-muted);
    font-size: 0.74rem;
    font-weight: 650;
    letter-spacing: 0.02em;
}

.da-fallback-note {
    margin: 0 0 0.7rem;
    padding: 0.45rem 0.65rem;
    border-left: 2px solid var(--da-warning);
    color: var(--da-muted);
    font-size: 0.78rem;
}

.da-answer-card {
    margin: 0;
}

.da-answer-card p,
.da-answer-card li {
    color: var(--da-text);
    font-size: 1rem;
    line-height: 1.72;
}

.da-answer-card strong {
    color: var(--da-text);
}

.da-answer-card code {
    border: 1px solid var(--da-border);
    border-radius: 5px;
    background: var(--da-citation-surface);
    color: var(--da-text);
}

.da-citation {
    color: var(--da-blue);
    font-weight: 700;
}

.da-metadata-row {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.4rem 0.85rem;
    margin: 0.9rem 0 0.2rem;
    padding-top: 0.7rem;
    border-top: 1px solid var(--da-border);
    color: var(--da-muted);
    font-size: 0.75rem;
}

.da-metadata-row strong {
    color: var(--da-muted);
    font-weight: 600;
}

.da-composer-hint {
    margin: 0 0 0.35rem;
    color: var(--da-muted);
    font-size: 0.74rem;
    text-align: center;
}

.da-composer-clearance {
    height: 6.5rem;
}

/* Streamlit component hooks are isolated here; no generated Emotion classes are used. */
.stButton > button,
section.stSidebar button,
.stChatInput button {
    min-height: 42px;
    border-radius: 9px;
    border: 1px solid var(--da-border);
    color: var(--da-text);
    font-family: var(--da-font);
    font-weight: 600;
}

.stButton > button[kind="primary"] {
    border-color: var(--da-blue);
    background: var(--da-blue);
    color: var(--da-primary-contrast);
}

.stButton > button:hover,
section.stSidebar button:hover,
.stChatInput button:hover {
    border-color: var(--da-muted);
    background: var(--da-hover);
}

.stButton > button[kind="primary"]:hover {
    border-color: var(--da-blue);
    background: var(--da-blue);
}

.stChatMessage {
    box-sizing: border-box;
    max-width: 100%;
    min-width: 0;
    padding: 0.65rem 0;
    border: 0;
    background: transparent;
    color: var(--da-text);
}

.stChatMessage p,
.stChatMessage li,
.stChatMessage h1,
.stChatMessage h2,
.stChatMessage h3,
.stChatMessage td,
.stChatMessage th {
    color: var(--da-text);
}

.stChatMessage p code,
.stChatMessage li code {
    padding: 0.08rem 0.28rem;
    border: 1px solid var(--da-border);
    border-radius: 5px;
    background: var(--da-citation-surface);
    color: var(--da-blue);
}

.stChatInput {
    border: 1px solid var(--da-border);
    border-radius: 18px;
    background: var(--da-surface);
    box-shadow: var(--da-shadow);
}

.stChatInput textarea {
    background: var(--da-surface);
    font-family: var(--da-font);
    font-size: 0.96rem;
}

.stChatInput textarea::placeholder {
    color: var(--da-muted);
    opacity: 1;
}

header[data-testid="stHeader"] {
    background: var(--da-canvas) !important;
    color: var(--da-text);
}

header[data-testid="stHeader"] button[data-testid="stExpandSidebarButton"] {
    border-color: var(--da-border);
    background: var(--da-canvas);
    color: var(--da-text);
}

header[data-testid="stHeader"] button[data-testid="stExpandSidebarButton"]:hover {
    border-color: var(--da-border);
    background: var(--da-hover);
    color: var(--da-text);
}

header[data-testid="stHeader"] button[data-testid="stExpandSidebarButton"]:focus-visible {
    outline: 3px solid var(--da-blue) !important;
    outline-offset: 2px !important;
}

header[data-testid="stHeader"] button[data-testid="stExpandSidebarButton"]
[data-testid="stIconMaterial"],
section.stSidebar [data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"] {
    color: var(--da-text) !important;
}

.stExpander {
    border: 1px solid var(--da-border);
    border-radius: var(--da-radius);
    background: var(--da-surface);
    color: var(--da-text);
}

.stAlert {
    border-radius: var(--da-radius);
    border-color: var(--da-border);
    background: var(--da-surface-raised);
    color: var(--da-text);
}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp label,
.stApp summary,
section.stSidebar h1,
section.stSidebar h2,
section.stSidebar h3,
section.stSidebar h4,
section.stSidebar label,
section.stSidebar summary {
    color: var(--da-text);
}

section.stSidebar input[type="text"],
section.stSidebar input[type="password"],
.stChatInput textarea {
    border-color: var(--da-border) !important;
    background-color: var(--da-surface) !important;
    color: var(--da-text) !important;
}

.stApp input[type="radio"],
section.stSidebar input[type="radio"] {
    accent-color: var(--da-blue);
}

.stApp .stButton > button,
section.stSidebar button,
.stChatInput button {
    border-color: var(--da-border);
    background-color: var(--da-surface);
    color: var(--da-text);
}

.stApp .stButton > button[kind="primary"],
section.stSidebar .stButton > button[kind="primary"] {
    border-color: var(--da-blue);
    background: var(--da-blue);
    color: var(--da-primary-contrast);
}

.stApp .stButton > button:hover,
section.stSidebar button:hover,
.stChatInput button:hover {
    border-color: var(--da-muted);
}

.stApp .stButton > button[kind="primary"]:hover,
section.stSidebar .stButton > button[kind="primary"]:hover {
    border-color: var(--da-blue);
    background: var(--da-blue);
}

.stApp .stButton > button:disabled,
section.stSidebar button:disabled,
.stChatInput button:disabled {
    color: var(--da-muted);
    opacity: 0.65;
}

.stApp pre,
.stApp pre code,
section.stSidebar pre,
section.stSidebar pre code {
    border-color: var(--da-border);
    background: var(--da-surface-raised);
    color: var(--da-text);
}

.stApp blockquote,
.stApp hr,
.stApp table,
.stApp th,
.stApp td,
section.stSidebar blockquote,
section.stSidebar hr,
section.stSidebar table,
section.stSidebar th,
section.stSidebar td {
    border-color: var(--da-border);
}

.stExpander details,
section.stSidebar details {
    border-color: var(--da-border);
    background: var(--da-surface);
    color: var(--da-text);
}

.stApp [role="alert"],
section.stSidebar [role="alert"] {
    border-color: var(--da-border);
    background: var(--da-surface-raised);
    color: var(--da-text);
}

/* Streamlit fixes chat_input in a bottom shell; these stable test hooks theme that shell. */
div[data-testid="stBottom"],
div[data-testid="stBottomBlockContainer"],
div[data-testid="stBottom"]::before {
    background: var(--da-composer-shell) !important;
    color: var(--da-text);
}

div[data-testid="stBottomBlockContainer"] {
    border-top: 1px solid var(--da-border);
}

/* Streamlit 1.64 wraps the bottom block and chat input in separate themed surface divs. */
div[data-testid="stBottom"] > div,
div[data-testid="stBottomBlockContainer"] {
    background: var(--da-composer-shell) !important;
    color: var(--da-text) !important;
}

div[data-testid="stChatInput"] {
    border-color: var(--da-border) !important;
    background: var(--da-surface) !important;
    color: var(--da-text) !important;
}

div[data-testid="stChatInput"] > div {
    border-color: var(--da-border) !important;
    background: var(--da-surface) !important;
    color: var(--da-text) !important;
}

div[data-testid="stChatInput"] textarea,
div[data-testid="stChatInput"] button {
    background: var(--da-surface) !important;
    color: var(--da-text) !important;
}

div[data-testid="stChatInput"]:focus-within {
    border-color: var(--da-blue) !important;
    box-shadow: 0 0 0 2px var(--da-selection), var(--da-shadow) !important;
}

div[data-testid="stChatInput"] button:hover:not(:disabled) {
    border-color: var(--da-blue) !important;
    background: var(--da-hover) !important;
}

div[data-testid="stChatInput"] button:disabled {
    color: var(--da-muted) !important;
}

div[data-testid="stChatMessageAvatarCustom"] {
    border: 1px solid var(--da-border) !important;
    background: var(--da-surface-raised) !important;
    color: var(--da-blue) !important;
}

div[data-testid="stFileUploader"],
section[data-testid="stFileUploaderDropzone"] {
    border-color: var(--da-border) !important;
    background: var(--da-surface) !important;
    color: var(--da-text) !important;
}

div[data-testid="stFileUploader"] button,
section[data-testid="stFileUploaderDropzone"] button {
    border-color: var(--da-border) !important;
    background: var(--da-surface) !important;
    color: var(--da-text) !important;
}

@media (max-width: 800px) {
    .block-container {
        padding: 0.75rem 1rem 7rem;
    }

    .da-composer-clearance {
        height: 5.5rem;
    }

    .stChatMessage {
        padding: 0.5rem 0;
    }

    .da-status-chip {
        max-width: 45%;
        font-size: 0.7rem;
    }

    .da-empty-state,
    .da-ready-state {
        margin-top: 4vh;
    }
}

@media (max-width: 480px) {
    .block-container {
        padding: 0.55rem 0.8rem 7rem;
    }

    .da-status-chip {
        max-width: 100%;
    }

    .da-empty-state,
    .da-ready-state {
        margin-top: 2.5vh;
    }

    .da-answer-card p,
    .da-answer-card li {
        font-size: 0.96rem;
    }

    .da-metadata-row {
        gap: 0.4rem 0.7rem;
    }
}

.stExpander h1 {
    font-size: 1.35rem;
}

.stExpander h2 {
    font-size: 1.15rem;
}

.stExpander h3 {
    font-size: 1rem;
}

.stChatInput textarea,
div[data-testid="stChatInput"] textarea {
    overflow-wrap: anywhere;
}

.stChatInput textarea::placeholder,
section.stSidebar input::placeholder {
    color: var(--da-muted);
    opacity: 1;
}

.stApp a {
    color: var(--da-blue);
}

.stApp ::selection,
section.stSidebar ::selection {
    color: var(--da-text);
    background: var(--da-selection);
}
</style>
"""

_DARK_THEME_CSS = """
<style>
:root {
    --da-canvas: #111318;
    --da-sidebar: #191D25;
    --da-surface: #202630;
    --da-surface-raised: #252C37;
    --da-text: #F3F4F6;
    --da-muted: #A0A9B8;
    --da-blue: #7AA2FF;
    --da-border: #343B48;
    --da-success: #4CC38A;
    --da-warning: #E3B341;
    --da-error: #F87171;
    --da-hover: #2C3441;
    --da-primary-contrast: #111318;
    --da-citation-surface: #252C37;
    --da-composer-shell: #111318;
    --da-info-surface: rgba(122, 162, 255, 0.09);
    --da-selection: rgba(122, 162, 255, 0.25);
    --da-shadow: 0 5px 22px rgba(0, 0, 0, 0.24);
    --primary-color: var(--da-blue);
    --background-color: var(--da-canvas);
    --secondary-background-color: var(--da-sidebar);
    --text-color: var(--da-text);
    color-scheme: dark;
}

.stExpander details > summary,
section.stSidebar .stExpander details > summary {
    background: var(--da-surface) !important;
    color: var(--da-text) !important;
}

.stExpander details > summary *,
section.stSidebar .stExpander details > summary * {
    color: var(--da-text) !important;
    fill: currentColor;
}
</style>
"""


def _initialize_state() -> None:
    defaults: dict[str, Any] = {
        "messages": [],
        "metrics": [],
        "retriever": None,
        "ingestion_summary": None,
        "index_warning": None,
        "index_label": None,
        "appearance_mode": "Light",
        EVIDENCE_ABSTENTION_STATE_KEY: False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_conversation() -> None:
    st.session_state["messages"] = []
    st.session_state["metrics"] = []


def _reset_index() -> None:
    st.session_state["retriever"] = None
    st.session_state["ingestion_summary"] = None
    st.session_state["index_warning"] = None
    st.session_state["index_label"] = None
    _reset_conversation()


def _create_embeddings(settings: Settings) -> Any:
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.embeddings_model,
        api_key=settings.openai_api_key,
        timeout=settings.openai_timeout_seconds,
        max_retries=OPENAI_MAX_RETRIES,
    )


def _friendly_vector_error(raw_error: str | None) -> str | None:
    if not raw_error:
        return None
    lowered = raw_error.lower()
    if "insufficient_quota" in lowered or "credit_balance_exhausted" in lowered:
        return (
            "OpenAI embeddings are unavailable because the account has no remaining credits. "
            "Add credits and rebuild; keyword retrieval remains available."
        )
    if "rate limit" in lowered or "429" in lowered:
        return (
            "OpenAI embeddings are temporarily rate-limited. Wait and rebuild; "
            "keyword retrieval remains available."
        )
    return (
        "Semantic retrieval is unavailable. Verify OpenAI access and rebuild; "
        "keyword retrieval remains available."
    )


def _build_index(
    payloads: list[FilePayload],
    settings: Settings,
    label: str,
) -> str | None:
    with st.spinner("Parsing, chunking, and indexing documents…"):
        ingestion = load_file_payloads(
            payloads,
            max_file_size_mb=settings.max_file_size_mb,
            max_files=settings.max_files,
        )
        if not ingestion.documents:
            message = "No readable documents were found."
            if st.session_state["retriever"] is not None:
                active_label = st.session_state.get("index_label") or "the existing index"
                return f"{message} {active_label} remains active."
            st.session_state["ingestion_summary"] = {
                "label": label,
                "files_processed": ingestion.files_processed,
                "pages_processed": ingestion.pages_processed,
                "characters": ingestion.characters,
                "errors": [message, *ingestion.errors],
            }
            return message

        chunks = chunk_documents(
            ingestion.documents,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            max_chunks=settings.max_chunks,
        )
        embeddings = None
        index_warning: str | None = None
        if settings.has_api_key:
            try:
                embeddings = _create_embeddings(settings)
            except Exception as exc:
                index_warning = f"Embeddings could not be initialized: {type(exc).__name__}."
        else:
            index_warning = (
                "No OpenAI key is configured; the index is keyword-only and answers "
                "will use the clearly labelled extractive fallback."
            )

        retriever = HybridRetriever(chunks, embeddings, top_k=settings.top_k)
        if retriever.vector_error:
            index_warning = _friendly_vector_error(retriever.vector_error)

        st.session_state["retriever"] = retriever
        st.session_state["ingestion_summary"] = {
            "label": label,
            "files_processed": ingestion.files_processed,
            "pages_processed": ingestion.pages_processed,
            "characters": ingestion.characters,
            "chunk_count": len(chunks),
            "errors": ingestion.errors,
        }
        st.session_state["index_warning"] = index_warning
        st.session_state["index_label"] = label
        _reset_conversation()
    return None


def _validate_upload_selection(
    uploaded_files: Sequence[UploadedFileLike],
    settings: Settings,
) -> str | None:
    if len(uploaded_files) > settings.max_files:
        return (
            f"Selected {len(uploaded_files)} files; the limit is {settings.max_files}. "
            "No files were indexed, and the active knowledge base was left unchanged."
        )

    max_file_bytes = settings.max_file_size_mb * 1024 * 1024
    max_total_bytes = settings.max_total_upload_mb * 1024 * 1024
    total_bytes = 0
    for uploaded_file in uploaded_files:
        size = getattr(uploaded_file, "size", None)
        name = str(getattr(uploaded_file, "name", "Uploaded file"))
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            return (
                f"Could not verify the size of {name}. No files were indexed, "
                "and the active knowledge base was left unchanged."
            )
        if size > max_file_bytes:
            return (
                f"{name} exceeds the {settings.max_file_size_mb} MB per-file limit. "
                "No files were indexed, and the active knowledge base was left unchanged."
            )
        total_bytes += size

    if total_bytes > max_total_bytes:
        return (
            f"The selected files total more than the {settings.max_total_upload_mb} MB "
            "aggregate limit. No files were indexed, and the active knowledge base "
            "was left unchanged."
        )
    return None


def _process_upload_selection(
    uploaded_files: Sequence[UploadedFileLike],
    settings: Settings,
) -> str | None:
    validation_error = _validate_upload_selection(uploaded_files, settings)
    if validation_error:
        return validation_error

    return _build_index(
        [payload_from_upload(uploaded_file) for uploaded_file in uploaded_files],
        settings,
        label="Uploaded documents",
    )


def _format_answer_markdown(answer: str) -> str:
    """Preserve Markdown while emphasizing source labels without altering the answer."""

    import re

    return re.sub(
        r"\[(S\d+|invalid citation)\]",
        lambda match: f"**`[{match.group(1)}]`**",
        answer,
    )


def _retrieval_mode_label(retriever: HybridRetriever | None) -> str:
    if retriever is None:
        return "Not available"
    if getattr(retriever, "vector_store", None) is not None:
        return "Hybrid"
    return "BM25"


def _render_sources(
    sources: list[dict[str, Any]],
    retriever: HybridRetriever | None,
) -> None:
    if not sources:
        return
    full_passages: dict[str, str] = {}
    for document in getattr(retriever, "documents", []):
        metadata = getattr(document, "metadata", {})
        chunk_id = metadata.get("chunk_id")
        page_content = getattr(document, "page_content", None)
        if isinstance(chunk_id, str) and isinstance(page_content, str):
            full_passages[chunk_id] = page_content

    with st.expander("Sources used for this answer"):
        for index, source in enumerate(sources, start=1):
            filename = source.get("source", "unknown document")
            location = source.get("location", "location unknown")
            score = float(source.get("score", 0) or 0)
            preview = source.get("preview", "")
            chunk_id = source.get("chunk_id")
            st.markdown(
                f"**[S{index}] {filename} · {location}**"
            )
            st.caption(f"Retrieval score: {score:.4f}")
            if preview:
                st.markdown(preview, unsafe_allow_html=False)
            full_passage = full_passages.get(chunk_id) if isinstance(chunk_id, str) else None
            if full_passage and full_passage != preview:
                with st.expander("Full original passage", expanded=False):
                    st.markdown(full_passage, unsafe_allow_html=False)
            if isinstance(chunk_id, str) and chunk_id:
                with st.expander("Technical details", expanded=False):
                    st.code(chunk_id, language=None)


def _render_feedback(message: dict[str, Any], index: int) -> None:
    if message.get("feedback"):
        st.caption(
            "Marked helpful"
            if message["feedback"] == "helpful"
            else "Marked needs improvement"
        )
        return

    helpful, not_helpful = st.columns(2)
    if helpful.button("Helpful", key=f"feedback_helpful_{index}", use_container_width=True):
        message["feedback"] = "helpful"
        if st.session_state["metrics"]:
            st.session_state["metrics"][-1]["feedback"] = "helpful"
        st.rerun()
    if not_helpful.button(
        "Needs improvement",
        key=f"feedback_not_helpful_{index}",
        use_container_width=True,
    ):
        message["feedback"] = "needs_improvement"
        if st.session_state["metrics"]:
            st.session_state["metrics"][-1]["feedback"] = "needs_improvement"
        st.rerun()


def _render_access_gate(settings: Settings) -> None:
    access_code = settings.app_access_code
    if settings.app_env == "production" and access_code is None:
        st.error("Production access is disabled until APP_ACCESS_CODE is configured.")
        st.stop()
    if access_code is None:
        return

    entered_code = st.text_input(
        "Shared access code",
        type="password",
        key="access_code_input",
    )
    if not hmac.compare_digest(
        entered_code.encode("utf-8"),
        access_code.encode("utf-8"),
    ):
        st.info("Enter the shared access code to open the assistant.")
        st.stop()
    st.success("Access code accepted.")


def _render_message(
    message: dict[str, Any],
    index: int,
    retriever: HybridRetriever | None,
) -> None:
    if message.get("role") == "user":
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown('<div class="da-message-role">You</div>', unsafe_allow_html=True)
            st.markdown(message.get("content", ""))
        return

    with st.chat_message("assistant", avatar=":material/description:"):
        st.markdown('<div class="da-message-role">Assistant</div>', unsafe_allow_html=True)
        st.markdown(_format_answer_markdown(message.get("content", "")))
        _render_sources(message.get("sources", []), retriever)
        metrics = message.get("metrics", {})
        if metrics:
            mode = metrics.get("generation_mode", "openai")
            answer_status = metrics.get("answer_status", "answered")
            if answer_status == "clarification":
                mode_label = "Clarification requested"
            elif answer_status == "abstained":
                if mode == "retrieval_only":
                    mode_label = "No evidence retrieved"
                elif mode == "abstention_gate":
                    mode_label = "Evidence gate abstained"
                else:
                    mode_label = "Model abstained"
            elif answer_status == "evidence_only":
                mode_label = "Extractive fallback (evidence only)"
            else:
                mode_label = (
                    "OpenAI generated" if mode == "openai" else "Extractive fallback"
                )
            retrieval_label = _retrieval_mode_label(retriever)
            passage_count = metrics.get("retrieved_chunks", 0)
            latency_ms = metrics.get("latency_ms", 0)
            st.markdown(
                (
                    '<div class="da-metadata-row">'
                    f"<span>{retrieval_label}</span>"
                    f"<span>{passage_count} passages</span>"
                    f"<span>{latency_ms:.0f} ms</span>"
                    f"<span>{mode_label}</span>"
                    "</div>"
                ),
                unsafe_allow_html=True,
            )
        if index == len(st.session_state["messages"]) - 1:
            _render_feedback(message, index)


def _friendly_error(exc: Exception) -> str:
    message = str(exc)
    lowered = message.lower()
    if "enforced abstention requires" in lowered:
        return (
            "Evidence Abstention requires a valid calibration artifact configured "
            "by the administrator."
        )
    if "enforced abstention cannot evaluate" in lowered:
        return (
            "Evidence Abstention could not safely evaluate this query, so no answer "
            "was generated. Try again or contact the administrator."
        )
    if "api key" in lowered or "authentication" in lowered or "unauthorized" in lowered:
        return "OpenAI could not authenticate the request. Check the API key and try again."
    if "rate limit" in lowered or "quota" in lowered:
        return "The OpenAI request was rate-limited or exceeded the account quota. Try again later."
    if "could not initialize" in lowered:
        return "The OpenAI client could not be initialized. Check the model configuration."
    return "The assistant could not complete that request. Check the document index and try again."


def _settings_for_abstention_session(settings: Settings, enabled: bool) -> Settings:
    if enabled and settings.abstention_mode != "enforce":
        return replace(settings, abstention_mode="enforce")
    return settings


def _abstention_artifact_is_available(
    settings: Settings, retriever: HybridRetriever | None
) -> bool:
    if (
        retriever is None
        or not settings.abstention_artifact_path
        or not settings.abstention_artifact_sha256
    ):
        return False
    try:
        load_calibration_artifact(
            settings.abstention_artifact_path,
            retrieval_signature(retriever, settings),
            expected_sha256=settings.abstention_artifact_sha256,
        )
    except AbstentionError:
        return False
    return True


def _handle_question(question: str, settings: Settings) -> None:
    retriever: HybridRetriever | None = st.session_state["retriever"]
    if retriever is None:
        st.warning("Build a knowledge base before asking a question.")
        return
    history = list(st.session_state["messages"])
    try:
        with st.spinner("Searching the knowledge base and generating an answer…"):
            assistant = RAGAssistant(retriever, settings)
            result = assistant.answer(question, history=history)
    except AssistantError as exc:
        st.error(_friendly_error(exc))
        return
    except Exception as exc:
        logger.error("Unexpected assistant failure: %s", type(exc).__name__)
        st.error(_friendly_error(exc))
        return

    st.session_state["messages"].append({"role": "user", "content": question})
    st.session_state["messages"].append(result.as_message())
    st.session_state["metrics"].append(record_from_result(result))
    st.rerun()


def _render_sidebar(settings: Settings) -> Settings:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="da-sidebar-brand">
                <img class="da-brand-logo" src="{LOGO_DATA_URI}"
                     alt="Evidence Workspace — AI Document Assistant">
                <div>
                    <strong>Evidence Workspace</strong>
                    <span>AI Document Assistant</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button(
            "New chat",
            type="primary",
            use_container_width=True,
            help="Clear the current conversation and start a fresh one.",
        ):
            _reset_conversation()
            st.rerun()

        configured_settings = Settings.from_environment()
        configured_key = configured_settings.openai_api_key
        typed_key = st.session_state.get("api_key_input", "")
        effective_key = typed_key.strip() or configured_key
        settings = Settings.from_environment(api_key=effective_key)

        retriever: HybridRetriever | None = st.session_state["retriever"]
        vector_error = getattr(retriever, "vector_error", None) if retriever else None
        if effective_key and not vector_error and retriever is not None:
            provider_status = "ready"
            provider_title = "OpenAI enabled"
            provider_detail = "Semantic retrieval and synthesized answers are available."
        elif effective_key and not vector_error:
            provider_status = "ready"
            provider_title = "OpenAI enabled"
            provider_detail = (
                "API key configured for semantic retrieval and synthesized answers."
            )
        elif vector_error:
            provider_status = "warning"
            provider_title = "Keyword-only mode"
            provider_detail = _friendly_vector_error(str(vector_error)) or (
                "BM25 retrieval is available; if generation is unavailable, the app "
                "can show retrieved evidence excerpts."
            )
        else:
            provider_status = "warning"
            provider_title = "Keyword-only mode"
            provider_detail = (
                "BM25 retrieval is available; if generation is unavailable, the app "
                "can show retrieved evidence excerpts."
            )

        st.markdown(
            '<div class="da-section-label">Knowledge base</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="da-privacy-card">
                <strong>Provider data use</strong>
                <p>Document content may be sent for embeddings; questions and retrieved passages
                may be sent for answers, and recent history may be sent for follow-up rewriting.
                Upload only documents you are authorized to share.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Privacy details", expanded=False):
            st.caption(_OPENAI_PRIVACY_NOTICE)

        retriever: HybridRetriever | None = st.session_state["retriever"]
        artifact_available = _abstention_artifact_is_available(settings, retriever)
        deployment_enforced = settings.abstention_mode == "enforce"
        if not artifact_available or deployment_enforced:
            st.session_state[EVIDENCE_ABSTENTION_STATE_KEY] = False

        st.markdown(
            '<div class="da-section-label">Experimental</div>',
            unsafe_allow_html=True,
        )
        abstention_enabled = st.checkbox(
            "Experimental — Evidence Abstention",
            key=EVIDENCE_ABSTENTION_STATE_KEY,
            disabled=not artifact_available or deployment_enforced,
            help=(
                "When enabled, the existing evidence gate may decline to answer "
                "when retrieved evidence is insufficient."
            ),
        )
        st.caption(
            "This experimental feature may occasionally reject answerable questions. "
            "A valid, matching calibration artifact must be configured by the "
            "administrator."
        )
        if not artifact_available:
            st.info(
                "Evidence Abstention is currently unavailable because the "
                "administrator has not configured a valid calibration artifact."
            )
        if deployment_enforced:
            st.caption(
                "The deployment enforces Evidence Abstention; this session control "
                "cannot disable that policy."
            )
        settings = _settings_for_abstention_session(
            settings, abstention_enabled and artifact_available
        )

        st.markdown(
            f"""
            <div class="da-upload-area">
                <strong>Add documents</strong>
                <span>PDF, TXT, Markdown, or DOCX · {settings.max_file_size_mb} MB per file
                · up to {settings.max_files} files · {settings.max_total_upload_mb} MB total</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "txt", "md", "docx"],
            accept_multiple_files=True,
            help=(
                f"Up to {settings.max_files} files, {settings.max_file_size_mb} MB each, "
                f"{settings.max_total_upload_mb} MB total. "
                "Scanned PDFs need OCR before upload."
            ),
            label_visibility="collapsed",
        )
        if uploaded_files:
            st.caption(f"{len(uploaded_files)} selected")
            for uploaded_file in uploaded_files:
                size_kb = max(1, round(getattr(uploaded_file, "size", 0) / 1024))
                st.caption(f"{uploaded_file.name} · {size_kb} KB")

        build_clicked = st.button(
            "Build index",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        )
        sample_clicked = st.button("Load samples", use_container_width=True)

        if build_clicked and uploaded_files:
            validation_error = _process_upload_selection(uploaded_files, settings)
            if validation_error:
                st.error(validation_error)
            else:
                st.rerun()

        if sample_clicked:
            sample_paths = list(SAMPLE_DIR.glob("*.md"))
            if not sample_paths:
                st.error("Sample documents are missing from the deployment.")
            else:
                build_error = _build_index(
                    [
                        FilePayload(name=path.name, data=path.read_bytes())
                        for path in sample_paths
                    ],
                    settings,
                    label="Bundled sample knowledge base",
                )
                if build_error:
                    st.error(build_error)
                else:
                    st.rerun()

        summary = st.session_state.get("ingestion_summary") or {}
        if retriever is not None:
            kb_status = "warning" if summary.get("errors") else "ready"
            kb_title = "Partially ready" if summary.get("errors") else "Ready"
            kb_detail = str(summary.get("label", "Knowledge base"))
            files = summary.get("files_processed", 0)
            pages = summary.get("pages_processed", 0)
            characters = summary.get("characters", 0)
            chunks = retriever.chunk_count
        elif summary:
            kb_status = "failed"
            kb_title = "Index failed"
            kb_detail = str(summary.get("label", "Knowledge base"))
            files = summary.get("files_processed", 0)
            pages = summary.get("pages_processed", 0)
            characters = summary.get("characters", 0)
            chunks = 0
        else:
            kb_status = "empty"
            kb_title = "Empty"
            kb_detail = "Build an index from documents or bundled samples."
            files = pages = characters = chunks = 0

        st.markdown(
            f"""
            <div class="da-kb-card">
                <div class="da-card-title">
                    Index status
                    <span class="da-status-dot {kb_status}">{kb_title}</span>
                </div>
                <p>{kb_detail}</p>
                <div class="da-kb-metrics">
                    <div class="da-kb-metric"><strong>{files}</strong><span>Files</span></div>
                    <div class="da-kb-metric"><strong>{pages}</strong><span>Pages</span></div>
                    <div class="da-kb-metric">
                        <strong>{characters:,}</strong><span>Characters</span>
                    </div>
                    <div class="da-kb-metric"><strong>{chunks}</strong><span>Chunks</span></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if summary.get("errors"):
            with st.expander("Ingestion messages", expanded=False):
                for error in summary["errors"]:
                    st.caption(error)

        st.markdown(
            '<div class="da-section-label">Provider</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="da-provider-card">
                <span class="da-status-dot {provider_status}">{provider_title}</span>
            </div>
            <p class="da-provider-detail">{provider_detail}</p>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Provider settings", expanded=False):
            st.text_input(
                "OpenAI API key",
                type="password",
                placeholder="Enter locally or configure a Streamlit secret",
                key="api_key_input",
            )

        st.markdown(
            '<div class="da-section-label">Session</div>',
            unsafe_allow_html=True,
        )
        with st.expander("Session controls and metrics", expanded=False):
            if st.button("Clear knowledge base", use_container_width=True):
                _reset_index()
                st.rerun()
            metrics = summarize(st.session_state.get("metrics", []))
            st.json(metrics)

    return settings


def _render_welcome() -> None:
    st.markdown(
        """
        <section class="da-empty-state">
            <div class="da-brand-kicker">Evidence-grounded research</div>
            <h2>Start with your documents</h2>
            <p>Add PDF, TXT, Markdown, or DOCX files in the sidebar, or load the bundled
            samples. Then ask questions and inspect the passages behind each answer.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _render_app_header(retriever: HybridRetriever | None) -> None:
    status = "No knowledge base" if retriever is None else "Knowledge base active"
    status_column, appearance_column = st.columns([1.15, 1.4], vertical_alignment="center")
    with status_column:
        st.markdown(f'<div class="da-status-chip">{status}</div>', unsafe_allow_html=True)
    with appearance_column:
        st.radio(
            "Appearance",
            ("Light", "Dark"),
            key="appearance_mode",
            horizontal=True,
        )
    st.markdown('<hr class="da-header-rule">', unsafe_allow_html=True)


def _render_ready_workspace(settings: Settings) -> None:
    summary = st.session_state.get("ingestion_summary") or {}
    files = summary.get("files_processed", 0)
    chunks = getattr(st.session_state["retriever"], "chunk_count", 0)
    st.markdown(
        f"""
        <section class="da-ready-state">
            <div class="da-brand-kicker">Knowledge base ready</div>
            <h2>What would you like to learn?</h2>
            <p>Ask a question about the documents. Answers include the retrieved evidence
            so you can inspect their source passages.</p>
            <div class="da-ready-context">{files} documents · {chunks} indexed chunks</div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    prompts = (
        "What are the main principles in the documents?",
        "Compare the recommended retrieval strategies.",
        "Give me a concise summary and cite the supporting pages.",
        "Which recommendations are supported by the retrieved evidence?",
    )
    prompt_columns = st.columns(2)
    for index, prompt in enumerate(prompts):
        with prompt_columns[index % 2]:
            if st.button(
                prompt,
                key=f"ready_prompt_{index}",
                use_container_width=True,
            ):
                _handle_question(prompt, settings)


def main() -> None:
    st.set_page_config(
        page_title="Evidence Workspace | AI Document Assistant",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    settings = Settings.from_environment()
    _render_access_gate(settings)
    _initialize_state()
    theme_override = (
        _DARK_THEME_CSS if st.session_state["appearance_mode"] == "Dark" else ""
    )
    st.markdown(_DESIGN_CSS + theme_override, unsafe_allow_html=True)
    settings = _render_sidebar(settings)

    _render_app_header(st.session_state["retriever"])

    if st.session_state["retriever"] is None:
        _render_welcome()
        return

    if not st.session_state["messages"]:
        _render_ready_workspace(settings)

    retriever = st.session_state["retriever"]
    for index, message in enumerate(st.session_state["messages"]):
        _render_message(message, index, retriever)

    if st.session_state["messages"]:
        transcript = "\n\n".join(
            f"{message.get('role', 'user').title()}: {message.get('content', '')}"
            for message in st.session_state["messages"]
        )
        _, toolbar_right = st.columns([5, 1])
        with toolbar_right:
            st.download_button(
                "Download",
                data=transcript,
                file_name="document-assistant-transcript.txt",
                mime="text/plain",
                use_container_width=True,
            )
        st.markdown(
            '<div class="da-composer-clearance" aria-hidden="true"></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="da-composer-hint">Answers use the active knowledge base</div>',
        unsafe_allow_html=True,
    )
    question = st.chat_input(
        "Ask a question about the active knowledge base…",
    )
    if question:
        _handle_question(question, settings)


if __name__ == "__main__":
    main()
