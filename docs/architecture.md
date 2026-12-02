# Architecture

Evidence Workspace is a Streamlit application organized around a small
`rag_assistant` package. The UI owns session state and orchestrates ingestion,
retrieval, and answering; the package contains the core document and RAG
operations.

## Module responsibilities

| Module | Responsibility |
|---|---|
| [`streamlit_app.py`](../streamlit_app.py) | Streamlit UI, production access gate, session initialization, upload validation, workflow orchestration, and user-facing errors. |
| [`rag_assistant/config.py`](../rag_assistant/config.py) | Environment and Streamlit-secrets lookup, defaults, and validation for ingestion, retrieval, generation, and access settings. |
| [`rag_assistant/ingestion.py`](../rag_assistant/ingestion.py) | File validation, PDF/DOCX/text extraction, source metadata, normalization, recursive splitting, and stable chunk IDs. |
| [`rag_assistant/retrieval.py`](../rag_assistant/retrieval.py) | BM25 lexical retrieval, optional normalized FAISS inner-product search, result mapping, and weighted Reciprocal Rank Fusion (RRF). |
| [`rag_assistant/assistant.py`](../rag_assistant/assistant.py) | Optional follow-up query rewriting, grounded prompt construction, answer generation, citation-label validation, and extractive fallback. |
| [`rag_assistant/evaluation.py`](../rag_assistant/evaluation.py) | Versioned benchmark loading, corpus and relevance-label validation, retrieval metrics, and report formatting. |
| [`rag_assistant/observability.py`](../rag_assistant/observability.py) | Request-level latency, token, retrieval, generation-mode, and answer-status records plus in-session aggregate summaries. |
| [`scripts/run_evaluation.py`](../scripts/run_evaluation.py) | Loads the benchmark corpus and executes BM25-only, dense-only, or hybrid retrieval evaluation. |
| [`app.py`](../app.py) | Compatibility entrypoint that delegates to `streamlit_app.main()`. |

## Document ingestion

The UI validates the selected upload count, per-file size, and aggregate size
before copying file contents for ingestion. These checks occur after Streamlit
has received the uploaded files; use a hosting or reverse-proxy ingress limit
to constrain transfer-time resource use.

The ingestion flow is:

```text
Upload or bundled sample
  → file validation
  → extraction and text normalization
  → source, file type, and content-hash metadata
  → page-aware LangChain Documents
  → recursive character splitting
  → chunk IDs and session index
```

PDF text is extracted page by page and retains the PDF page number. DOCX
paragraphs and tables are combined into extractable text; TXT and Markdown are
decoded as UTF-8. These non-PDF formats use a single synthetic page value rather
than physical page locations. Scanned PDFs and image-only content are not OCR
processed.

Chunks retain their source and page metadata. Their IDs are derived from the
document content hash, source name, page, and chunk index. The app builds a
BM25 index for the chunks and adds FAISS embeddings when an OpenAI embedding
provider is configured and available.

## Question answering

```text
User question and session history
  → optional follow-up query rewrite
  → BM25 and optional dense retrieval
  → weighted Reciprocal Rank Fusion
  → labeled context passages
  → OpenAI generation or extractive fallback
  → citation-label validation
  → answer and source details in the UI
```

Follow-up rewriting is used only when a chat model is available. Retrieval
combines ranked results with weighted RRF; this is rank fusion, not a separate
reranking model. The answer prompt identifies retrieved passages as untrusted
reference data, requests inline labels such as `[S1]`, and instructs the model
to begin an insufficient-evidence response with `[[ABSTAIN]]`. The application
removes that marker and records a model-declared abstention status. This is a
prompt convention, not a proof that the model recognized every unsupported
claim.

Citation validation checks whether numeric labels such as `[S1]` refer to
passages retrieved for that answer. It does not verify that a cited passage
semantically supports the associated claim. A valid citation label and an
`answered` status therefore do not establish factual correctness or grounding.
Source text and chunk IDs are included in the serialized source details when
metadata is present.

## Degraded operation and failure behavior

- **No API key:** the index uses BM25 keyword retrieval; answers use the
  clearly-labelled extractive fallback when enabled. The fallback says that it
  is showing retrieved excerpts, not a synthesized answer.
- **Embedding failure:** dense retrieval is unavailable and BM25 remains usable.
- **Generation failure or empty output:** extractive excerpts are returned with
  an `evidence_only` status when `ALLOW_EXTRACTIVE_FALLBACK` is enabled. If
  disabled, the UI reports an error.
- **Insufficient evidence:** no retrieved chunks produces a retrieval-only
  abstention. For retrieved chunks, the model can declare abstention with the
  prompt marker; the application does not independently assess evidence
  sufficiency or claim support.
- **Unreadable replacement upload:** if extraction produces no readable
  documents, the existing knowledge base and conversation remain active and
  the UI reports that the replacement was not applied. With no existing index,
  the ingestion failure is shown and no index is created.
- **Partial ingestion:** if at least one document is readable, a replacement
  index is built from the readable documents and the skipped-file errors are
  shown with its status.

The shared production access code is not per-user authentication. The
application does not implement request rate limiting or provider-spend caps;
public deployments need hosting-level authentication and operational controls.

Extractive fallback excerpts preserve access to retrieved evidence but are not
a synthesized answer and should not be treated as equivalent to generation.

## Session and data boundaries

The knowledge base, conversation, and request metrics are held in Streamlit
session state. The application does not persist documents or indexes across
sessions. Request metrics include values such as the standalone search query,
retrieved-chunk count, latency, and available token counts; they are not a
cross-session analytics store.

When OpenAI features are enabled, document chunks can be sent for embeddings,
and questions, retrieved passages, and recent history can be sent for
generation or follow-up rewriting. See the [README privacy notes](../README.md#privacy-security-and-limitations)
for the user-facing disclosure.
