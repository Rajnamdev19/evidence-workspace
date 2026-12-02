# Architecture

Evidence Workspace is a Streamlit application organized around a small
`rag_assistant` package. The UI owns session state and orchestrates ingestion,
retrieval, and answering; the package contains the core document and RAG
operations.

## Module responsibilities

| Module | Responsibility |
|---|---|
| [`streamlit_app.py`](../streamlit_app.py) | Streamlit UI, production access gate, session initialization, upload validation, workflow orchestration, and user-facing errors. |
| [`rag_assistant/config.py`](../rag_assistant/config.py) | Environment and Streamlit-secrets lookup, defaults, and validation for ingestion, retrieval, generation, abstention rollout, and access settings. |
| [`rag_assistant/ingestion.py`](../rag_assistant/ingestion.py) | File validation, PDF/DOCX/text extraction, source metadata, normalization, recursive splitting, and stable chunk IDs. |
| [`rag_assistant/retrieval.py`](../rag_assistant/retrieval.py) | BM25 lexical retrieval, optional normalized FAISS inner-product search, result mapping, and weighted Reciprocal Rank Fusion (RRF). |
| [`rag_assistant/assistant.py`](../rag_assistant/assistant.py) | Optional follow-up query rewriting, grounded prompt construction, answer generation, citation-label validation, and extractive fallback. |
| [`rag_assistant/evaluation.py`](../rag_assistant/evaluation.py) | Versioned benchmark loading, corpus and relevance-label validation, retrieval metrics, and report formatting. |
| [`rag_assistant/observability.py`](../rag_assistant/observability.py) | Request-level latency, token, retrieval, generation-mode, and answer-status records plus in-session aggregate summaries. |
| [`rag_assistant/abstention.py`](../rag_assistant/abstention.py) | Numeric mode-specific retrieval diagnostics, reviewed-label calibration, held-out operating-point checks, artifact validation, and runtime decisions. |
| [`scripts/calibrate_abstention.py`](../scripts/calibrate_abstention.py) | Fits and validates a mode-specific abstention artifact from a reviewed, grouped calibration dataset; refuses insufficient data. |
| [`scripts/run_evaluation.py`](../scripts/run_evaluation.py) | Loads the benchmark corpus, executes mode-specific retrieval evaluation, and can export a privacy-safe review template of numeric abstention diagnostics. |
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

For TXT and Markdown source identity only, the content hash is calculated from
strict UTF-8 text with CRLF and CR line endings normalized to LF. This shared
canonical identity keeps chunk IDs stable across operating systems without
changing the extracted text. PDF and DOCX identities continue to hash their
original binary bytes.

## Question answering

```text
User question and session history
  → optional follow-up query rewrite
  → BM25 and optional dense retrieval
  → weighted Reciprocal Rank Fusion
  → optional calibrated relevance / evidence-sufficiency / ambiguity gate
  → labeled context passages
  → OpenAI generation or extractive fallback
  → citation-label validation
  → answer and source details in the UI
```

Disabled and shadow modes retain the existing chat-model rewrite behavior for
questions when conversation history is present. Those rewrite calls occur
before retrieval and can happen even if the gate later rejects the query.
Enforce mode does not accept a model-generated rewrite: the original question
is authoritative. Clearly unresolved follow-up patterns request clarification;
otherwise the original text is used unchanged, avoiding changes to relations,
entity roles, or quantifiers. Dense retrieval can still send the original
query to the embedding provider before the evidence gate can decide.

Retrieval combines ranked results with weighted RRF; this is rank fusion, not
a separate reranking model. The answer prompt identifies retrieved passages as
untrusted reference data, requests inline labels such as `[S1]`, and instructs
the model to begin an insufficient-evidence response with `[[ABSTAIN]]`. The
application removes that marker and records a model-declared abstention
status. This is a prompt convention, not a proof that the model recognized
every unsupported claim.

For disabled or shadow mode, follow-up rewriting can invoke the chat model
before retrieval. The gate prevents the later answer-generation call when
evidence is rejected; it cannot retroactively prevent that rewrite call.

The separate calibrated abstention gate has three rollout modes:

- `disabled` (default): no gate is loaded or evaluated; the existing answer
  flow is preserved.
- `shadow`: evaluates a validated, matching artifact and records only
  privacy-safe outcome metadata; it never blocks or filters an answer. Feature
  or evaluation failures are recorded as `evaluation_failed` without stopping
  the ordinary answer path. Missing or mismatched artifacts are explicitly
  reported as unavailable.
- `enforce`: refuses to start without a valid artifact matching the active
  retrieval mode, embedding model, top-K, chunking, and fusion configuration.
  It asks for clarification on calibrated ambiguity, abstains on rejected
  evidence, and permits either answer path only when the separate relevance
  and evidence-sufficiency checks pass. Irrelevant passages are removed from
  accepted context and extractive excerpts while the original order, source
  metadata, and stable chunk IDs are retained; citation labels are assigned
  against the filtered ordered list.

Loading either shadow or enforce artifacts requires
`ABSTENTION_ARTIFACT_PATH` and a separately configured
`ABSTENTION_ARTIFACT_SHA256` that matches the exact artifact bytes. The
calibration CLI prints the digest after writing an artifact. This external pin
protects models, thresholds, configuration, labels digest, and validation
report as one payload; an edited artifact is rejected before use.

The gate models passage/query relevance, evidence sufficiency, and ambiguity
separately. Retrieval scores are features, not universal confidence values.
Calibration separately labels whether an answer exists in the corpus and
whether retrieved passages are sufficient. It rejects sufficient-evidence
labels without a corpus answer and a positive supporting passage.
Calibration requires explicit corpus- and query-family-disjoint
train/calibration/test splits and labeled query intent, passage relevance,
ambiguity, and evidence sufficiency. It chooses operating points against
explicit false-acceptance and false-abstention tolerances and uses one-sided
95% Clopper-Pearson upper bounds on independent connected-group failures. A
group counts as failed when any evaluated case in it is an error; case-level
rates are descriptive and are not given confidence intervals. Minimum group
counts depend on each configured tolerance, with a floor of 20; for example,
at least 59 independent groups with zero failures are required to support a
5% upper bound. Calibration refuses an operating point when the relevant
groups cannot establish the requested bound. Per-corpus metrics are
descriptive rates, not confidence intervals.
The existing 17-case benchmark is not suitable for production calibration;
there is no production artifact in this repository. Do not enable enforcement
until an adequately sized, independently reviewed dataset validates the exact
retrieval configuration.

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
- **Insufficient evidence with the gate disabled:** no retrieved chunks
  produces a retrieval-only abstention. For retrieved chunks, the model can
  declare abstention with the prompt marker; the application does not
  independently assess evidence sufficiency or claim support.
- **Insufficient evidence with enforcement:** the calibrated gate can abstain
  before either answer path, or request clarification for an ambiguous query.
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
sessions. Request metrics contain counts, latency, available token counts, generation
mode, answer status, and abstention outcome metadata. They do not include
query text or document content and are not a cross-session analytics store.
The serialized metrics schema intentionally omits the prior `standalone_query`
field to preserve query privacy.

When OpenAI features are enabled, document chunks can be sent for embeddings,
and questions, retrieved passages, and recent history can be sent for
generation or follow-up rewriting. See the [README privacy notes](../README.md#privacy-security-and-limitations)
for the user-facing disclosure.
