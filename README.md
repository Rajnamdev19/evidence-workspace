# Evidence Workspace

**AI Document Assistant**

- **Project Maintainer:** Raj Namdev
- **Author of original contributions:** Raj Namdev
- **Project repository URL:** Not provided.
- **Original upstream/source repository:** [xtraspeed/ai-document-assistant](https://github.com/xtraspeed/ai-document-assistant)

Evidence Workspace is a session-scoped document research assistant. Upload PDF,
TXT, Markdown, or DOCX files, ask questions, and inspect the source passages
behind answers. OpenAI enables semantic embeddings and generated answers;
without an API key, the app uses BM25 retrieval and can show clearly labelled
source excerpts instead of a generated answer.

The upstream link is retained for source attribution; it is not the project
repository.

## Application screenshots

![Light theme: empty workspace](assets/screenshots/01-light-empty.png)

![Light theme: conversation with expanded evidence](assets/screenshots/02-light-evidence.png)

![Dark theme: conversation with expanded evidence](assets/screenshots/03-dark-evidence.png)

Mobile screenshot not included: the available browser automation remained at
1024x768 and could not capture a verified mobile viewport.

## Core capabilities

- Extracts text from PDF pages, DOCX paragraphs and tables, TXT, and Markdown.
- Preserves source and page metadata in recursively split chunks.
- Combines BM25 keyword retrieval with optional FAISS dense retrieval using
  weighted Reciprocal Rank Fusion (RRF).
- Rewrites follow-up questions when an OpenAI chat model is available.
- Presents source excerpts and checks that generated citation labels refer to
  retrieved passages.
- Uses keyword-only retrieval when embeddings are unavailable. If generation is
  unavailable, the extractive fallback shows evidence excerpts and explicitly
  does not present them as an answer.
- Preserves the currently active index when a replacement upload contains no
  readable documents.
- Keeps the knowledge base and conversation in the current Streamlit session.
- Includes a Light/Dark appearance control and sample documents.

## Architecture overview

```text
Documents → extraction and metadata → recursive chunks with stable IDs
          → BM25 index + optional FAISS embeddings

Question → optional follow-up rewrite → retrieval → weighted RRF
         → grounded context → generated or extractive answer → source details
```

See [docs/architecture.md](docs/architecture.md) for module responsibilities,
data flow, and failure behavior.

## Quick start

Python **3.12** is the supported project version. Install from the repository
root. An OpenAI API key is optional: without one, local operation uses BM25 and
can show clearly labelled retrieved excerpts instead of a generated answer.
Choose the instructions for your shell below.

## Windows installation instructions

From the project root directory in PowerShell:

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
python -m streamlit run streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501). Edit `.env` only if you
want OpenAI features or a local access code.

## Linux/macOS installation instructions

From the project root directory in a Bash-compatible shell:

```bash
python3.12 --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
cp .env.example .env
python -m streamlit run streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501). If the `python3.12`
command is not available, install Python 3.12 and use the corresponding
interpreter command for your system.

## Configuration and secrets

Settings are read from environment variables first and Streamlit secrets
second. `.env.example` lists the local development settings. `.env` and
secret files are excluded from version control and the Docker build context;
`.env.example` remains available as a template. Never commit credentials or
place them in Docker build arguments or image layers.

| Setting | Default | Purpose |
|---|---:|---|
| `APP_ENV` | `development` | `development` or `production`; production requires a non-empty `APP_ACCESS_CODE`. |
| `APP_ACCESS_CODE` | unset | Shared access code; optional in development, required in production. It is not individual-user authentication. |
| `OPENAI_API_KEY` | unset | Optional; enables OpenAI embeddings and generated answers. |
| `OPENAI_EMBEDDINGS_MODEL` | `text-embedding-3-small` | OpenAI embedding model. |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | OpenAI answer and follow-up rewrite model. |
| `OPENAI_TIMEOUT_SECONDS` | `60` | Request timeout for OpenAI features. |
| `CHUNK_SIZE` | `1000` | Chunk length in characters. |
| `CHUNK_OVERLAP` | `150` | Overlap in characters between chunks. |
| `TOP_K` | `5` | Maximum retrieved passages for a question and evaluation run. |
| `MAX_FILE_SIZE_MB` | `10` | Application per-file limit, capped by Streamlit's effective `server.maxUploadSize` (10 MB in this repository). |
| `MAX_FILES` | `10` | Maximum files in one selection. |
| `MAX_TOTAL_UPLOAD_MB` | `50` | Maximum aggregate size for one selection. |
| `MAX_CHUNKS` | `6000` | Maximum chunks created for an index. |
| `TEMPERATURE` | `0` | OpenAI generation temperature, bounded from 0 to 1. |
| `ALLOW_EXTRACTIVE_FALLBACK` | `true` | Return source excerpts when generation is unavailable. |
| `ABSTENTION_MODE` | `disabled` | Rollout mode: `disabled`, `shadow`, or `enforce`; enforcement is not enabled by default. |
| `ABSTENTION_ARTIFACT_PATH` | unset | Path to a validated mode-specific artifact. |
| `ABSTENTION_ARTIFACT_SHA256` | unset | Externally pinned SHA-256 of the exact artifact bytes; required to load an artifact, and mandatory for enforcement. |

Set `APP_ENV=production` and configure a non-empty `APP_ACCESS_CODE` for a
production deployment. Do not put that code in an image, Dockerfile, build
argument, or committed settings file. The shared code is a basic access gate,
not per-user identity; use platform authentication for audiences that need
individual accounts.

`MAX_FILE_SIZE_MB`, `MAX_FILES`, and `MAX_TOTAL_UPLOAD_MB` are checked by the
application before ingestion, but after Streamlit has received the files.
Configure hosting or reverse-proxy ingress limits as well; application
validation does not constrain transfer-time memory use.

Abstention enforcement is not currently approved: the bundled 17-case
retrieval benchmark is too small and lacks independent sufficiency labels and
grouped held-out data. Keep `ABSTENTION_MODE=disabled` unless a separately
reviewed dataset produces a held-out-validated artifact for the exact retrieval
mode, embedding model, top-K, chunking, and fusion settings. Shadow mode never
blocks answers; enforce mode refuses to start without a valid matching
artifact. See [docs/evaluation.md](docs/evaluation.md#abstention-calibration-and-evaluation)
for the calibration protocol.

The calibration CLI prints the artifact's exact SHA-256 after writing it.
Deploy that value separately as `ABSTENTION_ARTIFACT_SHA256`; do not store the
pin inside the artifact itself. Both the artifact path and digest must be
available before enforcement can start.

The Streamlit sidebar also provides an opt-in, session-scoped
**Experimental — Evidence Abstention** control. It defaults off and does not
change deployment configuration; enabling it uses enforce mode for that
session only when a pinned artifact validates against the active retrieval
settings. Otherwise, the control is disabled; ordinary answering remains
available when deployment enforcement is off. The feature may occasionally
reject answerable questions. A deployment with `ABSTENTION_MODE=enforce`
remains enforced and fail-closed regardless of the session control.

## Evaluation methodology

The active retrieval benchmark is
[evaluation/benchmark_cases.json](evaluation/benchmark_cases.json). It contains
17 questions over three bundled Markdown files with corpus hashes and
chunk-level relevance labels. Run it with:

```bash
python scripts/run_evaluation.py --mode bm25
python scripts/run_evaluation.py --mode dense
python scripts/run_evaluation.py --mode hybrid
python scripts/run_evaluation.py --mode hybrid --offline-fake-embeddings
```

BM25 mode does not require an API key. Dense and hybrid modes require
`OPENAI_API_KEY`; hybrid is the default mode. The optional fake-embedding mode
exercises the hybrid path with deterministic lexical hash vectors, not a
semantic embedding model. Reports include Hit Rate@K, Precision@K, Recall@K,
MRR, nDCG@K, per-result BM25/dense/RRF signals, and mean retrieval latency.
Unsupported and out-of-domain query result rates are reported separately.
Scores are retrieval signals, not calibrated confidence values; no rejection
threshold is applied by the benchmark runner. Latency measures retriever search, including query
embedding where applicable, and excludes index construction. No benchmark
scores are claimed here.

Add `--abstention-template <path>` to export numeric diagnostics from the same
retrieval run for human annotation. The template contains no raw question or
passage text and is deliberately incomplete; it cannot be used for calibration
until labels, query-family groups, and held-out splits are independently
reviewed. The bundled corpus and offline hash embeddings are not valid
production calibration data.

Retrieval metrics do not establish answer correctness or faithfulness.
Citation-label validity does not establish that a passage supports the claim
that cites it. Manual answer-quality review is a separate process described in
[evaluation/answer_quality_review.md](evaluation/answer_quality_review.md);
the retrieval protocol and scope are documented in
[docs/evaluation.md](docs/evaluation.md).

## Docker deployment

The Docker image defaults to `APP_ENV=production`, runs as UID/GID `10001`,
and serves Streamlit on port `8501`. Production requires a non-empty access
code supplied at runtime. Do not bake credentials into the image. The examples
below prompt for the code rather than putting it in shell history.

Build from the repository root:

```bash
docker build -t evidence-workspace .
```

PowerShell runtime example:

```powershell
$secureCode = Read-Host "Shared access code" -AsSecureString
$pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureCode)
try {
    $env:APP_ACCESS_CODE = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer)
    docker run --rm -p 8501:8501 --env APP_ENV=production --env APP_ACCESS_CODE evidence-workspace
} finally {
    Remove-Item Env:APP_ACCESS_CODE -ErrorAction SilentlyContinue
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer)
    $secureCode.Dispose()
}
```

Bash runtime example:

```bash
(
  read -rsp 'Shared access code: ' APP_ACCESS_CODE
  printf '\n'
  export APP_ACCESS_CODE
  docker run --rm -p 8501:8501 --env APP_ENV=production --env APP_ACCESS_CODE evidence-workspace
)
```

The image health check requests
[`http://localhost:8501/_stcore/health`](http://localhost:8501/_stcore/health).
Environment variables are visible to users with access to the Docker daemon;
use the hosting platform's secret mechanism for managed deployments. For
Streamlit Community Cloud, configure `APP_ENV="production"` and a non-empty
`APP_ACCESS_CODE` under **Settings → Secrets**, then confirm the deployed app
loads. The Docker image health check applies to Docker containers, not that
Cloud deployment workflow.
Keep `ABSTENTION_MODE="disabled"` on Streamlit Community Cloud unless a
reviewed, held-out-validated artifact is supplied at an available
`ABSTENTION_ARTIFACT_PATH`, its separately pinned
`ABSTENTION_ARTIFACT_SHA256`, and a matching deployed retrieval configuration.
No calibration artifact is included or approved for this repository.

The base image is pinned to a multi-platform manifest digest. Refresh that
digest deliberately when updating the Python base image. Python dependencies
are pinned to versions in `requirements.txt`, but this is not a generated,
fully transitive lockfile. CI runs a Docker build to catch image build-context
and installation failures; it does not prove a live deployment or provider
availability.

## Privacy, security, and limitations

- Uploaded document text and chunks can be sent to OpenAI for embeddings.
- Questions and retrieved passages can be sent for answer generation. Recent
  conversation history can be sent when follow-up query rewriting is used.
- The knowledge base, conversation, and request metrics are kept in the current
  Streamlit session. There is no cross-session document persistence.
- Session metrics include request-level values such as the standalone search
  query, retrieval count, latency, and available token counts. They are not a
  durable evaluation or user analytics store.
- The shared access code does not provide individual-user authentication.
- The application has no per-user request throttling or provider-spend cap.
  Configure authentication, rate limiting, upload/ingress limits, and cost
  controls at the hosting/provider boundary for public deployments. Restrict
  provider API keys to the required services, monitor usage, and configure
  provider spend alerts where available.
- Upload limits are enforced after Streamlit receives the files; hosting-level
  ingress restrictions are still needed.
- Scanned or image-only PDFs are not OCR-processed.
- Provider data retention is governed by the configured provider and its
  policies; this application does not make additional retention promises.
- Streamlit Community Cloud may sleep and is not a durable data store.

## Testing

The test suite uses fake embeddings and does not make OpenAI API calls.

```bash
python -m pytest -q
python -m ruff check .
```

## License

This project is distributed under the [MIT License](LICENSE). The existing
upstream copyright notice is retained. Raj Namdev's copyright applies only to
his original contributions and does not claim authorship of upstream work.
