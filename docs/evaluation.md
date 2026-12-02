# Evaluation

## Active retrieval benchmark

[`evaluation/benchmark_cases.json`](../evaluation/benchmark_cases.json) is the
active, versioned benchmark used by
[`scripts/run_evaluation.py`](../scripts/run_evaluation.py). It contains 17
questions with chunk-level relevance labels and answerability categories,
covering direct and paraphrased questions, technical identifiers,
multi-passage questions, ambiguity, unsupported questions with lexical
overlap, common-word weak matches, and unrelated out-of-domain queries. Its
corpus is three bundled Markdown files: two sample documents and the synthetic
identifier fixture. The benchmark records the corpus SHA-256 hashes, chunk size,
and overlap; the runner validates corpus hashes and relevance IDs before
scoring.

Corpus hashes use a canonical text representation: decode as UTF-8, normalize
CRLF and bare CR line endings to LF, then hash the resulting UTF-8 bytes.
Content, whitespace, and final-newline differences are otherwise preserved.
This keeps integrity checks stable across Git checkouts with different
line-ending settings without weakening detection of changed corpus text.

This is a small, in-repository retrieval benchmark. It is not a held-out
external corpus, and its scores should not be presented as evidence of
generalization to other organizations, document types, or domains. The
benchmark contains reference answers and expected actions for possible human
answer review, but the retrieval runner does not evaluate generated answers.

## Running retrieval evaluation

Run commands from the repository root:

```bash
python scripts/run_evaluation.py --mode bm25
python scripts/run_evaluation.py --mode dense
python scripts/run_evaluation.py --mode hybrid
python scripts/run_evaluation.py --mode hybrid --offline-fake-embeddings
```

The report is printed to standard output. `TOP_K` controls the cutoff and
defaults to 5.

| Mode | Retrieval evaluated | OpenAI API key |
|---|---|---|
| `bm25` | BM25 lexical retrieval only | Not required |
| `dense` | FAISS dense retrieval only | Required for embeddings |
| `hybrid` | BM25 and dense rankings combined with weighted RRF | Required for embeddings |

Hybrid is the default mode. Dense and hybrid modes use the configured
`OPENAI_EMBEDDINGS_MODEL`; running them can send benchmark text to OpenAI for
embeddings. BM25 mode is available offline and makes no OpenAI request.
`--offline-fake-embeddings` exercises dense or hybrid evaluation using
deterministic lexical hash vectors, without provider calls. It is a test
harness signal, not a proxy for semantic embedding quality.

## Metrics and retrieval diagnostics

Metrics are calculated for answerable and ambiguous cases with relevance
labels. Unsupported and out-of-domain cases have no relevance labels; their
fraction with any retrieved results is reported separately.

- **Hit Rate@K:** fraction of scored cases with at least one relevant chunk in
  the top K.
- **Mean Reciprocal Rank (MRR):** average reciprocal rank of the first relevant
  result; a case with no relevant result contributes zero.
- **Precision@K:** fraction of the top K results labeled relevant.
- **Recall@K:** fraction of the case's labeled relevant chunks retrieved in the
  top K.
- **nDCG@K:** normalized discounted cumulative gain using the benchmark's
  graded relevance labels.
- **Mean retrieval latency:** average elapsed time around `retriever.search`
  for all cases. It includes query embedding performed inside search, where
  applicable, and excludes index construction. It is a local run measurement,
  not a service-level latency guarantee.

The runner reports these metrics overall and by answerability, plus per-case
results and configuration. Per-result diagnostics include raw BM25 score,
dense similarity, and fused RRF score where available. These are retrieval
signals, not universally calibrated confidence values. No relevance or
abstention threshold is applied.

## Abstention calibration and evaluation

The abstention framework in
[`rag_assistant/abstention.py`](../rag_assistant/abstention.py) is distinct
from the retrieval benchmark above. It accepts a reviewed numeric diagnostic
dataset for one exact retrieval signature and mode (`bm25`, `dense`, or
`hybrid`). The dataset must label query intent (`answerable`, `ambiguous`,
`unsupported`, or `out_of_domain`), whether an answer exists somewhere in the
corpus, ambiguity, whether the retrieved passages are sufficient, passage
relevance grades, and numeric query/passage features. A sufficient case must
be answerable from the corpus and contain at least one positively labeled
supporting retrieved passage. An answerable query with no retrieved supporting
passage is represented by `answer_exists_in_corpus: true` and
`evidence_sufficient: false`. Every row must identify its corpus, query family,
and explicit `train`, `calibration`, or `test` split.
The top-level dataset must be marked `dataset_status: "reviewed"` after
annotation. Corpora and query families must be disjoint across the three
splits. Query text and document content are not part of the schema.

The calibration command requires explicit false-acceptance and
false-abstention tolerances:

```bash
python scripts/calibrate_abstention.py \
  --dataset reviewed-bm25-diagnostics.json \
  --output bm25-abstention.json \
  --mode bm25 \
  --max-false-acceptance <tolerance> \
  --max-false-abstention <tolerance>
```

To collect one-pass, numeric features from the bundled benchmark without
writing its questions or passage text, add `--abstention-template
review-required.json` to a `run_evaluation.py` command. The export intentionally
marks the dataset `review_required`, leaves passage relevance, sufficiency,
query family, and split labels blank, and is rejected by the calibration
command until a human completes and reviews those labels. It contains only one
corpus identity and is therefore not sufficient for calibration. Offline fake
embedding exports identify themselves as `offline-hash-v1` and cannot match a
production embedding configuration.

For dense or hybrid datasets, also supply `--embedding-model` with the exact
model identifier in the dataset signature. The command fits passage
relevance, query relevance, evidence-sufficiency, and ambiguity heads using
training data, fits probability calibration on the calibration split, selects
operating points and checks them on the held-out test split. Connected
components of the corpus/query-family grouping are treated as independent
units. For an error metric, a group counts as a failure if any evaluated case
in that group is an error; a one-sided 95% Clopper-Pearson upper bound is
computed over those independent group outcomes. For a success metric, a group
counts as successful only if all evaluated cases in it are successful, and
the reported lower bound is the complement of the group-failure upper bound.
These bounds are deliberately conservative and describe independent-group
failure, not case-level error probability. Case-level rates are also reported
as descriptive observed rates; they are not assigned a confidence interval.

The minimum independent group count is tolerance-dependent:
`max(20, ceil(log(0.05) / log(1 - tolerance)))`. Thus a zero-error result
requires at least 59 independent groups to support a 5% upper bound and 29
groups for a 10% upper bound. Any observed group failures can require more.
Calibration refuses to approve an operating point if the relevant class or
split cannot establish its configured bound. Per-corpus rates are descriptive
only; a single corpus is not treated as an independent sample for inference.
Its report includes false acceptance by unsupported and
out-of-domain intent, false abstention, answerable pass rate, selective
coverage, evidence-sufficiency false acceptance/abstention, clarification
precision/recall, irrelevant-excerpt rate, group-level confidence bounds, and per-corpus
results when the denominators exist. If a metric subset has too few independent
groups, the case-level rate is still reported but its group confidence bounds
are explicitly unavailable; that metric cannot support calibration approval.
Run this
workflow separately for each retrieval mode and embedding model; do not pool
mode-specific scores or interpret probabilities as universally calibrated
outside the matched configuration.

The tool rejects missing or contradictory labels, single-class splits,
overlapping corpus or query-family groups, insufficient independent groups,
unsupported signatures, and held-out group-failure bounds that miss the
requested tolerances. It does not automatically split or label data. The
current 17-case retrieval benchmark
has neither the independent evidence-sufficiency labels nor enough independent
corpora/query families for calibration, and must not be used to approve a
production artifact. Build a substantially larger, independently reviewed
dataset with multiple documents/corpora and query families, including
answerable, ambiguous, lexical-overlap unsupported, and out-of-domain cases.
Use enough held-out negative and positive examples for the chosen confidence
bounds to meet the configured tolerance. The independent-group guarantee does
not imply the same case-level error rate when group sizes differ. Until that is available, no production threshold is
approved and enforcement must remain disabled.

Set `ABSTENTION_MODE=shadow` only with a reviewed artifact matching the exact
runtime retrieval signature and its separately pinned SHA-256 digest to
collect outcome-level diagnostics; it does not block answers. The calibration
CLI prints the digest of the exact written artifact. Configure both
`ABSTENTION_ARTIFACT_PATH` and `ABSTENTION_ARTIFACT_SHA256`; the loader checks
the external digest before parsing or trusting any artifact content. Any
change to a model, threshold, configuration, training-data digest, or
validation report invalidates that pin. With no valid path/digest pair, shadow
reports unavailable scoring and enforcement fails closed at startup.
`disabled` is the backward-compatible default. Do not put document text, raw
queries, or private labels into request telemetry.

The deterministic synthetic dataset in the test suite exercises fitting,
calibration, group-aware held-out reporting, artifact pinning, and runtime
loading. It is an implementation fixture only—not benchmark data, calibration
evidence, or justification for a production threshold.

Enforce mode does not accept a model-generated query rewrite. It keeps the
original question as the authoritative retrieval and answer intent. Clearly
unresolved follow-up patterns request clarification; otherwise the original
question is used unchanged rather than risking changes to relations, entity
roles, or quantifiers. Disabled and shadow modes retain the existing chat-model
rewrite behavior when conversation history is present; that rewrite can call
the chat provider before retrieval.
Dense retrieval may also send the original query to the embedding provider.
These calls can occur before a later evidence decision rejects a query.

The gate only assesses retrieval relevance and labeled evidence sufficiency.
It does not prove that a generated claim is supported by its citation; current
citation-label validation is syntactic, not semantic.

The benchmark preserves the original 13 labeled cases and adds four
non-answerable cases: two unsupported questions (including lexical-overlap and
common-word queries) and two unrelated out-of-domain questions, including
"What is the fastest animal in the world?" The corpus and its hashes are
unchanged.

The runner does not evaluate answer correctness, whether the assistant actually
abstains, faithfulness, or claim-to-source citation support.

## Retrieval versus answer-quality evaluation

Retrieval metrics indicate whether labeled evidence was retrieved and where it
ranked. They do **not** prove that an answer is factually correct or faithful to
the evidence. Citation-label validity only checks whether a label resolves to
a retrieved passage; it does **not** prove that the passage supports the claim.

Manual answer-quality review is a separate process defined in
[`evaluation/answer_quality_review.md`](../evaluation/answer_quality_review.md).
It compares delivered answers with actual retrieved text and separately rates
factual correctness, faithfulness, citation validity, citation support, and
expected action. No reviewed answer-quality results are included in this
repository. Do not infer or claim those results from retrieval scores.

The application's model-declared `[[ABSTAIN]]` marker and `answer_status`
field are not evaluation metrics. A model may still emit unsupported claims
without abstaining, and a valid citation label does not prove that the cited
passage supports the claim. Use manual answer-quality review to assess those
properties; the retrieval benchmark does not test them.

The codebase also has a `citation_metrics` helper that counts valid labels and
source coverage. The current retrieval benchmark runner does not invoke it,
and those counts would not establish semantic citation support.

## Legacy dataset

[`evaluation/cases.json`](../evaluation/cases.json) is an older, unversioned
six-case expected-term dataset. Static inspection found no active consumer;
the current runner loads `benchmark_cases.json` instead. Keep
`cases.json` labeled as legacy/reference material unless a specific consumer
is re-established. It is not part of the current benchmark report.
