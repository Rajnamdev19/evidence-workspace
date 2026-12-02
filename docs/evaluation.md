# Evaluation

## Active retrieval benchmark

[`evaluation/benchmark_cases.json`](../evaluation/benchmark_cases.json) is the
active, versioned benchmark used by
[`scripts/run_evaluation.py`](../scripts/run_evaluation.py). It contains 13
questions with chunk-level relevance labels and answerability categories. Its
corpus is three bundled Markdown files: two sample documents and the synthetic
identifier fixture. The benchmark records the corpus SHA-256 hashes, chunk size,
and overlap; the runner validates corpus hashes and relevance IDs before
scoring.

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

## Metrics

Metrics are calculated for answerable and ambiguous cases with relevance
labels. Unanswerable cases are not included in retrieval-quality scores.

- **Hit Rate@K:** fraction of scored cases with at least one relevant chunk in
  the top K.
- **Mean Reciprocal Rank (MRR):** average reciprocal rank of the first relevant
  result; a case with no relevant result contributes zero.
- **Recall@K:** fraction of the case's labeled relevant chunks retrieved in the
  top K.
- **nDCG@K:** normalized discounted cumulative gain using the benchmark's
  graded relevance labels.
- **Mean retrieval latency:** average elapsed time around `retriever.search`
  for all cases. It includes query embedding performed inside search, where
  applicable, and excludes index construction. It is a local run measurement,
  not a service-level latency guarantee.

The runner reports these metrics overall and by answerability, plus per-case
results and configuration. It does not report Precision@K, answer correctness,
faithfulness, or claim-to-source citation support.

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
