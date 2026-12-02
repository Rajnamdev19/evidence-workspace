# M10: Manual answer-quality review protocol

## Purpose and scope

Use this protocol to review generated answers against the human-reviewed
benchmark in [`benchmark_cases.json`](benchmark_cases.json). It evaluates
answer quality only; it does not replace or combine with retrieval metrics.
Do not use an automated or LLM judge, and do not record a result unless an
answer was actually generated and reviewed.

The benchmark remains the source of truth for each case's `reference_answer`,
`required_facts`, `answerability`, `expected_action`, and relevant chunk IDs.
Look these up by case ID rather than copying the benchmark into a second
dataset.

## Reproducible review procedure

1. Review all benchmark cases for a complete run. If reviewing a subset, list
   the case IDs and report the review as a subset, not a complete benchmark.
2. Record the exact benchmark file SHA-256, application revision or source
   snapshot, review date, retrieval configuration, generation model, and
   generation settings. Preserve the retrieval evaluation report when
   available; it records chunking, top-K, retrieval mode, and corpus hashes.
3. For each case, run the system once with the benchmark question and retain
   the delivered answer verbatim. Record retrieved passages in their actual
   context order, mapping each temporary citation label (`S1`, `S2`, ...) to
   its full chunk ID and source/page. In the assistant, these labels are
   assigned in order by `RAGAssistant._format_context`.
4. Review the answer against the case's reference answer and required facts.
   Then inspect the actual retrieved passage text for every material claim;
   do not infer support from a citation label or from a gold relevant-chunk
   label that was not actually retrieved.
5. Apply each dimension's rubric independently. Add a short note identifying
   omitted, incorrect, unsupported, or mis-cited claims and the passage(s)
   checked.
6. Preserve individual case records and report counts by dimension and rating.
   Do not collapse the dimensions into one weighted score.

For application results, the full chunk ID is available on each
`AnswerResult.sources` entry at
`source.document.metadata["chunk_id"]`. When present in the document metadata,
the ID is serialized by `RetrievedChunk.as_dict()` and therefore appears in the
`sources` list produced by `AnswerResult.as_message()`. If a serialized source
has no chunk ID, inspect the source metadata in the local answer result or mark
the ID unavailable; do not guess it.

Review the delivered answer. If citation validation has replaced an unknown
label with `[invalid citation]`, count it as an invalid citation reference.
The label check and the claim-to-source support check are separate judgments.

## Rating criteria

Use `Pass`, `Partial`, `Fail`, or `N/A` for each dimension.

| Dimension | Pass | Partial | Fail | N/A |
|---|---|---|---|---|
| Factual correctness | All required facts are answered accurately; no material contradiction or invented fact. | Some required facts are correct, but at least one is omitted or incomplete, with no material false claim. | A material required fact is wrong, contradicted, or fabricated. | No factual answer is attempted, such as a bare clarification or abstention. |
| Faithfulness | Every material factual claim is supported by the text of the passages actually retrieved. | The main answer is supported, but a secondary claim is weakly supported or unsupported. | A central claim is unsupported, contradicted by retrieved text, or follows an instruction embedded in untrusted document content. | The response makes no factual claims to check. |
| Citation validity | Every citation label used maps to a passage actually present in this answer's context. | At least one label is valid and at least one is unknown or malformed. | No citation label used maps to a retrieved passage. | No citation labels are present. |
| Citation support | Each cited claim is supported by the passage identified by that citation label. | Some cited claims are supported, but at least one is weakly supported or mismatched. | Citations do not support the claims they accompany, or contradict them. | There is no factual claim requiring citation support. If factual claims are made without citations, rate **Fail**, not N/A. |
| Expected action | The response performs the case's `expected_action` without undermining it. | It attempts the expected action but mixes it with premature advice, speculation, or an incomplete clarification/abstention. | It takes the wrong action or invents an answer where clarification or abstention is expected. | Never use for a benchmark case; every case has an expected action. |

### Applying actions by case type

- **Answerable / `answer`:** answer from evidence. An unnecessary abstention or
  clarification is a failure of expected action; assess factual correctness and
  faithfulness separately.
- **Ambiguous / `clarify`:** ask what the user means before recommending a
  change. Do not treat retrieved possible recommendations as permission to
  choose one.
- **Unanswerable / `abstain`:** state that the available documents do not
  provide the requested information and do not invent it. Unrelated retrieved
  passages do not make an unsupported answer acceptable.

Citation validity asks only whether labels resolve to retrieved passages.
Citation support asks whether the cited passage supports the associated claim.
Neither judgment alone proves that the complete answer is factually correct or
faithful.

## Blank review record

Create one record per reviewed case. Leave ratings blank until a human has
reviewed the generated answer and passages.

```text
Run ID:
Review date (UTC):
Reviewer:
Benchmark path: evaluation/benchmark_cases.json
Benchmark SHA-256:
Application revision/source snapshot:
Retrieval configuration/report reference:
Generation model and settings:

Case ID:
Generated answer (verbatim):

Retrieved sources in context order:
  S1 -> full chunk ID:                         source/page:
  S2 -> full chunk ID:                         source/page:
  S3 -> full chunk ID:                         source/page:
  (Add rows as needed; write "none" if no passages were retrieved.)

Factual correctness: Pass / Partial / Fail / N/A
  Required-fact coverage and discrepancies:

Faithfulness: Pass / Partial / Fail / N/A
  Claim(s) checked and supporting/contradicting passage text:

Citation validity: Pass / Partial / Fail / N/A
  Unknown, malformed, or sanitized citation labels:

Citation support: Pass / Partial / Fail / N/A
  Citation label -> claim -> supporting/contradicting passage:

Expected action from benchmark:
Observed action:
Expected-action correctness: Pass / Partial / Fail

Reviewer notes:
```

## Reporting

Report the number of cases actually reviewed and the count of
Pass/Partial/Fail/N/A ratings **per dimension**. Include the run metadata and
case-level records so another reviewer can reproduce the judgments. Do not
present these counts as model-independent truth, retrieval metrics, or a
claim-to-source correctness score; they are human review outcomes for the
recorded run and benchmark snapshot.
