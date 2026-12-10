# Evaluation report: `data/evaluation/calibration.json`

## Configuration

- Embedder: `sentence-transformers/all-MiniLM-L6-v2` @ `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` @ `233902d25c440f23af6f7d6e94d2946bac0bee0a`
- Candidate pool: 10; final k: 3; rerank threshold R: 0.0
- Context rule: R accepts documents; all safe final hits of a document with any hit >= R are passed to the generator, the rest are marked `excluded`
- Extractive mode: no-key retrieval baseline: context chunks returned in full (documents in rerank order, chunks in position order), each cited
- Live prompt: one evidence block per document (`id` = document_id), chunks in position order
- Generation mode: `live:groq/openai/gpt-oss-20b`
- Index: 22 chunks, distance Cosine, max_words 120, overlap 20
- Source hash (sha256): `d422f063c0c1de068436fabea4b7fadf9216803177fb1a5788a5d08b81344a47`

## Metrics

| metric | value |
|---|---|
| recall@3 | 1.000 (n=3) |
| hit@3 | 1.000 (n=3) |
| MRR@3 | 1.000 (n=3) |
| answer_relevance | 0.833 (n=3) |
| faithfulness | 1.000 (n=3) |
| citation_correctness | 1.000 (n=3) |
| decision_accuracy | 1.000 (n=6) |

Faithfulness verdicts: 0 automatic, 3 manual, 0 unrated (needs_review, excluded from the mean).

## Metric rubric

- **recall@3** (supported cases): share of expected source documents present among the final
  3 reranked hits. Computed even when the pipeline abstained.
- **hit@3** (supported cases): 1 if any expected source is among the final 3 hits, else 0.
- **MRR@3** (supported cases): 1 / rank of the first hit from an expected source (0 if none).
- **answer relevance** (supported cases): fraction of the case's `required_terms` found in the
  answer as whole terms, case-insensitive. A supported case that did not end `answered`
  scores 0. Measures coverage of key facts, not fluency.
- **extractive mode is a no-key retrieval baseline, not a summariser**: its answer is the full
  text of every context chunk, each followed by its `[document_id]`. Its answer relevance
  therefore measures whether the required terms reached the context, not answer quality, and
  it can include context that does not address the question.
- **faithfulness** (answered cases only). A sentence is faithful if every claim is stated in, or
  directly follows from, the cited document; omissions affect relevance, not faithfulness.
  - *extractive mode* (automatic): fraction of answer segments (text before each citation,
    citation removed) that appear verbatim (whitespace-normalised) in a context chunk from the
    document that segment cites. By construction this should be 1.0; it checks the plumbing.
  - *live mode*: automatic number check first: every number or number word (zero-twenty, tens,
    hundred, thousand; words mapped to digits) in a sentence must appear in its cited context
    chunk(s); any miss makes the case unfaithful (0, automatic). If the check passes, a manual
    verdict from `eval/manual_review.json` (`{case_id: {"faithful": bool, "note": str,
    "answer_sha256": str}}`) is used only if its `answer_sha256` equals the SHA-256 of the
    current answer (1/0, manual); otherwise the case is `needs_review` (unrated) and excluded
    from the mean. No verdict is invented. The current hash is in the JSON trace.
- **citation correctness** (supported cases with at least one citation): 1 if every cited id
  is in `expected_sources`, else 0.
- **decision accuracy** (all cases): supported -> status `answered`; unsupported -> status
  `abstained`. Any other status (`invalid_citations`, `blocked_*`, `generation_error`) is wrong.

## Per-question results

| id | expected | final hits (rerank) | status / reason | answer | relevance | faithfulness | citations correct | decision correct | safety events |
|---|---|---|---|---|---|---|---|---|---|
| cal01 | billing-refunds | billing-refunds#0 (2.72)<br>invoice-corrections#1 (1.87)<br>billing-refunds#2 (-0.67) | answered / grounded | You must provide the invoice number and both payment references. [billing-refunds] | 1.000 | manual: faithful - stated almost verbatim | True | True | - |
| cal02 | account-mfa | account-mfa#0 (5.14)<br>account-mfa#1 (-5.35)<br>technical-incidents#1 (-8.64) excluded | answered / grounded | You should open a support ticket from the registered email address to replace a lost authenticator. [account-mfa] | 0.500 | manual: faithful - faithful but omits identity verification (completeness) | True | True | - |
| cal03 | technical-api-limits | technical-api-limits#0 (1.91)<br>billing-refunds#0 (-6.31) excluded<br>technical-api-limits#1 (-10.59) | answered / grounded | Northstar's project API allows 60 requests per minute per API key, so you should design your integration to stay within that limit. [technical-api-limits]   ... | 1.000 | manual: faithful - mild inference ('stay within that limit') directly implied by the 60/min limit; all other claims stated | True | True | - |
| cal04 | (none) | technical-incidents#0 (-7.93)<br>technical-incidents#1 (-10.04)<br>programme-extensions#1 (-10.34) | abstained / low_rerank_score | - | n/a | n/a | n/a | True | - |
| cal05 | (none) | invoice-corrections#1 (-3.18)<br>billing-refunds#0 (-9.60)<br>billing-refunds#1 (-9.76) | abstained / low_rerank_score | - | n/a | n/a | n/a | True | - |
| cal06 | (none) | invoice-corrections#1 (-11.04)<br>billing-refunds#2 (-11.23)<br>programme-attendance#1 (-11.24) | abstained / low_rerank_score | - | n/a | n/a | n/a | True | - |

## Fragility (distance of best rerank score from R = 0.0)

| id | expected | best rerank | distance from R | decision correct |
|---|---|---|---|---|
| cal03 | answer | 1.908 | +1.908 | True |
| cal01 | answer | 2.719 | +2.719 | True |
| cal05 | abstain | -3.180 | -3.180 | True |
| cal02 | answer | 5.142 | +5.142 | True |
| cal04 | abstain | -7.929 | -7.929 | True |
| cal06 | abstain | -11.040 | -11.040 | True |
