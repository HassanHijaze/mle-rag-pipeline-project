# Rejected: sentence-level cross-encoder scoring for extractive mode

**Tried on:** calibration.json only, step 5b.

**Design:** each sentence of the context chunks was scored against the question with
`cross-encoder/ms-marco-MiniLM-L-6-v2` (rev `233902d2…`). The best sentence was always kept;
other sentences were added if their score was >= R (0.0), up to 3 in total.

**Result:** the extractive answer relevance fell from 0.667 (the earlier word-overlap
selection) to **0.167**. Both failures picked the wrong sentence:

## cal01: "Which payment details must I include when reporting a duplicate charge?"

| score | chunk | sentence |
|---:|---|---|
| **1.129** | billing-refunds#2 | Requests unrelated to duplicate payment or an incorrect invoice must be escalated to the programme operations team for review under the enrolment terms. ← *chosen* |
| -0.734 | invoice-corrections#1 | Duplicate charges follow the refund procedure in the separate billing policy. |
| -1.762 | billing-refunds#0 | Northstar refunds duplicate payments when two captured transactions correspond to the same invoice. |
| -2.943 | billing-refunds#0 | **The requester must provide the invoice number and both payment references within 30 calendar days of the second charge.** ← *the answer* |
| -7.907 | invoice-corrections#1 | Correcting invoice details does not change a subscription, move a payment to a different customer, or initiate a refund. |
| -11.115 | billing-refunds#2 | A dissatisfaction with course content is not automatically a billing error. |

## cal03: "How should my integration handle rate limiting from the Northstar API?"

| score | chunk | sentence |
|---:|---|---|
| **-2.042** | technical-api-limits#0 | Northstar's project API accepts 60 requests per minute per API key. ← *chosen* |
| -10.740 | technical-api-limits#0 | A response with HTTP status `429` indicates that the limit has been reached. |
| -11.048 | technical-api-limits#1 | API keys must not be pasted into tickets, chat messages, or generation prompts. |
| -11.308 | technical-api-limits#1 | Repeated immediate requests increase load and may extend the disruption. |
| -11.316 | technical-api-limits#1 | **Clients receiving `429` should wait and retry using exponential backoff.** ← *the answer, ranked last* |

## Why it was rejected

The cross-encoder was trained to score whole passages (MS MARCO). Scored one sentence at a time,
without the surrounding text:

- it rewards sentences that repeat the question's words ("duplicate payment") over the sentence
  that answers it;
- it misses answers that depend on context: the backoff sentence never mentions "rate limit".

Choosing another sentence-selection rule on 3 answerable calibration cases would have been
overfitting. Extractive mode was therefore turned into a no-key retrieval baseline that returns
the context chunks in full.
