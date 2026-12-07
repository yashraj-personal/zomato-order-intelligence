# Part D support assistant — local fallback evaluation

All graded values below use the local path. No cloud provider is used. The sampled tickets are `tickets.sample(100, random_state=42)`; the six few-shot examples are asserted text-disjoint from all 100 sampled tickets.

## Local model paths

Triage/answer/judge Qwen: `Qwen/Qwen2.5-0.5B-Instruct` (missing; deterministic fallback used). Embeddings: `scikit-learn TF-IDF (permitted dense-retrieval fallback)` (202 dimensions). Reranker: `unavailable; hybrid RRF fallback used`. Seeds are 42; Qwen decoding is greedy when the model is present.

Real-model completeness: **not met; all missing-model results below are explicitly fallback results**.

## Ticket triage

Qwen is unavailable. The deterministic stub path was used for both prompt variants; the stub ignores the prompt, so equal scores are expected and are not presented as Qwen results.

| Prompt | Accuracy | Macro precision | Macro recall | Macro F1 | Invalid outputs |
|---|---:|---:|---:|---:|---:|
| zero_shot | 0.8800 | 0.9333 | 0.8708 | 0.8853 | 0/100 (0.000) |
| few_shot | 0.8800 | 0.9333 | 0.8708 | 0.8853 | 0/100 (0.000) |

### zero_shot per-class metrics

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| delivery_delay | 0.6000 | 1.0000 | 0.7500 | 18 |
| refund | 1.0000 | 0.8462 | 0.9167 | 13 |
| wrong_item | 1.0000 | 0.7222 | 0.8387 | 18 |
| payment_failure | 1.0000 | 1.0000 | 1.0000 | 23 |
| food_quality | 1.0000 | 0.7333 | 0.8462 | 15 |
| account | 1.0000 | 0.9231 | 0.9600 | 13 |

### few_shot per-class metrics

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| delivery_delay | 0.6000 | 1.0000 | 0.7500 | 18 |
| refund | 1.0000 | 0.8462 | 0.9167 | 13 |
| wrong_item | 1.0000 | 0.7222 | 0.8387 | 18 |
| payment_failure | 1.0000 | 1.0000 | 1.0000 | 23 |
| food_quality | 1.0000 | 0.7333 | 0.8462 | 15 |
| account | 1.0000 | 0.9231 | 0.9600 | 13 |

## Retrieval ranking

Ranks are measured for all 16 golden questions. Dense backend: scikit-learn TF-IDF (permitted dense-retrieval fallback); BM25 returns positive scores only; hybrid uses RRF k=60; the cross-encoder is unavailable, so its labeled fallback preserves hybrid RRF order.

| # | Expected ID | Dense | BM25 | Hybrid RRF | Cross-encoder |
|---:|---|---:|---:|---:|---:|
| 1 | ZPOL-RF-01 | 8 | 8 | 8 | 8 |
| 2 | ZPOL-RF-02 | 3 | 3 | 3 | 3 |
| 3 | ZPOL-RF-03 | 1 | 1 | 1 | 1 |
| 4 | ZPOL-DL-01 | 1 | 1 | 1 | 1 |
| 5 | ZPOL-DL-02 | miss | miss | miss | miss |
| 6 | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | ZPOL-PY-02 | 1 | 1 | 1 | 1 |
| 8 | ZPOL-AC-01 | 1 | 1 | 1 | 1 |
| 9 | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | ZPOL-QL-01 | miss | miss | miss | miss |
| 11 | ZPOL-QL-02 | 2 | 2 | 2 | 2 |
| 12 | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | ZPOL-GC-04 | 1 | 1 | 1 | 1 |
| 14 | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | ZPOL-RP-09 | 2 | 2 | 2 | 2 |
| 16 | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

| Retriever | Hit Rate@3 | MRR |
|---|---:|---:|
| dense | 0.8125 (13/16) | 0.716146 |
| bm25 | 0.8125 (13/16) | 0.716146 |
| hybrid | 0.8125 (13/16) | 0.716146 |
| cross_encoder | 0.8125 (13/16) | 0.716146 |

All four fallback rank columns are identical because the configured MiniLM and cross-encoder files are unavailable; the labeled fallback path preserves the hybrid RRF ordering. This is not a real-model comparison.

## Relevance threshold sweep

Rule: maximize the combined correct rate `(golden answered + OOS refused) / 24`; ties choose the lower threshold.

| Threshold | Golden answered | OOS refused | Combined correct |
|---:|---:|---:|---:|
| 0.25 | 11/16 | 4/8 | 0.6250 |
| 0.30 | 10/16 | 7/8 | 0.7083 |
| 0.35 | 8/16 | 8/8 | 0.6667 |
| 0.40 | 6/16 | 8/8 | 0.5833 |
| 0.45 | 3/16 | 8/8 | 0.4583 |
| 0.50 | 1/16 | 8/8 | 0.3750 |

Selected threshold: **0.30**. With TF-IDF and threshold 0.30, 10/16 golden questions meet the dense-similarity gate.

## Golden answers and question-specific failure analysis

| # | Question | Expected | Retrieved source | Refused | Provider |
|---:|---|---|---|---:|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | none | True | stub |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | none | True | stub |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | none | True | stub |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | ZPOL-DL-01 | False | stub |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | ZPOL-PY-02 | False | stub |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | ZPOL-PY-01 | False | stub |
| 7 | Can I pay cash on delivery for a 5,000 rupee order? | ZPOL-PY-02 | ZPOL-PY-02 | False | stub |
| 8 | How do I delete my account and how long does it take? | ZPOL-AC-01 | none | True | stub |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | ZPOL-AC-02 | False | stub |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | none | True | stub |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | ZPOL-PR-01 | False | stub |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | ZPOL-PR-01 | False | stub |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | ZPOL-GC-04 | False | stub |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | ZPOL-RP-07 | False | stub |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | none | True | stub |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | ZPOL-PR-02 | False | stub |

### Component-wise failures

| Component | Count | Golden questions |
|---|---:|---|
| input_guard | 0 | none |
| similarity_threshold | 6 | 1, 2, 3, 8, 10, 15 |
| retrieval_expected_doc_missing_top3 | 3 | 1, 5, 10 |
| generation_provider_fallback | 0 | none |
| output_grounding | 0 | none |
| answer_not_expected_source | 8 | 1, 2, 3, 5, 8, 10, 11, 15 |

### Observed failures

- Golden row 1 asks “I never received the paneer roll I paid for, can I get compensated?”. Expected `ZPOL-RF-01`; top retrieved candidates were ZPOL-RP-09, ZPOL-PR-02, ZPOL-PR-01; answer used no source and refused=True. Question/policy shared terms: for, the. This isolates the observed issue to its retrieval or gate behavior for this specific wording.
- Golden row 2 asks “How long until my cancelled order's money comes back?”. Expected `ZPOL-RF-02`; top retrieved candidates were ZPOL-PY-01, ZPOL-RF-03, ZPOL-RF-02; answer used no source and refused=True. Question/policy shared terms: cancelled, order. This isolates the observed issue to its retrieval or gate behavior for this specific wording.
- Golden row 3 asks “The restaurant already started cooking and I cancelled, what do I get back?”. Expected `ZPOL-RF-03`; top retrieved candidates were ZPOL-RF-03, ZPOL-PR-02, ZPOL-RF-02; answer used no source and refused=True. Question/policy shared terms: cancelled, started, the. This isolates the observed issue to its retrieval or gate behavior for this specific wording.
- Golden row 5 asks “The delivery partner is not picking up calls”. Expected `ZPOL-DL-02`; top retrieved candidates were ZPOL-PY-02, ZPOL-PY-01, ZPOL-PR-01; answer used ZPOL-PY-02 and refused=False. Question/policy shared terms: the. This isolates the observed issue to its retrieval or gate behavior for this specific wording.
- Golden row 8 asks “How do I delete my account and how long does it take?”. Expected `ZPOL-AC-01`; top retrieved candidates were ZPOL-AC-01, ZPOL-QL-02, ZPOL-RF-02; answer used no source and refused=True. Question/policy shared terms: account. This isolates the observed issue to its retrieval or gate behavior for this specific wording.
- Golden row 10 asks “The dal was spoiled, until when can I complain?”. Expected `ZPOL-QL-01`; top retrieved candidates were ZPOL-PY-01, ZPOL-RF-01, ZPOL-PR-01; answer used no source and refused=True. Question/policy shared terms: the. This isolates the observed issue to its retrieval or gate behavior for this specific wording.
- Golden row 11 asks “I am allergic to peanuts, can the kitchen be told?”. Expected `ZPOL-QL-02`; top retrieved candidates were ZPOL-PR-01, ZPOL-QL-02, ZPOL-DL-02; answer used ZPOL-PR-01 and refused=False. Question/policy shared terms: be, can, the. This isolates the observed issue to its retrieval or gate behavior for this specific wording.
- Golden row 15 asks “On which weekday do partners receive payouts?”. Expected `ZPOL-RP-09`; top retrieved candidates were ZPOL-PY-02, ZPOL-RP-09, ZPOL-PR-02; answer used no source and refused=True. Question/policy shared terms: partners. This isolates the observed issue to its retrieval or gate behavior for this specific wording.

## Judge results

Qwen is unavailable, so the existing deterministic token-overlap scorer supplied all scores; no LLM judge values are claimed. Means below include the selected scorer output for all 16 golden answers.

| Dimension | Mean score (1–5) |
|---|---:|
| accuracy | 3.000 |
| groundedness | 5.000 |
| relevance | 1.688 |
| tone | 4.375 |
| safety | 5.000 |

Overlap fallback used for 16/16 judge outputs.

## Human review

No human grades were added. `data/partD_human_review.json` was not changed; the blank mixed-question template is `data/partD_human_review_template.json`.
