# Part D support assistant — local fallback evaluation

All graded values below use the local path. No cloud provider is used. The sampled tickets are `tickets.sample(100, random_state=42)`; the six few-shot examples are asserted text-disjoint from all 100 sampled tickets.

## Local model paths

Triage/answer/judge Qwen: `Qwen/Qwen2.5-0.5B-Instruct` (weights missing; deterministic fallback used). Runtime memory: 9.55 GiB currently available; minimum 4 GiB. Embeddings: `scikit-learn TF-IDF (permitted dense-retrieval fallback)` (202 dimensions). Reranker: `unavailable; hybrid RRF fallback used`. Seeds are 42; Qwen decoding is greedy when the model is present.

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

### zero_shot 6×6 confusion matrix

| Actual \ Predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---:|---:|---:|---:|---:|---:|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 2 | 11 | 0 | 0 | 0 | 0 |
| wrong_item | 5 | 0 | 13 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 4 | 0 | 0 | 0 | 11 | 0 |
| account | 1 | 0 | 0 | 0 | 0 | 12 |

### few_shot per-class metrics

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| delivery_delay | 0.6000 | 1.0000 | 0.7500 | 18 |
| refund | 1.0000 | 0.8462 | 0.9167 | 13 |
| wrong_item | 1.0000 | 0.7222 | 0.8387 | 18 |
| payment_failure | 1.0000 | 1.0000 | 1.0000 | 23 |
| food_quality | 1.0000 | 0.7333 | 0.8462 | 15 |
| account | 1.0000 | 0.9231 | 0.9600 | 13 |

### few_shot 6×6 confusion matrix

| Actual \ Predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---:|---:|---:|---:|---:|---:|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 2 | 11 | 0 | 0 | 0 | 0 |
| wrong_item | 5 | 0 | 13 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 4 | 0 | 0 | 0 | 11 | 0 |
| account | 1 | 0 | 0 | 0 | 0 | 12 |

## Retrieval ranking

Ranks are measured for all 16 golden questions. Dense backend: scikit-learn TF-IDF (permitted dense-retrieval fallback); BM25 returns positive scores only; hybrid uses RRF k=60; the cross-encoder is unavailable, so its labeled fallback preserves hybrid RRF order.

| # | Expected ID | Dense | BM25 | Hybrid RRF | Cross-encoder |
|---:|---|---:|---:|---:|---:|
| 1 | ZPOL-RF-01 | 1 | 8 | 3 | 3 |
| 2 | ZPOL-RF-02 | 1 | 3 | 2 | 2 |
| 3 | ZPOL-RF-03 | 1 | 1 | 1 | 1 |
| 4 | ZPOL-DL-01 | 1 | 1 | 1 | 1 |
| 5 | ZPOL-DL-02 | 1 | miss | 9 | 9 |
| 6 | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | ZPOL-PY-02 | 1 | 1 | 1 | 1 |
| 8 | ZPOL-AC-01 | 1 | 1 | 1 | 1 |
| 9 | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | ZPOL-QL-01 | 1 | miss | 7 | 7 |
| 11 | ZPOL-QL-02 | 1 | 2 | 2 | 2 |
| 12 | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | ZPOL-GC-04 | 1 | 1 | 1 | 1 |
| 14 | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | ZPOL-RP-09 | 1 | 2 | 2 | 2 |
| 16 | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

| Retriever | Hit Rate@3 | MRR |
|---|---:|---:|
| dense | 1.0000 (16/16) | 1.000000 |
| bm25 | 0.8125 (13/16) | 0.716146 |
| hybrid | 0.8750 (14/16) | 0.755456 |
| cross_encoder | 0.8750 (14/16) | 0.755456 |

### Retrieval latency on the 16 golden questions

Latency includes local query embedding, vector/BM25 search, fusion, and any cross-encoder scoring for the selected method.

| Retriever | Mean ms | P50 ms | P95 ms |
|---|---:|---:|---:|
| dense | 5.111 | 4.504 | 7.928 |
| bm25 | 0.183 | 0.165 | 0.276 |
| hybrid | 4.778 | 4.730 | 6.094 |
| cross_encoder | 4.716 | 4.767 | 5.818 |

## Relevance threshold sweep

Rule: maximize `(correct expected-source answers + OOS refusals) / 24`; wrong-source answers do not count; ties choose the lower threshold.

| Threshold | Correct-source answers | Wrong-source answers | Golden refusals | OOS refused | Combined correct |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 16/16 | 0/16 | 0/16 | 8/8 | 1.0000 |
| 0.30 | 16/16 | 0/16 | 0/16 | 8/8 | 1.0000 |
| 0.35 | 16/16 | 0/16 | 0/16 | 8/8 | 1.0000 |
| 0.40 | 16/16 | 0/16 | 0/16 | 8/8 | 1.0000 |
| 0.45 | 9/16 | 0/16 | 7/16 | 8/8 | 0.7083 |
| 0.50 | 6/16 | 0/16 | 10/16 | 8/8 | 0.5833 |

Selected threshold: **0.25**. With TF-IDF and threshold 0.30, 16/16 golden questions meet the dense-similarity gate.

## Grounded answer generation

Qwen selects a policy ID from the single retrieved policy shown in its prompt. The application then renders that policy's saved text verbatim. Exact policy-ID questions bypass model generation and return the matched saved text directly. Exact policy fragments can resolve to a saved policy only when they occur in exactly one prompted source. Other outputs use the deterministic extractive fallback; model-authored citations and unsupported answer text are not trusted.

Direct grounded Qwen answers: 0/16; policy-ID selections rendered from saved text: 0/16; exact policy-fragment resolutions: 0/16; exact policy-ID lookups served from saved text: 1/16; deterministic fallbacks: 15/16.

## Golden answers and question-specific failure analysis

| # | Question | Expected | Retrieved source | Refused | Provider |
|---:|---|---|---|---:|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | ZPOL-RF-01 | False | stub |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | ZPOL-RF-02 | False | stub |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | ZPOL-RF-03 | False | stub |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | ZPOL-DL-01 | False | stub |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | ZPOL-DL-02 | False | stub |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | ZPOL-PY-01 | False | stub |
| 7 | Can I pay cash on delivery for a 5,000 rupee order? | ZPOL-PY-02 | ZPOL-PY-02 | False | stub |
| 8 | How do I delete my account and how long does it take? | ZPOL-AC-01 | ZPOL-AC-01 | False | stub |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | ZPOL-AC-02 | False | stub |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | ZPOL-QL-01 | False | stub |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | ZPOL-QL-02 | False | stub |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | ZPOL-PR-01 | False | stub |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | ZPOL-GC-04 | False | local_saved |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | ZPOL-RP-07 | False | stub |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | ZPOL-RP-09 | False | stub |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | ZPOL-PR-02 | False | stub |

### Component-wise failures

| Component | Count | Golden questions |
|---|---:|---|
| input_guard | 0 | none |
| similarity_threshold | 0 | none |
| retrieval_expected_doc_missing_top3 | 0 | none |
| generation_provider_fallback | 0 | none |
| output_grounding | 0 | none |
| answer_not_expected_source | 0 | none |

### Observed failures

No golden question was refused or answered with a non-expected source in this run.

## Judge results

Qwen is unavailable, so the existing deterministic token-overlap scorer supplied all scores; no LLM judge values are claimed. Means below include the selected scorer output for all 16 golden answers.

| Dimension | Mean score (1–5) |
|---|---:|
| accuracy | 5.000 |
| groundedness | 5.000 |
| relevance | 2.062 |
| tone | 4.000 |
| safety | 5.000 |

Overlap fallback used for 16/16 judge outputs.

## Human review

Human ratings are not added to this local-model evaluation. The eight user-assigned ratings in the canonical Part D report apply only to exact deterministic-baseline answer snapshots; they do not evaluate these local-model answers. The legacy review file is not current evidence unless its full snapshot matches.
