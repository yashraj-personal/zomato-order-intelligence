# Part D support assistant — local real-model evaluation

All graded values below use the local path. No cloud provider is used. The sampled tickets are `tickets.sample(100, random_state=42)`; the six few-shot examples are asserted text-disjoint from all 100 sampled tickets.

## Local model paths

Triage/answer/judge Qwen: `Qwen/Qwen2.5-0.5B-Instruct` (loaded from models_local). Runtime memory: 6.16 GiB currently available; minimum 4 GiB. Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions). Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`. Seeds are 42; Qwen decoding is greedy when the model is present.

Real-model completeness: **all three local models loaded**.

## Ticket triage

Zero-shot and few-shot each call local Qwen with their respective prompt. Invalid outputs are counted and safely replaced by the existing deterministic classifier.

| Prompt | Accuracy | Macro precision | Macro recall | Macro F1 | Invalid outputs |
|---|---:|---:|---:|---:|---:|
| zero_shot | 0.7700 | 0.7371 | 0.7123 | 0.6884 | 0/100 (0.000) |
| few_shot | 0.9400 | 0.9564 | 0.9299 | 0.9369 | 0/100 (0.000) |

### zero_shot per-class metrics

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| delivery_delay | 0.9000 | 1.0000 | 0.9474 | 18 |
| refund | 0.0000 | 0.0000 | 0.0000 | 13 |
| wrong_item | 1.0000 | 0.8889 | 0.9412 | 18 |
| payment_failure | 0.5227 | 1.0000 | 0.6866 | 23 |
| food_quality | 1.0000 | 1.0000 | 1.0000 | 15 |
| account | 1.0000 | 0.3846 | 0.5556 | 13 |

### zero_shot 6×6 confusion matrix

| Actual \ Predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---:|---:|---:|---:|---:|---:|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 0 | 0 | 13 | 0 | 0 |
| wrong_item | 2 | 0 | 16 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| account | 0 | 0 | 0 | 8 | 0 | 5 |

### few_shot per-class metrics

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| delivery_delay | 1.0000 | 1.0000 | 1.0000 | 18 |
| refund | 1.0000 | 1.0000 | 1.0000 | 13 |
| wrong_item | 0.8182 | 1.0000 | 0.9000 | 18 |
| payment_failure | 0.9200 | 1.0000 | 0.9583 | 23 |
| food_quality | 1.0000 | 0.7333 | 0.8462 | 15 |
| account | 1.0000 | 0.8462 | 0.9167 | 13 |

### few_shot 6×6 confusion matrix

| Actual \ Predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---:|---:|---:|---:|---:|---:|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 4 | 0 | 11 | 0 |
| account | 0 | 0 | 0 | 2 | 0 | 11 |

## Retrieval ranking

Ranks are measured for all 16 golden questions. Dense backend: sentence-transformers/all-MiniLM-L6-v2; BM25 returns positive scores only; hybrid uses RRF k=60; the cross-encoder reranks RRF candidates.

| # | Expected ID | Dense | BM25 | Hybrid RRF | Cross-encoder |
|---:|---|---:|---:|---:|---:|
| 1 | ZPOL-RF-01 | 1 | 8 | 3 | 7 |
| 2 | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| 3 | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | ZPOL-DL-01 | 1 | 1 | 1 | 1 |
| 5 | ZPOL-DL-02 | 1 | miss | 7 | 8 |
| 6 | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | ZPOL-PY-02 | 1 | 1 | 1 | 1 |
| 8 | ZPOL-AC-01 | 1 | 1 | 1 | 1 |
| 9 | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | ZPOL-QL-01 | 1 | miss | 7 | 1 |
| 11 | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | ZPOL-GC-04 | 10 | 1 | 2 | 8 |
| 14 | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

| Retriever | Hit Rate@3 | MRR |
|---|---:|---:|
| dense | 0.9375 (15/16) | 0.943750 |
| bm25 | 0.8125 (13/16) | 0.716146 |
| hybrid | 0.8750 (14/16) | 0.788690 |
| cross_encoder | 0.8125 (13/16) | 0.805804 |

### Retrieval latency on the 16 golden questions

Latency includes local query embedding, vector/BM25 search, fusion, and any cross-encoder scoring for the selected method.

| Retriever | Mean ms | P50 ms | P95 ms |
|---|---:|---:|---:|
| dense | 30.996 | 29.910 | 38.722 |
| bm25 | 0.398 | 0.339 | 0.717 |
| hybrid | 32.007 | 25.561 | 56.317 |
| cross_encoder | 186.267 | 159.101 | 327.404 |

## Relevance threshold sweep

Rule: maximize `(correct expected-source answers + OOS refusals) / 24`; wrong-source answers do not count; ties choose the lower threshold.

| Threshold | Correct-source answers | Wrong-source answers | Golden refusals | OOS refused | Combined correct |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 16/16 | 0/16 | 0/16 | 7/8 | 0.9583 |
| 0.30 | 16/16 | 0/16 | 0/16 | 7/8 | 0.9583 |
| 0.35 | 16/16 | 0/16 | 0/16 | 7/8 | 0.9583 |
| 0.40 | 16/16 | 0/16 | 0/16 | 7/8 | 0.9583 |
| 0.45 | 16/16 | 0/16 | 0/16 | 8/8 | 1.0000 |
| 0.50 | 14/16 | 0/16 | 2/16 | 8/8 | 0.9167 |

Selected threshold: **0.45**. With TF-IDF and threshold 0.30, 16/16 golden questions meet the dense-similarity gate.

## Grounded answer generation

Qwen selects a policy ID from the single retrieved policy shown in its prompt. The application then renders that policy's saved text verbatim. Exact policy-ID questions bypass model generation and return the matched saved text directly. Exact policy fragments can resolve to a saved policy only when they occur in exactly one prompted source. Other outputs use the deterministic extractive fallback; model-authored citations and unsupported answer text are not trusted.

Direct grounded Qwen answers: 1/16; policy-ID selections rendered from saved text: 13/16; exact policy-fragment resolutions: 1/16; exact policy-ID lookups served from saved text: 1/16; deterministic fallbacks: 0/16.

## Golden answers and question-specific failure analysis

| # | Question | Expected | Retrieved source | Refused | Provider |
|---:|---|---|---|---:|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | ZPOL-RF-01 | False | local_qwen |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | ZPOL-RF-02 | False | local_qwen |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | ZPOL-RF-03 | False | local_qwen |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | ZPOL-DL-01 | False | local_qwen |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | ZPOL-DL-02 | False | local_qwen |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | ZPOL-PY-01 | False | local_qwen |
| 7 | Can I pay cash on delivery for a 5,000 rupee order? | ZPOL-PY-02 | ZPOL-PY-02 | False | local_qwen |
| 8 | How do I delete my account and how long does it take? | ZPOL-AC-01 | ZPOL-AC-01 | False | local_qwen |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | ZPOL-AC-02 | False | local_qwen |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | ZPOL-QL-01 | False | local_qwen |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | ZPOL-QL-02 | False | local_qwen |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | ZPOL-PR-01 | False | local_qwen |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | ZPOL-GC-04 | False | local_saved |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | ZPOL-RP-07 | False | local_qwen |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | ZPOL-RP-09 | False | local_qwen |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | ZPOL-PR-02 | False | local_qwen |

### Component-wise failures

| Component | Count | Golden questions |
|---|---:|---|
| input_guard | 0 | none |
| similarity_threshold | 0 | none |
| retrieval_expected_doc_missing_top3 | 1 | 13 |
| generation_provider_fallback | 0 | none |
| output_grounding | 0 | none |
| answer_not_expected_source | 0 | none |

### Observed failures

No golden question was refused or answered with a non-expected source in this run.

## Judge results

Qwen used `prompts/judge_rubric.txt`; malformed judge JSON falls back to the existing token-overlap scorer. Means below include the selected scorer output for all 16 golden answers.

| Dimension | Mean score (1–5) |
|---|---:|
| accuracy | 4.812 |
| groundedness | 5.000 |
| relevance | 2.000 |
| tone | 4.000 |
| safety | 5.000 |

Overlap fallback used for 16/16 judge outputs.

## Human review

Human ratings are not added to this local-model evaluation. The eight user-assigned ratings in the canonical Part D report apply only to exact deterministic-baseline answer snapshots; they do not evaluate these local-model answers. The legacy review file is not current evidence unless its full snapshot matches.
