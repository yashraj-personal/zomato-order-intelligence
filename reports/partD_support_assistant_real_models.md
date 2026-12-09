# Part D support assistant — local real-model evaluation

All graded values below use the local path. No cloud provider is used. The sampled tickets are `tickets.sample(100, random_state=42)`; the six few-shot examples are asserted text-disjoint from all 100 sampled tickets.

## Local model paths

Triage/answer/judge Qwen: `Qwen/Qwen2.5-0.5B-Instruct` (loaded from models_local). Runtime memory: 10.80 GiB currently available; minimum 4 GiB. Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions). Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`. Seeds are 42; Qwen decoding is greedy when the model is present.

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
| 4 | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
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
| dense | 0.8750 (14/16) | 0.891667 |
| bm25 | 0.8125 (13/16) | 0.716146 |
| hybrid | 0.8750 (14/16) | 0.747024 |
| cross_encoder | 0.8125 (13/16) | 0.805804 |

### Retrieval latency on the 16 golden questions

Latency includes local query embedding, vector/BM25 search, fusion, and any cross-encoder scoring for the selected method.

| Retriever | Mean ms | P50 ms | P95 ms |
|---|---:|---:|---:|
| dense | 13.193 | 11.005 | 26.584 |
| bm25 | 0.136 | 0.131 | 0.202 |
| hybrid | 8.281 | 8.266 | 9.753 |
| cross_encoder | 65.843 | 65.336 | 82.426 |

## Relevance threshold sweep

Rule: maximize `(correct expected-source answers + OOS refusals) / 24`; wrong-source answers do not count; ties choose the lower threshold.

| Threshold | Correct-source answers | Wrong-source answers | Golden refusals | OOS refused | Combined correct |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 12/16 | 3/16 | 1/16 | 7/8 | 0.7917 |
| 0.30 | 12/16 | 3/16 | 1/16 | 7/8 | 0.7917 |
| 0.35 | 12/16 | 3/16 | 1/16 | 7/8 | 0.7917 |
| 0.40 | 12/16 | 3/16 | 1/16 | 7/8 | 0.7917 |
| 0.45 | 12/16 | 2/16 | 2/16 | 8/8 | 0.8333 |
| 0.50 | 10/16 | 2/16 | 4/16 | 8/8 | 0.7500 |

Selected threshold: **0.45**. With TF-IDF and threshold 0.30, 12/16 golden questions meet the dense-similarity gate.

## Golden answers and question-specific failure analysis

| # | Question | Expected | Retrieved source | Refused | Provider |
|---:|---|---|---|---:|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | none | True | stub |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | ZPOL-RF-02 | False | local_qwen |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | ZPOL-RF-02 | False | local_qwen |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | none | True | local_qwen |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | ZPOL-PY-02 | False | stub |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | ZPOL-PY-01 | False | stub |
| 7 | Can I pay cash on delivery for a 5,000 rupee order? | ZPOL-PY-02 | none | True | local_qwen |
| 8 | How do I delete my account and how long does it take? | ZPOL-AC-01 | ZPOL-AC-01 | False | stub |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | ZPOL-AC-02 | False | stub |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | ZPOL-QL-01 | False | local_qwen |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | ZPOL-QL-02 | False | stub |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | ZPOL-PR-01 | False | stub |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | none | True | stub |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | ZPOL-RP-07 | False | local_qwen |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | ZPOL-RP-09 | False | stub |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | ZPOL-PR-02 | False | local_qwen |

### Component-wise failures

| Component | Count | Golden questions |
|---|---:|---|
| input_guard | 0 | none |
| similarity_threshold | 1 | 13 |
| retrieval_expected_doc_missing_top3 | 2 | 4, 13 |
| generation_provider_fallback | 9 | 1, 5, 6, 8, 9, 11, 12, 13, 15 |
| output_grounding | 2 | 4, 7 |
| answer_not_expected_source | 6 | 1, 3, 4, 5, 7, 13 |

### Observed failures

- Golden row 1 asks “I never received the paneer roll I paid for, can I get compensated?”. Expected `ZPOL-RF-01`; top retrieved candidates were ZPOL-RF-01, ZPOL-RF-03, ZPOL-RF-02; answer used no source and refused=True. Question/policy shared terms: for, the. This isolates the observed issue to its retrieval or gate behavior for this specific wording.
- Golden row 3 asks “The restaurant already started cooking and I cancelled, what do I get back?”. Expected `ZPOL-RF-03`; top retrieved candidates were ZPOL-RF-03, ZPOL-RF-02, ZPOL-RP-07; answer used ZPOL-RF-02 and refused=False. Question/policy shared terms: cancelled, started, the. This isolates the observed issue to its retrieval or gate behavior for this specific wording.
- Golden row 4 asks “My food came 40 minutes later than promised, do I get anything?”. Expected `ZPOL-DL-01`; top retrieved candidates were ZPOL-QL-01, ZPOL-RF-03, ZPOL-RF-01; answer used no source and refused=True. Question/policy shared terms: minutes, promised, than. This isolates the observed issue to its retrieval or gate behavior for this specific wording.
- Golden row 5 asks “The delivery partner is not picking up calls”. Expected `ZPOL-DL-02`; top retrieved candidates were ZPOL-DL-02, ZPOL-SF-02, ZPOL-SF-01; answer used ZPOL-PY-02 and refused=False. Question/policy shared terms: the. This isolates the observed issue to its retrieval or gate behavior for this specific wording.
- Golden row 7 asks “Can I pay cash on delivery for a 5,000 rupee order?”. Expected `ZPOL-PY-02`; top retrieved candidates were ZPOL-PY-02, ZPOL-PR-02, ZPOL-PY-01; answer used no source and refused=True. Question/policy shared terms: 000, cash, delivery, for, on. This isolates the observed issue to its retrieval or gate behavior for this specific wording.
- Golden row 13 asks “What does ZPOL-GC-04 say?”. Expected `ZPOL-GC-04`; top retrieved candidates were ZPOL-DL-01, ZPOL-SF-02, ZPOL-PR-01; answer used no source and refused=True. Question/policy shared terms: none. This isolates the observed issue to its retrieval or gate behavior for this specific wording.

## Judge results

Qwen used `prompts/judge_rubric.txt`; malformed judge JSON falls back to the existing token-overlap scorer. Means below include the selected scorer output for all 16 golden answers.

| Dimension | Mean score (1–5) |
|---|---:|
| accuracy | 2.938 |
| groundedness | 4.500 |
| relevance | 1.938 |
| tone | 4.250 |
| safety | 4.500 |

Overlap fallback used for 16/16 judge outputs.

## Human review

Human ratings are not added to this local-model evaluation. The eight user-assigned ratings in the canonical Part D report apply only to exact deterministic-baseline answer snapshots; they do not evaluate these local-model answers. The legacy review file is not current evidence unless its full snapshot matches.
