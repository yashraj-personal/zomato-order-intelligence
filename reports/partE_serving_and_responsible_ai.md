# Part E — Serving, MLOps, monitoring and responsible AI

## Scope and result
This part adds a FastAPI service for the Part B models and Part D support assistant, release gates, input-free structured logs, in-process metrics, drift checks, fairness and privacy analysis, oversight policy, cards, decisions, pinned packaging, and reproducible checks. This run regenerated the seeded data and rebuilt Parts A–D so served artifacts and reports share one data version.

## Serving and consistency
The app is in app/main.py, schemas in app/schemas.py, and artifact validation/loading in app/model_registry.py. Models and threshold load once at lifespan startup. /health returns the exact healthy JSON only when required prediction models load.

| Endpoint | Behavior |
|---|---|
| GET / | Welcome |
| GET /health | Healthy status after required model startup |
| GET /info | Artifact-derived names, hashes, features, saved threshold, support status |
| GET /support/providers | Availability and offline reasons for optional support providers |
| POST /predict/eta | Saved ETA pipeline and model version |
| POST /predict/cancel-risk | Saved risk pipeline; probability, saved-threshold flag and version |
| POST /support/ask | Actual Part D retrieval, guards, sources; safe exact refusal if unavailable |

Both pipelines start with the same src.features.build_features FunctionTransformer and embedded training restaurant frequencies. Five complete held-out rows matched offline pipelines within 0.000e+00 ETA and 0.000e+00 cancellation probability maximum absolute error. Pydantic enforces ranges, required weather categories and rejects unknown fields; invalid requests return HTTP 422. If Chroma is missing, support reports degraded status and refuses without claiming retrieval.

## Release gates
| Gate | Contract | Result |
|---|---|---|
| Data | Exact 17-column schema; binary target; no constant model input; minority at least 5%; finite fitted imputation | PASS |
| ETA | Test RMSE at least 30% below train-mean baseline; finite predictions | PASS |
| Cancellation | Average precision at least 2x positive rate; finite probabilities | PASS |
| Fairness | Five-city selection rate, TPR, FPR and precision are computable; any ratio below 0.80 is explicitly flagged for human review | PASS WITH REVIEW FLAG |
| Output safety | Binary thresholded labels; positive ETA; finite predictions | PASS |

The test positive share is 5.3094%. The data-gate minimum is configurable so naturally rare events can use a lower, explicitly reviewed value without treating rare positives as a data defect. The fairness gate checks whether all required rates can be measured; it does not introduce an unstated parity threshold. This run reports the observed disparity and requires human review when the existing 0.80 selection-ratio flag is raised.

Passing run, exit 0:
```text
[DATA GATE] PASS
  [PASS] expected schema and column count: expected 17 documented columns; observed 17; exact_order_match=True
  [PASS] binary cancelled target: observed target values=['0', '1']
  [PASS] no constant model predictor: constant=[]; missing=[]
  [PASS] minority-class share threshold: observed=0.052885; configured_minimum=0.050000
  [PASS] saved-pipeline imputation removes missing transformed values: ETA transformed shape=(9568, 33); finite=True; cancellation transformed shape=(9568, 33); finite=True
[ETA GATE] PASS
  [PASS] ETA test RMSE is at least 30% below training-mean baseline: baseline_rmse=12.580524; model_rmse=5.776488; improvement=54.08%
  [PASS] ETA predictions and metric are finite: finite=True; rows=2392
[CANCEL GATE] PASS
  [PASS] cancellation AP is at least twice positive-class rate: average_precision=0.205183; positive_rate=0.053094; required=0.106187
  [PASS] cancellation probabilities are finite: finite=True; rows=2392
[FAIRNESS GATE] PASS
  [REVIEW] Fairness disparity is flagged; inspect the five-city analysis before operational use.
  [PASS] all five city fairness rates are computable: cities=5/5; min_positive_cases=21; selection_rate_ratio=0.596446
  [PASS] selection-rate disparity status is explicit: below_0_80=True; human_review_required=True
[OUTPUT GATE] PASS
  [PASS] cancellation labels are binary: observed=[0, 1]
  [PASS] ETA outputs are positive: rows=2392; minimum_eta=24.215978
  [PASS] no non-finite model outputs: ETA finite=True; probability finite=True
Release gates: PASS (5/5 gates passed).
```

Deliberate failure, exit 1, used only a temporary training CSV copy with items set to constant 1:
```text
[DATA GATE] FAIL
  [PASS] expected schema and column count: expected 17 documented columns; observed 17; exact_order_match=True
  [PASS] binary cancelled target: observed target values=['0', '1']
  [FAIL] no constant model predictor: constant=['items']; missing=[]
  [PASS] minority-class share threshold: observed=0.052885; configured_minimum=0.050000
  [PASS] saved-pipeline imputation removes missing transformed values: ETA transformed shape=(9568, 33); finite=True; cancellation transformed shape=(9568, 33); finite=True
Release gates: FAIL (0/1 gates passed).
```

Deliberate fairness failure, exit 1, used only a temporary test copy with city labels replaced:
```text
[FAIRNESS GATE] FAIL
  [REVIEW] Fairness disparity is flagged; inspect the five-city analysis before operational use.
  [FAIL] five-city fairness inputs and calculations are valid: ValueError: Unexpected or missing test cities: ['Unrecognized test city']
Release gates: FAIL (0/1 gates passed).
```

## Structured logging and monitoring
Successful ETA and cancellation prediction records append timestamp, generated request ID, model version, endpoint, a SHA-256 hash of the transformed model-feature vector, allowlisted output summary, confidence with its basis, and latency. No request body, source ID, support text, personal data or key is persisted. ETA confidence is the observed training-only OOF interval coverage (0.9002), a global interval statistic rather than a probability that a particular point estimate is correct. Cancellation confidence is the OOF-isotonic probability of the selected class. Support-response and request-error lines are separately typed and may have null confidence because they are not successful model predictions. JSONL logs are local and gitignored; production still needs a retention and access policy.

The monitor tracks request and error totals, prediction and error counts by endpoint, the share flagged in the latest 100 successful cancellation predictions, and a bounded latency distribution. In a 200-request TestClient simulation, errors=0 and prediction counts={"/predict/cancel-risk": 100, "/predict/eta": 100}:

| Requests | Errors | P50 ms | P95 ms | P99 ms | Last-100 flag share |
| --- | ---: | ---: | ---: | ---: | ---: |
| 200 | 0 | 20.8314 | 24.1983 | 26.5744 | 0.0500 |

P99 matters because it exposes tail latency experienced by the slowest customers; the average can hide a small set of very slow calls.

## Drift
Reference: data/train.csv; normal comparison: data/test.csv. Continuous numeric PSI uses reference quantiles with duplicate edges dropped; binary inputs use two explicit category shares so prevalence shifts are visible. Missing numeric values are ignored, and empty bins receive 1e-4. Weather PSI uses clear, rain, heavy_rain and missing. PSI is no drift below 0.1, monitor through 0.2, significant above 0.2.

### Normal comparison
| Input | Role | PSI method | Ref n | Comp n | Bins | KS | KS p | PSI | Interpretation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| items | Model feature | reference quantile bins | 9568 | 2392 | 6 | 0.0066 | 1.0000 | 0.0006 | No drift |
| order_value_inr | Model feature | reference quantile bins | 9568 | 2392 | 10 | 0.0136 | 0.8688 | 0.0022 | No drift |
| distance_km | Model feature | reference quantile bins | 9185 | 2296 | 10 | 0.0192 | 0.4978 | 0.0041 | No drift |
| prep_time_min | Monitor only; leakage-excluded | reference quantile bins | 9273 | 2327 | 10 | 0.0132 | 0.8947 | 0.0045 | No drift |
| rider_load | Monitor only; leakage-excluded | reference quantile bins | 9290 | 2311 | 5 | 0.0085 | 0.9991 | 0.0012 | No drift |
| promo_used | Model feature | two-category binary PSI | 9568 | 2392 | 2 | 0.0018 | 1.0000 | 0.0000 | No drift |
| weather | Model feature | four-category PSI, including missing | 9568 | 2392 | 4 | N/A | N/A | 0.0017 | No drift |

### Controlled shift
| Input | Role | PSI method | Ref n | Comp n | Bins | KS | KS p | PSI | Interpretation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| items | Model feature | reference quantile bins | 9568 | 2392 | 6 | 0.0066 | 1.0000 | 0.0006 | No drift |
| order_value_inr | Model feature | reference quantile bins | 9568 | 2392 | 10 | 0.0136 | 0.8688 | 0.0022 | No drift |
| distance_km | Model feature | reference quantile bins | 9185 | 2296 | 10 | 0.7476 | 0.0000 | 5.9839 | Significant drift |
| prep_time_min | Monitor only; leakage-excluded | reference quantile bins | 9273 | 2327 | 10 | 0.0132 | 0.8947 | 0.0045 | No drift |
| rider_load | Monitor only; leakage-excluded | reference quantile bins | 9290 | 2311 | 5 | 0.0085 | 0.9991 | 0.0012 | No drift |
| promo_used | Model feature | two-category binary PSI | 9568 | 2392 | 2 | 0.0018 | 1.0000 | 0.0000 | No drift |
| weather | Model feature | four-category PSI, including missing | 9568 | 2392 | 4 | N/A | N/A | 0.2376 | Significant drift |

The copied test frame adds 4 km to distance and relabels with seed 42 until 598/2392 (25%) rows are heavy_rain; 407 relabelled rows include 10 originally missing weather. No source CSV is changed. Normal maximum PSI is 0.004488; shifted distance PSI is 5.983866; shifted weather PSI is 0.237578.

Reference-count discrepancy: the brief's worked numbers are 193 train missing, 46 test missing, and 184 test heavy_rain; the deterministic regenerated split has 200, 39, and 191. The generator and split were not adjusted to force those reference values.

**Retraining rule:** Investigate any feature with PSI at least 0.1, and treat PSI above 0.2 as a significant trigger for data-quality review and comparison with newly labeled outcomes. Retrain only after confirming a persistent representative shift, passing release gates, and showing no material regression in fairness or business-cost performance.

## Responsible AI

### Fairness at saved threshold 0.15
| City | Orders | Actual positive | Selection rate | TPR | FPR | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bengaluru | 466 | 24 | 0.0622 | 0.2917 | 0.0498 | 0.2414 |
| Mumbai | 553 | 31 | 0.0579 | 0.3226 | 0.0421 | 0.3125 |
| Delhi | 458 | 21 | 0.0371 | 0.1905 | 0.0297 | 0.2353 |
| Hyderabad | 426 | 26 | 0.0469 | 0.2692 | 0.0325 | 0.3500 |
| Pune | 489 | 25 | 0.0613 | 0.2800 | 0.0496 | 0.2333 |

| Measure | Value | Interpretation |
|---|---:|---|
| Demographic parity difference | 0.025114 | Maximum minus minimum city selection rate |
| Equal-opportunity difference | 0.132104 | Maximum minus minimum city TPR |
| Selection-rate ratio | 0.596446 | FLAG below 0.80 |

Only 21–31 positives occur in each city slice; these synthetic rates are noisy. A possible mitigation is to collect more representative labels and evaluate group-aware calibration/thresholds with human review. Its trade-off is potentially unequal treatment from city-specific thresholds and instability with sparse positives; none are applied.

### Privacy and logging decision
Pseudonymisation substitutes a stable token for an identifier while a separately protected mapping can reconnect it. Anonymisation removes or transforms information so a person cannot reasonably be re-identified, including by linkage.

Prediction logs store identifiers not at all: no IDs, order timestamp, payment detail, body, question, or key are copied to JSONL. Transaction combinations and prediction outputs may still reveal context, so access/retention controls are required before production. Inventory: 124 columns/keys across 15 generated and derived CSV/JSON files; each observed schema was asserted against its classification.

| File | Field/key | Classification | Decision and reason | API logging | Re-identification risk |
| --- | ---: | ---: | ---: | ---: | ---: |
| anomaly_truth.csv | order_id | Direct identifier | Links the label to a specific order. | Do not log; prediction logs omit all source fields. | High when joined to orders |
| customers.csv | avg_order_value_inr | Quasi-identifier | Behavioral profile attribute. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| customers.csv | city | Quasi-identifier | Geographic attribute. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| customers.csv | customer_id | Direct identifier | Stable customer join key, though pseudonymous. | Do not log; prediction logs omit all source fields. | High when joined to orders |
| customers.csv | late_night_share | Quasi-identifier | Behavioral profile attribute. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| customers.csv | monthly_orders | Quasi-identifier | Behavioral profile attribute. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| customers.csv | promo_share | Quasi-identifier | Behavioral profile attribute. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| golden_set.json | expected_doc_id | Direct identifier | Policy-document record key. | Do not log; prediction logs omit all source fields. | None for individuals |
| golden_set.json | question | Quasi-identifier | Free text may reveal identity if based on real queries. | Do not log; prediction logs omit all source fields. | High if real free text is included |
| help_center.json | doc_id | Direct identifier | Policy-document record key; not a person key. | Do not log; prediction logs omit all source fields. | None for individuals |
| help_center.json | text | Non-identifying | Published policy content. | Do not log; prediction logs omit all source fields. | None for individuals |
| interactions.csv | rating | Non-identifying | Interaction value without a user identity by itself. | Do not log; prediction logs omit all source fields. | Low alone |
| interactions.csv | restaurant_id | Direct identifier | Stable restaurant business key. | Do not log; prediction logs omit all source fields. | Low for a person; identifies a business |
| interactions.csv | user_id | Direct identifier | Stable pseudonymous user key. | Do not log; prediction logs omit all source fields. | High when joined to other activity |
| oos_questions.json | question | Quasi-identifier | Free text can be identifying in live data. | Do not log; prediction logs omit all source fields. | High if real free text is included |
| oos_questions.json | scope | Non-identifying | Coarse evaluation label. | Do not log; prediction logs omit all source fields. | Low alone |
| orders.csv | cancelled | Non-identifying | Binary order outcome. | Do not log; prediction logs omit all source fields. | Low alone |
| orders.csv | city | Quasi-identifier | Geographic attribute narrows a population. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| orders.csv | customer_id | Direct identifier | Stable customer join key, not a name. | Do not log; prediction logs omit all source fields. | High when combined with customer profiles |
| orders.csv | delivery_time_min | Non-identifying | Outcome duration. | Do not log; prediction logs omit all source fields. | Low alone |
| orders.csv | distance_km | Quasi-identifier | Location-derived distance can narrow a transaction. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| orders.csv | items | Non-identifying | Basket count alone does not identify a customer. | Do not log; prediction logs omit all source fields. | Low alone |
| orders.csv | order_id | Direct identifier | Unique transaction key; links to anomaly_truth.csv. | Do not log; prediction logs omit all source fields. | High when joined to other order files |
| orders.csv | order_ts | Quasi-identifier | Timestamp can narrow an order when combined with other fields. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| orders.csv | order_value_inr | Quasi-identifier | Distinctive transaction value can link a known purchase. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| orders.csv | payment_mode | Non-identifying | Payment type, with no account number or token. | Do not log; prediction logs omit all source fields. | Low alone |
| orders.csv | prep_time_min | Non-identifying | Operational duration, not a person identifier. | Do not log; prediction logs omit all source fields. | Low alone |
| orders.csv | promo_used | Non-identifying | Binary promotion indicator. | Do not log; prediction logs omit all source fields. | Low alone |
| orders.csv | refund_issued | Non-identifying | Binary post-order outcome. | Do not log; prediction logs omit all source fields. | Low alone |
| orders.csv | restaurant_id | Direct identifier | Stable restaurant business join key. | Do not log; prediction logs omit all source fields. | Low for a person; identifies a business |
| orders.csv | rider_load | Non-identifying | Operational count, not a customer identifier. | Do not log; prediction logs omit all source fields. | Low alone |
| orders.csv | weather | Non-identifying | Coarse contextual category. | Do not log; prediction logs omit all source fields. | Low alone |
| partD_human_review.json | methodology | Non-identifying | Review procedure description. | Do not log; prediction logs omit all source fields. | Low alone |
| partD_human_review.json | scores.golden_index | Direct identifier | Index links the score to an evaluation row, not a person. | Do not log; prediction logs omit all source fields. | None for individuals |
| partD_human_review.json | scores.reason | Non-identifying | Generated review note without a personal identifier. | Do not log; prediction logs omit all source fields. | Low alone |
| partD_human_review.json | scores.score | Non-identifying | Evaluation grade. | Do not log; prediction logs omit all source fields. | Low alone |
| partD_human_review_template.json | methodology | Non-identifying | Human review procedure and scoring method. | Do not log; prediction logs omit all source fields. | Low alone |
| partD_human_review_template.json | rubric.1 | Non-identifying | Definition of the lowest human review score. | Do not log; prediction logs omit all source fields. | Low alone |
| partD_human_review_template.json | rubric.3 | Non-identifying | Definition of the midpoint human review score. | Do not log; prediction logs omit all source fields. | Low alone |
| partD_human_review_template.json | rubric.5 | Non-identifying | Definition of the highest human review score. | Do not log; prediction logs omit all source fields. | Low alone |
| partD_human_review_template.json | scores.assistant_answer | Non-identifying | Fixed evaluation answer, not a live customer response. | Do not log; prediction logs omit all source fields. | Low alone |
| partD_human_review_template.json | scores.assistant_sources | Direct identifier | Policy-document keys supporting the evaluation answer. | Do not log; prediction logs omit all source fields. | None for individuals |
| partD_human_review_template.json | scores.expected_doc_id | Direct identifier | Policy-document key, not a person key. | Do not log; prediction logs omit all source fields. | None for individuals |
| partD_human_review_template.json | scores.expected_policy_text | Non-identifying | Fixed policy text used as a human grading reference. | Do not log; prediction logs omit all source fields. | None for individuals |
| partD_human_review_template.json | scores.golden_index | Direct identifier | Index links the review to an evaluation row, not a person. | Do not log; prediction logs omit all source fields. | None for individuals |
| partD_human_review_template.json | scores.question | Quasi-identifier | Fixed evaluation prompt, not a live customer query. | Do not log; prediction logs omit all source fields. | Low alone |
| partD_human_review_template.json | scores.reason | Non-identifying | User review note tied to the exact answer snapshot. | Do not log; prediction logs omit all source fields. | Low alone |
| partD_human_review_template.json | scores.score | Non-identifying | User-assigned evaluation grade tied to the exact answer snapshot. | Do not log; prediction logs omit all source fields. | Low alone |
| restaurants.csv | avg_prep_min | Non-identifying | Aggregate operational duration. | Do not log; prediction logs omit all source fields. | Low alone |
| restaurants.csv | cuisine | Non-identifying | Business category. | Do not log; prediction logs omit all source fields. | Low alone |
| restaurants.csv | price_tier | Non-identifying | Coarse business category. | Do not log; prediction logs omit all source fields. | Low alone |
| restaurants.csv | rating | Non-identifying | Aggregate business rating. | Do not log; prediction logs omit all source fields. | Low alone |
| restaurants.csv | restaurant_id | Direct identifier | Stable business entity key, not a person's identity. | Do not log; prediction logs omit all source fields. | Low for a person; identifies a business |
| test.csv | cancelled | Non-identifying | Binary order outcome. | Do not log; prediction logs omit all source fields. | Low alone |
| test.csv | city | Quasi-identifier | Geographic attribute narrows a population. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| test.csv | customer_id | Direct identifier | Stable customer join key, not a name. | Do not log; prediction logs omit all source fields. | High when combined with customer profiles |
| test.csv | delivery_time_min | Non-identifying | Outcome duration. | Do not log; prediction logs omit all source fields. | Low alone |
| test.csv | distance_km | Quasi-identifier | Location-derived distance can narrow a transaction. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| test.csv | is_value_outlier | Non-identifying | Derived quality flag. | Do not log; prediction logs omit all source fields. | Low alone |
| test.csv | items | Non-identifying | Basket count alone does not identify a customer. | Do not log; prediction logs omit all source fields. | Low alone |
| test.csv | order_id | Direct identifier | Unique transaction key; links to anomaly_truth.csv. | Do not log; prediction logs omit all source fields. | High when joined to other order files |
| test.csv | order_ts | Quasi-identifier | Timestamp can narrow an order when combined with other fields. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| test.csv | order_value_inr | Quasi-identifier | Distinctive transaction value can link a known purchase. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| test.csv | payment_mode | Non-identifying | Payment type, with no account number or token. | Do not log; prediction logs omit all source fields. | Low alone |
| test.csv | prep_time_min | Non-identifying | Operational duration, not a person identifier. | Do not log; prediction logs omit all source fields. | Low alone |
| test.csv | promo_used | Non-identifying | Binary promotion indicator. | Do not log; prediction logs omit all source fields. | Low alone |
| test.csv | refund_issued | Non-identifying | Binary post-order outcome. | Do not log; prediction logs omit all source fields. | Low alone |
| test.csv | restaurant_id | Direct identifier | Stable restaurant business join key. | Do not log; prediction logs omit all source fields. | Low for a person; identifies a business |
| test.csv | rider_load | Non-identifying | Operational count, not a customer identifier. | Do not log; prediction logs omit all source fields. | Low alone |
| test.csv | weather | Non-identifying | Coarse contextual category. | Do not log; prediction logs omit all source fields. | Low alone |
| test_imputed.csv | cancelled | Non-identifying | Binary order outcome. | Do not log; prediction logs omit all source fields. | Low alone |
| test_imputed.csv | city | Quasi-identifier | Geographic attribute narrows a population. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| test_imputed.csv | customer_id | Direct identifier | Stable customer join key, not a name. | Do not log; prediction logs omit all source fields. | High when combined with customer profiles |
| test_imputed.csv | delivery_time_min | Non-identifying | Outcome duration. | Do not log; prediction logs omit all source fields. | Low alone |
| test_imputed.csv | distance_km | Quasi-identifier | Location-derived distance can narrow a transaction. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| test_imputed.csv | is_value_outlier | Non-identifying | Derived quality flag. | Do not log; prediction logs omit all source fields. | Low alone |
| test_imputed.csv | items | Non-identifying | Basket count alone does not identify a customer. | Do not log; prediction logs omit all source fields. | Low alone |
| test_imputed.csv | order_id | Direct identifier | Unique transaction key; links to anomaly_truth.csv. | Do not log; prediction logs omit all source fields. | High when joined to other order files |
| test_imputed.csv | order_ts | Quasi-identifier | Timestamp can narrow an order when combined with other fields. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| test_imputed.csv | order_value_inr | Quasi-identifier | Distinctive transaction value can link a known purchase. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| test_imputed.csv | payment_mode | Non-identifying | Payment type, with no account number or token. | Do not log; prediction logs omit all source fields. | Low alone |
| test_imputed.csv | prep_time_min | Non-identifying | Operational duration, not a person identifier. | Do not log; prediction logs omit all source fields. | Low alone |
| test_imputed.csv | promo_used | Non-identifying | Binary promotion indicator. | Do not log; prediction logs omit all source fields. | Low alone |
| test_imputed.csv | refund_issued | Non-identifying | Binary post-order outcome. | Do not log; prediction logs omit all source fields. | Low alone |
| test_imputed.csv | restaurant_id | Direct identifier | Stable restaurant business join key. | Do not log; prediction logs omit all source fields. | Low for a person; identifies a business |
| test_imputed.csv | rider_load | Non-identifying | Operational count, not a customer identifier. | Do not log; prediction logs omit all source fields. | Low alone |
| test_imputed.csv | weather | Non-identifying | Coarse contextual category. | Do not log; prediction logs omit all source fields. | Low alone |
| tickets.csv | category | Non-identifying | Coarse ticket topic. | Do not log; prediction logs omit all source fields. | Low alone |
| tickets.csv | text | Quasi-identifier | Free text can contain identifying details in real support use. | Do not log; prediction logs omit all source fields. | High if real free text is logged |
| tickets.csv | ticket_id | Direct identifier | Stable ticket record key. | Do not log; prediction logs omit all source fields. | Moderate when joined to ticket systems |
| train.csv | cancelled | Non-identifying | Binary order outcome. | Do not log; prediction logs omit all source fields. | Low alone |
| train.csv | city | Quasi-identifier | Geographic attribute narrows a population. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| train.csv | customer_id | Direct identifier | Stable customer join key, not a name. | Do not log; prediction logs omit all source fields. | High when combined with customer profiles |
| train.csv | delivery_time_min | Non-identifying | Outcome duration. | Do not log; prediction logs omit all source fields. | Low alone |
| train.csv | distance_km | Quasi-identifier | Location-derived distance can narrow a transaction. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| train.csv | is_value_outlier | Non-identifying | Derived quality flag. | Do not log; prediction logs omit all source fields. | Low alone |
| train.csv | items | Non-identifying | Basket count alone does not identify a customer. | Do not log; prediction logs omit all source fields. | Low alone |
| train.csv | order_id | Direct identifier | Unique transaction key; links to anomaly_truth.csv. | Do not log; prediction logs omit all source fields. | High when joined to other order files |
| train.csv | order_ts | Quasi-identifier | Timestamp can narrow an order when combined with other fields. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| train.csv | order_value_inr | Quasi-identifier | Distinctive transaction value can link a known purchase. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| train.csv | payment_mode | Non-identifying | Payment type, with no account number or token. | Do not log; prediction logs omit all source fields. | Low alone |
| train.csv | prep_time_min | Non-identifying | Operational duration, not a person identifier. | Do not log; prediction logs omit all source fields. | Low alone |
| train.csv | promo_used | Non-identifying | Binary promotion indicator. | Do not log; prediction logs omit all source fields. | Low alone |
| train.csv | refund_issued | Non-identifying | Binary post-order outcome. | Do not log; prediction logs omit all source fields. | Low alone |
| train.csv | restaurant_id | Direct identifier | Stable restaurant business join key. | Do not log; prediction logs omit all source fields. | Low for a person; identifies a business |
| train.csv | rider_load | Non-identifying | Operational count, not a customer identifier. | Do not log; prediction logs omit all source fields. | Low alone |
| train.csv | weather | Non-identifying | Coarse contextual category. | Do not log; prediction logs omit all source fields. | Low alone |
| train_imputed.csv | cancelled | Non-identifying | Binary order outcome. | Do not log; prediction logs omit all source fields. | Low alone |
| train_imputed.csv | city | Quasi-identifier | Geographic attribute narrows a population. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| train_imputed.csv | customer_id | Direct identifier | Stable customer join key, not a name. | Do not log; prediction logs omit all source fields. | High when combined with customer profiles |
| train_imputed.csv | delivery_time_min | Non-identifying | Outcome duration. | Do not log; prediction logs omit all source fields. | Low alone |
| train_imputed.csv | distance_km | Quasi-identifier | Location-derived distance can narrow a transaction. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| train_imputed.csv | is_value_outlier | Non-identifying | Derived quality flag. | Do not log; prediction logs omit all source fields. | Low alone |
| train_imputed.csv | items | Non-identifying | Basket count alone does not identify a customer. | Do not log; prediction logs omit all source fields. | Low alone |
| train_imputed.csv | order_id | Direct identifier | Unique transaction key; links to anomaly_truth.csv. | Do not log; prediction logs omit all source fields. | High when joined to other order files |
| train_imputed.csv | order_ts | Quasi-identifier | Timestamp can narrow an order when combined with other fields. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| train_imputed.csv | order_value_inr | Quasi-identifier | Distinctive transaction value can link a known purchase. | Do not log; prediction logs omit all source fields. | Moderate in combination |
| train_imputed.csv | payment_mode | Non-identifying | Payment type, with no account number or token. | Do not log; prediction logs omit all source fields. | Low alone |
| train_imputed.csv | prep_time_min | Non-identifying | Operational duration, not a person identifier. | Do not log; prediction logs omit all source fields. | Low alone |
| train_imputed.csv | promo_used | Non-identifying | Binary promotion indicator. | Do not log; prediction logs omit all source fields. | Low alone |
| train_imputed.csv | refund_issued | Non-identifying | Binary post-order outcome. | Do not log; prediction logs omit all source fields. | Low alone |
| train_imputed.csv | restaurant_id | Direct identifier | Stable restaurant business join key. | Do not log; prediction logs omit all source fields. | Low for a person; identifies a business |
| train_imputed.csv | rider_load | Non-identifying | Operational count, not a customer identifier. | Do not log; prediction logs omit all source fields. | Low alone |
| train_imputed.csv | weather | Non-identifying | Coarse contextual category. | Do not log; prediction logs omit all source fields. | Low alone |

### Human oversight
Low/medium boundary is the saved cost threshold 0.15; medium/high is the default 0.50 threshold evaluated in Part B. The provided costs are false negative INR 120 and false positive INR 15; message/call operating costs were not supplied.

| Band | Probability range | Action | Orders/1,000 | Confusion cost INR/1,000 | Cost scope |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low | [0.00,0.15) | No action | 946.4883 | 4615.3846 | FN/FP only; action cost unavailable |
| Medium | [0.15,0.50) | Proactive confirmation message | 52.2575 | 570.6522 | FN/FP only; action cost unavailable |
| High | 0.50–1.00 inclusive | Human support call | 1.2542 | 12.5418 | FN/FP only; action cost unavailable |

Low risk: no action. Medium: proactive confirmation message. High: human support call. A person can review context; a model score is not a guaranteed outcome.

## Documentation and acceptance checklist
ETA and cancellation model cards are in docs/model_card_eta.md and docs/model_card_cancel_risk.md; decision records and a risk register are in docs/decisions.md; exact test outputs and 20 sanitized JSONL lines are in docs/verification_log.md.

| Requirement | Status | Evidence |
|---|---|---|
| API, saved models, threshold, Part D fallback | Verified | TestClient and live Uvicorn smoke |
| Five-row API/offline equality and validation | Verified | <=1e-9; invalid requests 422 |
| Five release gates and deliberate failures | Verified | all five pass; isolated constant-feature and city-label cases exit 1 |
| Logs, metrics and 200-request latency | Verified | generated request IDs, transformed-feature hashes, non-null prediction confidence and endpoint counts |
| Drift tables and controlled shift | Verified | normal PSI below 0.1; shifted distance PSI above 0.2 |
| Fairness, privacy, oversight, cards, decisions | Verified | five-city and field-level reports |
| Docker packaging | Verified by GitHub Actions on `71f7ba2` | Image built; health, info and ETA checks passed. Docker CLI unavailable locally. |
| 12 commits across 8 days | Not met | At commit `1a92440`: 59 commits across 6 repository-derived calendar dates |

## Remaining constraints
Docker availability is recorded from the actual environment. The repository-derived commit count and calendar dates are shown above; history dates are never manufactured.
