# Cancellation-risk model card

## Intended use
Model: LogisticRegression; artifact version: sha256:d9dd88bbcee96df9cbc2f587322b65a15328bc15fdaf7c0fb726f81f2fac3eda. Estimate order-cancellation risk and apply the saved threshold to prioritize supportive interventions. A flag is not a claim that a customer will cancel. Intended users are operations staff. It must not deny service, restrict payment, punish customers, or decide refunds.

## Training data and inputs
Trained and evaluated on the preserved synthetic Part A split (9,568 train; 2,392 test). Test positive rate is 5.31%. Serving threshold is 0.15, loaded from models/cancel_threshold.json; the convention is probability greater than or equal to threshold. Inputs: restaurant_id, order_ts, city, items, order_value_inr, distance_km, weather, payment_mode, promo_used.

The saved pipeline embeds the same training-time build_features function and restaurant-frequency map as offline training. Five held-out rows matched offline probabilities with maximum absolute difference 0.000e+00.

## Overall metrics
| Measure | Held-out result |
| --- | ---: |
| Average precision (PR-AUC) | 0.2052 |
| Positive-class rate | 0.0531 |
| Precision at saved threshold | 0.2734 |
| Recall at saved threshold | 0.2756 |
| F1 at saved threshold | 0.2745 |
| Confusion matrix TN, FP; FN, TP | [[2172, 93], [92, 35]] |
| Assigned confusion cost (INR/1,000) | 5198.5786 |

## Segment metrics at saved threshold
| City | Orders | Positives | PR-AUC | Selection | TPR | FPR | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bengaluru | 466 | 24 | 0.2115 | 0.0622 | 0.2917 | 0.0498 | 0.2414 |
| Mumbai | 553 | 31 | 0.2080 | 0.0579 | 0.3226 | 0.0421 | 0.3125 |
| Delhi | 458 | 21 | 0.1592 | 0.0371 | 0.1905 | 0.0297 | 0.2353 |
| Hyderabad | 426 | 26 | 0.3104 | 0.0469 | 0.2692 | 0.0325 | 0.3500 |
| Pune | 489 | 25 | 0.2572 | 0.0613 | 0.2800 | 0.0496 | 0.2333 |

## Validation-based probability calibration
The endpoint applies an isotonic map fitted to 9,568 five-fold out-of-fold training probabilities. The test split was not used to fit the map. Cross-fitted Brier score was 0.047557 versus 0.047380 raw; cross-fitted expected calibration error was 0.003650 versus 0.003003 raw. Calibration describes the synthetic training distribution and needs review on representative future labels.

## Fairness assessment
Demographic parity difference is 0.0251; equal-opportunity difference is 0.1321; minimum/maximum selection-rate ratio is 0.5964, flagged below 0.80. There are only 21–31 positive test cases per city, so estimates are noisy and not stable population findings.

## Limitations and ethical considerations

A proposed mitigation is to gather a larger representative set of labeled outcomes and test group-aware calibration or thresholds with human review. Different city thresholds could narrow measured gaps but may treat similar orders differently and remain unstable with sparse positives; no threshold adjustment is made here. The data are synthetic; risk flags must lead only to proportionate supportive action with a human available for high-risk cases.
