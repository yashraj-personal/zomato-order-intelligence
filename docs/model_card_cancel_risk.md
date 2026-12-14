# Cancellation-risk model card

## Intended use
Model: LogisticRegression; artifact version: sha256:fa1fcfa100d58b386ea33ad8e486c4416ee87e923dc49ca9e9e214182bda0fdf. Estimate order-cancellation risk and apply the saved threshold to prioritize supportive interventions. A flag is not a claim that a customer will cancel. Intended users are operations staff. It must not deny service, restrict payment, punish customers, or decide refunds.

## Training data and inputs
Trained and evaluated on the preserved synthetic Part A split (9,568 train; 2,392 test). Test positive rate is 6.56%. Serving threshold is 0.11, loaded from models/cancel_threshold.json; the convention is probability greater than or equal to threshold. Inputs: restaurant_id, order_ts, city, items, order_value_inr, distance_km, weather, payment_mode, promo_used.

The saved pipeline embeds the same training-time build_features function and restaurant-frequency map as offline training. Five held-out rows matched offline probabilities with maximum absolute difference 0.000e+00.

## Overall metrics
| Measure | Held-out result |
| --- | ---: |
| Average precision (PR-AUC) | 0.2174 |
| Positive-class rate | 0.0656 |
| Precision at saved threshold | 0.1835 |
| Recall at saved threshold | 0.4395 |
| F1 at saved threshold | 0.2589 |
| Confusion matrix TN, FP; FN, TP | [[1928, 307], [88, 69]] |
| Assigned confusion cost (INR/1,000) | 6339.8829 |

## Segment metrics at saved threshold
| City | Orders | Positives | PR-AUC | Selection | TPR | FPR | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bengaluru | 450 | 34 | 0.2561 | 0.1533 | 0.4118 | 0.1322 | 0.2029 |
| Mumbai | 542 | 45 | 0.2197 | 0.1863 | 0.4889 | 0.1590 | 0.2178 |
| Delhi | 471 | 21 | 0.2525 | 0.1316 | 0.4762 | 0.1156 | 0.1613 |
| Hyderabad | 450 | 21 | 0.2933 | 0.1467 | 0.4286 | 0.1329 | 0.1364 |
| Pune | 479 | 36 | 0.2193 | 0.1628 | 0.3889 | 0.1445 | 0.1795 |

## Validation-based probability calibration
The endpoint applies an isotonic map fitted to 9,568 five-fold out-of-fold training probabilities. The test split was not used to fit the map. Cross-fitted Brier score was 0.055878 versus 0.055761 raw; cross-fitted expected calibration error was 0.003868 versus 0.002250 raw. Calibration describes the synthetic training distribution and needs review on representative future labels.

## Fairness assessment
Demographic parity difference is 0.0547; equal-opportunity difference is 0.1000; minimum/maximum selection-rate ratio is 0.7064, flagged below 0.80. There are only 21–45 positive test cases per city, so estimates are noisy and not stable population findings.

## Limitations and ethical considerations

A proposed mitigation is to gather a larger representative set of labeled outcomes and test group-aware calibration or thresholds with human review. Different city thresholds could narrow measured gaps but may treat similar orders differently and remain unstable with sparse positives; no threshold adjustment is made here. The data are synthetic; risk flags must lead only to proportionate supportive action with a human available for high-risk cases.
