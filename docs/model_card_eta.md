# ETA model card

## Intended use
Model: Lasso; artifact version: sha256:7b227330e65d3a314f967e14d8c2e728c152b6bf57f73b2b7581485b3caf2445. Estimate delivery duration in minutes for order-time planning and customer status. The point estimate is not a delivery guarantee. Intended users are operations and customer-facing order-status systems. It is not intended for dispatch optimization, rider scoring, customer eligibility, refunds, or real-world Zomato use without validation.

## Training data and inputs
Trained on the preserved synthetic Part A training split (9,568 rows); the held-out split contains 2,392. No real customer or platform data are present. API inputs: restaurant_id, order_ts, city, items, order_value_inr, distance_km, weather, payment_mode, promo_used.

The saved pipeline starts with the same src.features.build_features function as training and embeds the training-set restaurant-frequency map. The API submits raw values to the saved pipeline. Five held-out rows matched offline predictions with maximum absolute difference 0.000e+00.

## Overall metrics
| Measure | Held-out result |
| --- | ---: |
| Training-mean baseline RMSE (minutes) | 12.5805 |
| Model RMSE (minutes) | 5.7765 |
| Model MAE (minutes) | 4.5016 |
| R-squared | 0.7891 |
| RMSE reduction from baseline | 54.08% |

## Segment metrics by city
| City | Orders | RMSE min | MAE min | R2 |
| --- | ---: | ---: | ---: | ---: |
| Bengaluru | 466 | 6.0049 | 4.6164 | 0.7751 |
| Mumbai | 553 | 5.8454 | 4.5883 | 0.7868 |
| Delhi | 458 | 5.7773 | 4.5369 | 0.7842 |
| Hyderabad | 426 | 5.4608 | 4.1865 | 0.8001 |
| Pune | 489 | 5.7428 | 4.5358 | 0.7993 |

## Limitations and ethical considerations
Evaluation uses synthetic data only; scores do not establish live, geographic, or future-period performance. City slices are descriptive and not causal. The API returns a nominal 90% interval with a global half-width of 9.224 minutes, estimated from 9,568 training-only out-of-fold residuals; observed OOF coverage was 90.02%. This empirical cross-validation interval is not a formal split-conformal guarantee or per-order confidence score. Prediction logs carry the observed OOF coverage as a global calibration statistic, not a per-order correctness probability.
