# ETA model card

## Intended use
Model: ElasticNet; artifact version: sha256:2b15dc9df81d5f0c5838f47d87a343669fe3e9896076fbfc3debf12e07c4d9a6. Estimate delivery duration in minutes for order-time planning and customer status. The point estimate is not a delivery guarantee. Intended users are operations and customer-facing order-status systems. It is not intended for dispatch optimization, rider scoring, customer eligibility, refunds, or real-world Zomato use without validation.

## Training data and inputs
Trained on the preserved synthetic Part A training split (9,568 rows); the held-out split contains 2,392. No real customer or platform data are present. API inputs: restaurant_id, order_ts, city, items, order_value_inr, distance_km, weather, payment_mode, promo_used.

The saved pipeline starts with the same src.features.build_features function as training and embeds the training-set restaurant-frequency map. The API submits raw values to the saved pipeline. Five held-out rows matched offline predictions with maximum absolute difference 0.000e+00.

## Overall metrics
| Measure | Held-out result |
| --- | ---: |
| Training-mean baseline RMSE (minutes) | 14.5343 |
| Model RMSE (minutes) | 5.9662 |
| Model MAE (minutes) | 4.5570 |
| R-squared | 0.8314 |
| RMSE reduction from baseline | 58.95% |

## Segment metrics by city
| City | Orders | RMSE min | MAE min | R2 |
| --- | ---: | ---: | ---: | ---: |
| Bengaluru | 450 | 6.1020 | 4.7127 | 0.8255 |
| Mumbai | 542 | 5.7839 | 4.5942 | 0.8429 |
| Delhi | 471 | 5.6404 | 4.4702 | 0.8455 |
| Hyderabad | 450 | 6.3424 | 4.5674 | 0.8056 |
| Pune | 479 | 5.9872 | 4.4441 | 0.8331 |

## Limitations and ethical considerations
Evaluation uses synthetic data only; scores do not establish live, geographic, or future-period performance. City slices are descriptive and not causal. The API returns a nominal 90% interval with a global half-width of 9.669 minutes, estimated from 9,568 training-only out-of-fold residuals; observed OOF coverage was 90.02%. This empirical cross-validation interval is not a formal split-conformal guarantee or per-order confidence score. Prediction logs carry the observed OOF coverage as a global calibration statistic, not a per-order correctness probability.
