# Part B Stage 2 — Cancellation-risk classification

## Framing and imbalance

The positive class is `cancelled = 1`. The preserved Part A split has training counts of 9,062 not-cancelled and 506 cancelled orders; test counts are 2,265 and 127. A `DummyClassifier(strategy='most_frequent')` that never flags a cancellation has test accuracy 0.94691. The no-skill precision-recall AUC equals the positive rate; measured test prevalence and AP are 0.053094 and 0.053094. Accuracy is misleading because the majority class dominates and an always-negative model can appear strong while missing every cancellation. ROC-AUC averages ranking performance over false-positive rates that can obscure the low-positive-class precision burden; precision-recall AUC focuses on the positive class and the precision/recall trade-off operations must manage.

The same leak-free features and training-only preprocessing from Stage 1 are used. Five stratified folds (`shuffle=True`, `random_state=42`) were materialized once and reused for all five candidate approaches. Cross-validation model choice uses mean average precision (PR-AUC), not test performance. Numeric values are imputed/scaled and categorical values imputed/one-hot encoded inside each pipeline. Logistic regression uses `drop='first'`; tree estimators retain full one-hot encoding.

### Leakage audit

The deliberately leaky diagnostic Logistic Regression used `refund_issued` and `delivery_time_min` and achieved test ROC-AUC 0.996916. These post-order outcomes are unavailable when cancellation risk is predicted at order time. The leaky result was not used for selection or valid predictions.

| orders.csv column | decision and reason |
| --- | --- |
| order_id | Row identifier; it has no prediction-time meaning. |
| customer_id | Direct customer identifier; excluded to avoid memorizing identities. |
| restaurant_id | Raw identifier excluded; it is used only for the training frequency map and restaurant metadata join. |
| order_ts | Raw timestamp excluded; only hour and cyclical/peak-hour features are retained. |
| prep_time_min | Excluded: this is realized preparation time, unavailable when the initial ETA is shown. |
| rider_load | Excluded: the assigned rider's live load is not guaranteed at initial order confirmation. |
| delivery_time_min | Unavailable realized duration at order placement; used only in the deliberately leaky diagnostic. |
| cancelled | Stage 2 target; never an input. |
| refund_issued | Post-outcome; used only in the deliberately leaky diagnostic. |

### Five-approach stratified cross-validation

SMOTE is an `imblearn.pipeline.Pipeline` step after fold-fitted preprocessing. Thus SMOTE runs only on each training fold; validation folds and test rows are never oversampled. XGBoost uses `scale_pos_weight = negatives / positives = 17.909091` from training labels.

| approach | mean_precision | mean_recall | mean_f1 | mean_pr_auc | mean_roc_auc | std_pr_auc |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression (default) | 0.46667 | 0.00988 | 0.01913 | 0.17769 | 0.72844 | 0.04613 |
| Logistic Regression (class weighted) | 0.11049 | 0.65230 | 0.18892 | 0.16971 | 0.72583 | 0.04112 |
| Logistic Regression + SMOTE | 0.10970 | 0.64044 | 0.18728 | 0.16566 | 0.72028 | 0.04837 |
| XGBoost (scale_pos_weight) | 0.12317 | 0.54947 | 0.20120 | 0.14618 | 0.70627 | 0.02875 |
| Random Forest (class weighted) | 0.16564 | 0.10478 | 0.12772 | 0.12907 | 0.68421 | 0.01598 |

Selected by mean five-fold PR-AUC: **Logistic Regression (default)** (0.17769). The runner-up mean is 0.16971; the difference is 0.00798. The selected model's fold standard deviation is 0.04613; the top two means are a near-tie under the one-standard-deviation rule, but the higher mean remains selected.

### Logistic Regression at the default 0.50 threshold

Precision, recall, and F1 were independently recalculated from confusion-matrix counts and asserted equal to the library values in code.

| model | confusion_matrix | precision | recall | f1 | manual_precision | manual_recall | manual_f1 | pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression (default) | [[2263, 2], [126, 1]] | 0.33333 | 0.00787 | 0.01538 | 0.33333 | 0.00787 | 0.01538 | 0.20518 |
| Logistic Regression (class weighted) | [[1642, 623], [45, 82]] | 0.11631 | 0.64567 | 0.19712 | 0.11631 | 0.64567 | 0.19712 | 0.20885 |

For five test orders, the predicted class is the thresholded action while the probability is estimated cancellation risk; they are distinct outputs.

| order_id | predicted_class_at_0.5 | predicted_probability |
| --- | --- | --- |
| 101597 | 0.00000 | 0.02601 |
| 109750 | 0.00000 | 0.04420 |
| 106762 | 0.00000 | 0.02060 |
| 111220 | 0.00000 | 0.01924 |
| 108834 | 0.00000 | 0.05591 |

### Decision tree and pruning

The unrestricted Gini tree's root impurity is 0.100175665680; the hand calculation `1 - sum(p_class**2)` is 0.100175665680. The absolute difference is 1.11e-16; the <=1e-9 assertion passed.

| tree | train_pr_auc | test_pr_auc | train_minus_test_gap | max_depth | min_samples_leaf |
| --- | --- | --- | --- | --- | --- |
| unrestricted | 1.00000 | 0.07123 | 0.92877 | unrestricted | 1.00000 |
| pruned | 0.16240 | 0.12250 | 0.03991 | 4 | 40.00000 |

The pruned tree uses `max_depth=4`, `min_samples_leaf=40`. Its text rules (maximum displayed depth 4) are:

    |--- numeric__items_x_distance <= 0.30
    |   |--- categorical__payment_mode_cod <= 0.50
    |   |   |--- categorical__weather_heavy_rain <= 0.50
    |   |   |   |--- numeric__log_order_value <= 0.94
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.9799, 1=0.0201)
    |   |   |   |--- numeric__log_order_value >  0.94
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.9496, 1=0.0504)
    |   |   |--- categorical__weather_heavy_rain >  0.50
    |   |   |   |--- numeric__log_order_value <= 0.26
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.9622, 1=0.0378)
    |   |   |   |--- numeric__log_order_value >  0.26
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.8757, 1=0.1243)
    |   |--- categorical__payment_mode_cod >  0.50
    |   |   |--- numeric__log_order_value <= 0.20
    |   |   |   |--- numeric__distance_km <= 1.29
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.9554, 1=0.0446)
    |   |   |   |--- numeric__distance_km >  1.29
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.8462, 1=0.1538)
    |   |   |--- numeric__log_order_value >  0.20
    |   |   |   |--- categorical__restaurant_price_tier_3 <= 0.50
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.8922, 1=0.1078)
    |   |   |   |--- categorical__restaurant_price_tier_3 >  0.50
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.7808, 1=0.2192)
    |--- numeric__items_x_distance >  0.30
    |   |--- categorical__weather_heavy_rain <= 0.50
    |   |   |--- categorical__payment_mode_cod <= 0.50
    |   |   |   |--- numeric__distance_km <= 1.26
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.9462, 1=0.0538)
    |   |   |   |--- numeric__distance_km >  1.26
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.8764, 1=0.1236)
    |   |   |--- categorical__payment_mode_cod >  0.50
    |   |   |   |--- categorical__restaurant_price_tier_3 <= 0.50
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.8727, 1=0.1273)
    |   |   |   |--- categorical__restaurant_price_tier_3 >  0.50
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.7292, 1=0.2708)
    |   |--- categorical__weather_heavy_rain >  0.50
    |   |   |--- numeric__distance_km <= 1.57
    |   |   |   |--- numeric__log_order_value <= 0.70
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.9342, 1=0.0658)
    |   |   |   |--- numeric__log_order_value >  0.70
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.7143, 1=0.2857)
    |   |   |--- numeric__distance_km >  1.57
    |   |   |   |--- class: 0 (class probabilities: 0=0.5652, 1=0.4348)

The train-to-test PR-AUC gap changes from 0.92877 (unrestricted) to 0.03991 (pruned), a reduction of 0.88886. This narrower gap indicates less memorization of training rows, though the tree's held-out PR-AUC also changes from 0.07123 to 0.12250; these descriptive tree metrics did not affect model selection.

### Business-cost threshold

False negatives cost INR 120; false positives cost INR 15. The required threshold grid contains 91 values from 0.05 to 0.95 by 0.01. Costs were computed from out-of-fold probabilities on training rows only; selected threshold is 0.15, with training OOF cost INR 5490.18 per 1,000. It is saved in `models/cancel_threshold.json`.

| decision_rule | threshold | cost_inr_per_1000 | recall | precision | tn | fp | fn | tp | confusion_matrix | pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cost-optimized 0.15 | 0.15000 | 5198.57860 | 0.27559 | 0.27344 | 2172.00000 | 93.00000 | 92.00000 | 35.00000 | [[2172, 93], [92, 35]] | 0.20518 |
| default 0.50 | 0.50000 | 6333.61204 | 0.00787 | 0.33333 | 2263.00000 | 2.00000 | 126.00000 | 1.00000 | [[2263, 2], [126, 1]] | 0.20518 |

At the optimized threshold, test operating cost is INR 5198.58 per 1,000 orders. The threshold was fixed before test evaluation.

### Validation-based probability calibration

The saved serving confidence map is isotonic regression fit only to five-fold out-of-fold probabilities from the training split. Calibration diagnostics are cross-fitted over those out-of-fold scores, so each diagnostic row is calibrated by a map that did not see its label. Raw Brier score is 0.047380; cross-fitted calibrated Brier score is 0.047557. Raw expected calibration error is 0.003003; cross-fitted calibrated expected calibration error is 0.003650. The serialized map and its train-file hash are in `models/cancel_calibration.json`; the test set is not used to fit or select it.

### SHAP tree explanations

Global and local explanations use XGBoost `TreeExplainer` raw log-odds. XGBoost was fitted on training data only for explanation and is not the selected serving model. For the three selected test orders, base value plus all contributions was asserted against `predict(output_margin=True)` within 1e-4; maximum local absolute error is 1.1920929e-06.

#### Global top five mean absolute SHAP values
| rank | feature | mean_absolute_shap |
| --- | --- | --- |
| 1.000000 | categorical__payment_mode_cod | 0.377577 |
| 2.000000 | numeric__log_order_value | 0.339316 |
| 3.000000 | numeric__distance_km | 0.247290 |
| 4.000000 | numeric__items_x_distance | 0.241378 |
| 5.000000 | numeric__promo_used | 0.239138 |

#### Three test orders and their top three signed contributions
| risk_band | order_id | predicted_risk | base_log_odds | feature | contribution_log_odds | direction | raw_margin | additivity_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| highest predicted risk | 106467 | 0.932340 | 0.059969 | categorical__weather_heavy_rain | 0.757071 | raises | 2.623205 | 0.000001 |
| highest predicted risk | 106467 | 0.932340 | 0.059969 | numeric__distance_km | 0.636195 | raises | 2.623205 | 0.000001 |
| highest predicted risk | 106467 | 0.932340 | 0.059969 | numeric__log_order_value | 0.531270 | raises | 2.623205 | 0.000001 |
| median predicted risk | 102166 | 0.305216 | 0.059969 | numeric__log_order_value | 0.771577 | raises | -0.822580 | 0.000000 |
| median predicted risk | 102166 | 0.305216 | 0.059969 | numeric__promo_used | -0.535764 | lowers | -0.822580 | 0.000000 |
| median predicted risk | 102166 | 0.305216 | 0.059969 | categorical__payment_mode_cod | -0.445022 | lowers | -0.822580 | 0.000000 |
| lowest predicted risk | 111556 | 0.027499 | 0.059969 | numeric__distance_km | -0.944157 | lowers | -3.565710 | 0.000001 |
| lowest predicted risk | 111556 | 0.027499 | 0.059969 | numeric__log_order_value | -0.593286 | lowers | -3.565710 | 0.000001 |
| lowest predicted risk | 111556 | 0.027499 | 0.059969 | numeric__items_x_distance | -0.486073 | lowers | -3.565710 | 0.000001 |

For the highest predicted risk order 106467, the XGBoost score is most influenced by categorical__weather_heavy_rain +0.7571 log-odds; numeric__distance_km +0.6362 log-odds; numeric__log_order_value +0.5313 log-odds; these are predictive associations for prioritizing review, not causal explanations.
For the median predicted risk order 102166, the XGBoost score is most influenced by numeric__log_order_value +0.7716 log-odds; numeric__promo_used -0.5358 log-odds; categorical__payment_mode_cod -0.4450 log-odds; these are predictive associations for prioritizing review, not causal explanations.
For the lowest predicted risk order 111556, the XGBoost score is most influenced by numeric__distance_km -0.9442 log-odds; numeric__log_order_value -0.5933 log-odds; numeric__items_x_distance -0.4861 log-odds; these are predictive associations for prioritizing review, not causal explanations.

### Saved model and threshold

`models/cancel_pipeline.joblib` contains `build_features` as its first `FunctionTransformer` with the training restaurant-frequency map embedded, the fitted preprocessing, and the selected classifier. Size: 3,697 bytes (0.004 MiB); SHA-256 `d9dd88bbcee96df9cbc2f587322b65a15328bc15fdaf7c0fb726f81f2fac3eda`. It is below 25 MB; its reloaded full-test PR-AUC is 0.20518343, matching the reported value within 0. Five test probabilities: `[0.026012, 0.0442, 0.020603, 0.01924, 0.055909]`. The threshold JSON is 473 bytes; SHA-256 `283829c7537bc24bb7e509a9f270be9d84409726acdf004c214eb5c36d84211a`. The calibration map is saved separately with the normalized train-data hash. **Never load a model file from an untrusted source.**

Reproduce after Stage 1 from the repository root with `PYTHONPATH=.` and `python scripts/partB_cancel.py`.
