# Part B Stage 2 — Cancellation-risk classification

## Framing and imbalance

The positive class is `cancelled = 1`. The preserved Part A split has training counts of 8,942 not-cancelled and 626 cancelled orders; test counts are 2,235 and 157. A `DummyClassifier(strategy='most_frequent')` that never flags a cancellation has test accuracy 0.93436. The no-skill precision-recall AUC equals the positive rate; measured test prevalence and AP are 0.065635 and 0.065635. Accuracy is misleading because the majority class dominates and an always-negative model can appear strong while missing every cancellation. ROC-AUC averages ranking performance over false-positive rates that can obscure the low-positive-class precision burden; precision-recall AUC focuses on the positive class and the precision/recall trade-off operations must manage.

The same leak-free features and training-only preprocessing from Stage 1 are used. Five stratified folds (`shuffle=True`, `random_state=42`) were materialized once and reused for all five candidate approaches. Cross-validation model choice uses mean average precision (PR-AUC), not test performance. Numeric values are imputed/scaled and categorical values imputed/one-hot encoded inside each pipeline. Logistic regression uses `drop='first'`; tree estimators retain full one-hot encoding.

### Leakage audit

The deliberately leaky diagnostic Logistic Regression used `refund_issued` and `delivery_time_min` and achieved test ROC-AUC 0.994501. These post-order outcomes are unavailable when cancellation risk is predicted at order time. The leaky result was not used for selection or valid predictions.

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

SMOTE is an `imblearn.pipeline.Pipeline` step after fold-fitted preprocessing. Thus SMOTE runs only on each training fold; validation folds and test rows are never oversampled. XGBoost uses `scale_pos_weight = negatives / positives = 14.284345` from training labels.

| approach | mean_precision | mean_recall | mean_f1 | mean_pr_auc | mean_roc_auc | std_pr_auc |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression (default) | 0.59111 | 0.03034 | 0.05671 | 0.24258 | 0.76807 | 0.04793 |
| Logistic Regression (class weighted) | 0.14664 | 0.67883 | 0.24112 | 0.23833 | 0.76721 | 0.04768 |
| XGBoost (scale_pos_weight) | 0.15561 | 0.62135 | 0.24884 | 0.23747 | 0.75873 | 0.05467 |
| Logistic Regression + SMOTE | 0.14787 | 0.67247 | 0.24232 | 0.23556 | 0.76432 | 0.04187 |
| Random Forest (class weighted) | 0.26062 | 0.22522 | 0.24150 | 0.18923 | 0.73121 | 0.03284 |

Selected by mean five-fold PR-AUC: **Logistic Regression (default)** (0.24258). The runner-up mean is 0.23833; the difference is 0.00426. The selected model's fold standard deviation is 0.04793; the top two means are a near-tie under the one-standard-deviation rule, but the higher mean remains selected.

### Logistic Regression at the default 0.50 threshold

Precision, recall, and F1 were independently recalculated from confusion-matrix counts and asserted equal to the library values in code.

| model | confusion_matrix | precision | recall | f1 | manual_precision | manual_recall | manual_f1 | pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression (default) | [[2231, 4], [152, 5]] | 0.55556 | 0.03185 | 0.06024 | 0.55556 | 0.03185 | 0.06024 | 0.21735 |
| Logistic Regression (class weighted) | [[1638, 597], [63, 94]] | 0.13603 | 0.59873 | 0.22170 | 0.13603 | 0.59873 | 0.22170 | 0.21217 |

For five test orders, the predicted class is the thresholded action while the probability is estimated cancellation risk; they are distinct outputs.

| order_id | predicted_class_at_0.5 | predicted_probability |
| --- | --- | --- |
| 101854 | 0.00000 | 0.01360 |
| 107905 | 0.00000 | 0.22495 |
| 107670 | 0.00000 | 0.40012 |
| 103128 | 0.00000 | 0.05247 |
| 109217 | 0.00000 | 0.10157 |

### Decision tree and pruning

The unrestricted Gini tree's root impurity is 0.122291609574; the hand calculation `1 - sum(p_class**2)` is 0.122291609574. The absolute difference is 1.11e-16; the <=1e-9 assertion passed.

| tree | train_pr_auc | test_pr_auc | train_minus_test_gap | max_depth | min_samples_leaf |
| --- | --- | --- | --- | --- | --- |
| unrestricted | 1.00000 | 0.06881 | 0.93119 | unrestricted | 1.00000 |
| pruned | 0.20353 | 0.14438 | 0.05915 | 4 | 40.00000 |

The pruned tree uses `max_depth=4`, `min_samples_leaf=40`. Its text rules (maximum displayed depth 4) are:

    |--- numeric__items_x_distance <= 0.50
    |   |--- categorical__payment_mode_cod <= 0.50
    |   |   |--- categorical__weather_heavy_rain <= 0.50
    |   |   |   |--- numeric__distance_km <= 2.20
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.9731, 1=0.0269)
    |   |   |   |--- numeric__distance_km >  2.20
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.8472, 1=0.1528)
    |   |   |--- categorical__weather_heavy_rain >  0.50
    |   |   |   |--- numeric__log_order_value <= 0.27
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.9464, 1=0.0536)
    |   |   |   |--- numeric__log_order_value >  0.27
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.8602, 1=0.1398)
    |   |--- categorical__payment_mode_cod >  0.50
    |   |   |--- numeric__log_order_value <= 0.77
    |   |   |   |--- categorical__weather_heavy_rain <= 0.50
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.9257, 1=0.0743)
    |   |   |   |--- categorical__weather_heavy_rain >  0.50
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.8041, 1=0.1959)
    |   |   |--- numeric__log_order_value >  0.77
    |   |   |   |--- numeric__distance_km <= -0.81
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.8861, 1=0.1139)
    |   |   |   |--- numeric__distance_km >  -0.81
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.7284, 1=0.2716)
    |--- numeric__items_x_distance >  0.50
    |   |--- categorical__payment_mode_cod <= 0.50
    |   |   |--- numeric__distance_x_rain <= 2.59
    |   |   |   |--- numeric__distance_km <= 1.34
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.9246, 1=0.0754)
    |   |   |   |--- numeric__distance_km >  1.34
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.8390, 1=0.1610)
    |   |   |--- numeric__distance_x_rain >  2.59
    |   |   |   |--- categorical__weather_rain <= 0.50
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.5682, 1=0.4318)
    |   |   |   |--- categorical__weather_rain >  0.50
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.7748, 1=0.2252)
    |   |--- categorical__payment_mode_cod >  0.50
    |   |   |--- categorical__city_Mumbai <= 0.50
    |   |   |   |--- numeric__items_x_distance <= 0.97
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.8403, 1=0.1597)
    |   |   |   |--- numeric__items_x_distance >  0.97
    |   |   |   |   |--- class: 0 (class probabilities: 0=0.6917, 1=0.3083)
    |   |   |--- categorical__city_Mumbai >  0.50
    |   |   |   |--- class: 0 (class probabilities: 0=0.5385, 1=0.4615)

The train-to-test PR-AUC gap changes from 0.93119 (unrestricted) to 0.05915 (pruned), a reduction of 0.87203. This narrower gap indicates less memorization of training rows, though the tree's held-out PR-AUC also changes from 0.06881 to 0.14438; these descriptive tree metrics did not affect model selection.

### Business-cost threshold

False negatives cost INR 120; false positives cost INR 15. The required threshold grid contains 91 values from 0.05 to 0.95 by 0.01. Costs were computed from out-of-fold probabilities on training rows only; selected threshold is 0.11, with training OOF cost INR 5809.99 per 1,000. It is saved in `models/cancel_threshold.json`.

| decision_rule | threshold | cost_inr_per_1000 | recall | precision | tn | fp | fn | tp | confusion_matrix | pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cost-optimized 0.11 | 0.11000 | 6339.88294 | 0.43949 | 0.18351 | 1928.00000 | 307.00000 | 88.00000 | 69.00000 | [[1928, 307], [88, 69]] | 0.21735 |
| default 0.50 | 0.50000 | 7650.50167 | 0.03185 | 0.55556 | 2231.00000 | 4.00000 | 152.00000 | 5.00000 | [[2231, 4], [152, 5]] | 0.21735 |

At the optimized threshold, test operating cost is INR 6339.88 per 1,000 orders. The threshold was fixed before test evaluation.

### Validation-based probability calibration

The saved serving confidence map is isotonic regression fit only to five-fold out-of-fold probabilities from the training split. Calibration diagnostics are cross-fitted over those out-of-fold scores, so each diagnostic row is calibrated by a map that did not see its label. Raw Brier score is 0.055761; cross-fitted calibrated Brier score is 0.055878. Raw expected calibration error is 0.002250; cross-fitted calibrated expected calibration error is 0.003868. The serialized map and its train-file hash are in `models/cancel_calibration.json`; the test set is not used to fit or select it.

### SHAP tree explanations

Global and local explanations use XGBoost `TreeExplainer` raw log-odds. XGBoost was fitted on training data only for explanation and is not the selected serving model. For the three selected test orders, base value plus all contributions was asserted against `predict(output_margin=True)` within 1e-4; maximum local absolute error is 4.7683716e-07.

#### Global top five mean absolute SHAP values
| rank | feature | mean_absolute_shap |
| --- | --- | --- |
| 1.000000 | categorical__payment_mode_cod | 0.424534 |
| 2.000000 | numeric__distance_km | 0.349903 |
| 3.000000 | numeric__log_order_value | 0.340785 |
| 4.000000 | numeric__items_x_distance | 0.285357 |
| 5.000000 | numeric__promo_used | 0.264009 |

#### Three test orders and their top three signed contributions
| risk_band | order_id | predicted_risk | base_log_odds | feature | contribution_log_odds | direction | raw_margin | additivity_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| highest predicted risk | 108949 | 0.956245 | 0.042076 | numeric__distance_km | 0.877691 | raises | 3.084399 | 0.000000 |
| highest predicted risk | 108949 | 0.956245 | 0.042076 | categorical__weather_heavy_rain | 0.670844 | raises | 3.084399 | 0.000000 |
| highest predicted risk | 108949 | 0.956245 | 0.042076 | categorical__payment_mode_cod | 0.619099 | raises | 3.084399 | 0.000000 |
| median predicted risk | 109083 | 0.303034 | 0.042076 | numeric__log_order_value | 0.530924 | raises | -0.832893 | 0.000000 |
| median predicted risk | 109083 | 0.303034 | 0.042076 | numeric__distance_km | -0.421888 | lowers | -0.832893 | 0.000000 |
| median predicted risk | 109083 | 0.303034 | 0.042076 | categorical__payment_mode_cod | -0.418353 | lowers | -0.832893 | 0.000000 |
| lowest predicted risk | 102597 | 0.015371 | 0.042076 | numeric__promo_used | -1.099679 | lowers | -4.159807 | 0.000000 |
| lowest predicted risk | 102597 | 0.015371 | 0.042076 | numeric__restaurant_order_frequency | -0.608854 | lowers | -4.159807 | 0.000000 |
| lowest predicted risk | 102597 | 0.015371 | 0.042076 | numeric__distance_km | -0.575033 | lowers | -4.159807 | 0.000000 |

For the highest predicted risk order 108949, the XGBoost score is most influenced by numeric__distance_km +0.8777 log-odds; categorical__weather_heavy_rain +0.6708 log-odds; categorical__payment_mode_cod +0.6191 log-odds; these are predictive associations for prioritizing review, not causal explanations.
For the median predicted risk order 109083, the XGBoost score is most influenced by numeric__log_order_value +0.5309 log-odds; numeric__distance_km -0.4219 log-odds; categorical__payment_mode_cod -0.4184 log-odds; these are predictive associations for prioritizing review, not causal explanations.
For the lowest predicted risk order 102597, the XGBoost score is most influenced by numeric__promo_used -1.0997 log-odds; numeric__restaurant_order_frequency -0.6089 log-odds; numeric__distance_km -0.5750 log-odds; these are predictive associations for prioritizing review, not causal explanations.

### Saved model and threshold

`models/cancel_pipeline.joblib` contains `build_features` as its first `FunctionTransformer` with the training restaurant-frequency map embedded, the fitted preprocessing, and the selected classifier. Size: 3,692 bytes (0.004 MiB); SHA-256 `fa1fcfa100d58b386ea33ad8e486c4416ee87e923dc49ca9e9e214182bda0fdf`. It is below 25 MB; its reloaded full-test PR-AUC is 0.21735437, matching the reported value within 0. Five test probabilities: `[0.013604, 0.224946, 0.400116, 0.052474, 0.101565]`. The threshold JSON is 473 bytes; SHA-256 `393f2032d7bdadeac54c167f40d049279fcb4c310173945de779c037d1c351ef`. The calibration map is saved separately with the normalized train-data hash. **Never load a model file from an untrusted source.**

Reproduce after Stage 1 from the repository root with `PYTHONPATH=.` and `python scripts/partB_cancel.py`.
