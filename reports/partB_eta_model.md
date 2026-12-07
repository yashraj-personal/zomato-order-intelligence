# Part B Stage 1 — Delivery-time regression

## Framing and data protocol

The business goal is to show a customer a delivery-time estimate they can trust. This is a regression task with `delivery_time_min` as the target and RMSE in minutes as the success metric. The model baseline predicts the Part A training mean (50.2653 minutes) for every order; its test RMSE is 12.5805 minutes. The required final-model improvement threshold is 30%; the selected model's measured improvement is 54.08% (**met**). Test results were computed after selection and did not influence tuning or model choice.

The source is the existing Part A split (`train.csv`: 9,568; `test.csv`: 2,392); no source data were regenerated. The fixed ETA validation split is `train_test_split(train, test_size=0.2, random_state=42)`: fit rows 7,654, validation rows 1,914. It is reused for every validation RMSE, the Random Forest comparison, XGBoost early stopping, and the selected configuration's `FINAL` log row. Restaurant frequencies are `240` training-order counts computed once from all of `train.csv`; they use no target and are embedded as the first `FunctionTransformer` step in each saved pipeline. Imputation, scaling and category vocabulary are fit on model-training rows only.

### Leakage register

| orders.csv column | feature decision and reason |
| --- | --- |
| order_id | Row identifier; it has no prediction-time meaning. |
| customer_id | Direct customer identifier; excluded to avoid memorizing identities. |
| restaurant_id | Raw identifier excluded; it is used only for the training frequency map and restaurant metadata join. |
| order_ts | Raw timestamp excluded; only hour and cyclical/peak-hour features are retained. |
| prep_time_min | Excluded: this is realized preparation time, unavailable when the initial ETA is shown. |
| rider_load | Excluded: the assigned rider's live load is not guaranteed at initial order confirmation. |
| delivery_time_min | ETA target; never an input to the ETA model. |
| cancelled | Post-order outcome and Stage 2 target; not available for an ETA shown at order time. |
| refund_issued | Post-outcome information; unavailable at order time. |
| city | Kept as a prediction-time feature (with standard training-fitted preprocessing). |
| items | Kept as a prediction-time feature (with standard training-fitted preprocessing). |
| order_value_inr | Kept as a prediction-time feature (with standard training-fitted preprocessing). |
| distance_km | Kept as a prediction-time feature (with standard training-fitted preprocessing). |
| weather | Kept as a prediction-time feature (with standard training-fitted preprocessing). |
| payment_mode | Kept as a prediction-time feature (with standard training-fitted preprocessing). |
| promo_used | Kept as a prediction-time feature (with standard training-fitted preprocessing). |

### Feature design and linear rank check

`src/features.py:build_features(df, freq_counts)` joins `restaurants.csv` by `restaurant_id`, creates `hour`, the inclusive 19–21 peak flag, `hour_sin`, `hour_cos`, the training-only restaurant-frequency encoding (unseen IDs map to 0), `distance_x_rain`, `items_x_distance`, `distance_band`, and `item_count_band`. Feature engineering preserves row order, length, and index. The model uses numeric median imputation plus standard scaling and categorical most-frequent imputation plus one-hot encoding (`handle_unknown="ignore"`). Linear-family models use `drop="first"`; tree models retain full one-hot encoding.

The fitted linear design matrix has shape (9568, 33); with an intercept, the matrix rank is 34 = 34. The required full-column-rank assertion passed.

### Linear regression coefficients

Numeric coefficients are minutes per one standardized feature unit; a one-hot coefficient is the difference in minutes from its named baseline.

| feature | coefficient_min | interpretation |
| --- | --- | --- |
| categorical__weather_heavy_rain | 13.74203 | heavy_rain versus the clear baseline; difference in minutes. |
| numeric__distance_km | 8.90783 | Per one standardized unit; coefficient is in delivery-time minutes. |
| categorical__weather_rain | 5.73076 | rain versus the clear baseline; difference in minutes. |

### KNN 5-fold cross-validation

Every odd `k` from 3 through 31 was evaluated on the Part A training split using shuffled 5-fold CV (`random_state=42`). The chosen `k` by mean CV RMSE is 15; validation results are also recorded in `experiments/experiment_log.csv`.

| k | mean_cv_rmse | std_cv_rmse |
| --- | --- | --- |
| 3.00000 | 7.82051 | 0.12527 |
| 5.00000 | 7.42088 | 0.12768 |
| 7.00000 | 7.28871 | 0.14187 |
| 9.00000 | 7.21448 | 0.13191 |
| 11.00000 | 7.18563 | 0.15454 |
| 13.00000 | 7.17063 | 0.14703 |
| 15.00000 | 7.16987 | 0.16127 |
| 17.00000 | 7.17478 | 0.15164 |
| 19.00000 | 7.18087 | 0.15537 |
| 21.00000 | 7.19098 | 0.15691 |
| 23.00000 | 7.19930 | 0.15187 |
| 25.00000 | 7.20651 | 0.14533 |
| 27.00000 | 7.21784 | 0.14623 |
| 29.00000 | 7.22471 | 0.14168 |
| 31.00000 | 7.23256 | 0.14441 |

### Regularisation grids

Ridge, Lasso, and ElasticNet were each evaluated by exhaustive 5-fold CV over the listed logarithmic alpha grid on the ETA fit rows. ElasticNet uses `l1_ratio=0.5`. Selected penalties by CV: Ridge alpha 0.421697 (mean CV RMSE 5.69322); Lasso alpha 0.0316228 (mean CV RMSE 5.68857); ElasticNet alpha 0.000421697 (mean CV RMSE 5.69307).

#### Ridge
| alpha | mean_cv_rmse | std_cv_rmse | eta_validation_rmse |
| --- | --- | --- | --- |
| 0.00100 | 5.69323 | 0.13830 | 5.65253 |
| 0.00750 | 5.69323 | 0.13829 | 5.65252 |
| 0.05623 | 5.69323 | 0.13829 | 5.65248 |
| 0.42170 | 5.69322 | 0.13827 | 5.65220 |
| 3.16228 | 5.69328 | 0.13814 | 5.65018 |
| 23.71374 | 5.70096 | 0.13798 | 5.64126 |
| 177.82794 | 5.85110 | 0.14515 | 5.69967 |
| 1333.52143 | 6.42253 | 0.15547 | 6.14383 |
| 10000.00000 | 8.71761 | 0.20145 | 8.08143 |

#### Lasso
| alpha | mean_cv_rmse | std_cv_rmse | eta_validation_rmse |
| --- | --- | --- | --- |
| 0.00010 | 5.69317 | 0.13828 | 5.65234 |
| 0.00042 | 5.69295 | 0.13825 | 5.65176 |
| 0.00178 | 5.69211 | 0.13815 | 5.64976 |
| 0.00750 | 5.69006 | 0.13842 | 5.64318 |
| 0.03162 | 5.68857 | 0.14021 | 5.62795 |
| 0.13335 | 5.76036 | 0.15077 | 5.65107 |
| 0.56234 | 6.33655 | 0.18798 | 6.13912 |
| 2.37137 | 7.76967 | 0.20281 | 7.55650 |
| 10.00000 | 12.74287 | 0.29750 | 12.40526 |

#### ElasticNet
| alpha | mean_cv_rmse | std_cv_rmse | eta_validation_rmse |
| --- | --- | --- | --- |
| 0.00010 | 5.69319 | 0.13827 | 5.65214 |
| 0.00042 | 5.69307 | 0.13821 | 5.65091 |
| 0.00178 | 5.69308 | 0.13800 | 5.64639 |
| 0.00750 | 5.69988 | 0.13798 | 5.63668 |
| 0.03162 | 5.77630 | 0.14366 | 5.66542 |
| 0.13335 | 6.07237 | 0.15721 | 5.89202 |
| 0.56234 | 6.75577 | 0.16290 | 6.54305 |
| 2.37137 | 9.01531 | 0.22026 | 8.75639 |
| 10.00000 | 12.20936 | 0.29499 | 11.88765 |

At the selected Lasso alpha (0.0316228), 19 coefficients are exactly zero: `numeric__items`, `numeric__log_order_value`, `numeric__items_x_distance`, `numeric__restaurant_rating`, `categorical__city_Delhi`, `categorical__city_Hyderabad`, `categorical__city_Mumbai`, `categorical__city_Pune`, `categorical__payment_mode_cod`, `categorical__payment_mode_wallet`, `categorical__cuisine_Chinese`, `categorical__cuisine_Desserts`, `categorical__cuisine_North Indian`, `categorical__restaurant_price_tier_2`, `categorical__restaurant_price_tier_3`, `categorical__distance_band_medium`, `categorical__distance_band_short`, `categorical__item_count_band_single`, `categorical__item_count_band_small`. L1 regularisation can set coefficients exactly to zero through its absolute-value penalty; Ridge's squared penalty shrinks coefficients continuously but generally does not make them exactly zero.

### Random Forest and XGBoost

The Random Forest was fit on the 80% ETA fit partition with bootstrap/OOB scoring. OOB R² was 0.78066; shared validation R² was 0.77098, with validation RMSE 5.9365 minutes. Its test R² is omitted because it is optional and the test set is reserved for final reporting. Impurity importance favors features that provide many/high-cardinality split opportunities; permutation importance measures held-out error increase when a feature is shuffled, so correlated features and split bias can make the rankings differ.

#### Random Forest impurity-based top five
| rank | feature | mean_decrease_impurity |
| --- | --- | --- |
| 1.000000 | numeric__distance_km | 0.503613 |
| 2.000000 | numeric__restaurant_avg_prep_min | 0.174759 |
| 3.000000 | numeric__distance_x_rain | 0.084514 |
| 4.000000 | categorical__distance_band_long | 0.073457 |
| 5.000000 | numeric__is_peak_hour | 0.037653 |

#### Random Forest permutation-importance top five (validation rows)
| rank | feature | permutation_rmse_increase | std |
| --- | --- | --- | --- |
| 1.000000 | numeric__distance_km | 5.907132 | 0.135038 |
| 2.000000 | numeric__restaurant_avg_prep_min | 3.021708 | 0.022711 |
| 3.000000 | numeric__distance_x_rain | 1.079484 | 0.048395 |
| 4.000000 | numeric__is_peak_hour | 0.799752 | 0.046673 |
| 5.000000 | categorical__weather_clear | 0.334756 | 0.032075 |

A dedicated XGBoost regressor used early stopping on the same ETA validation split. It selected best iteration 156 (0-based) and validation RMSE 5.7281 minutes. `early_stopping_rounds` was not set on any cross-validated estimator.

### Tuning and experiment tracking

An exhaustive Ridge grid search evaluated 9 alpha values. An XGBoost `RandomizedSearchCV` evaluated exactly 20 sampled configurations with a fixed seed and 3-fold shuffled CV; its CV estimator did not enable early stopping. The experiment log contains 66 actual evaluations. SHA-256 `data_version` is `33f94c4b9bd22bd726788a57f283ff6baec9cce451cf9388671a9c4448b234a9` in every row; every non-`FINAL` row has empty test metrics, and exactly one `FINAL` row records the selected model's test RMSE, MAE, and R². `FINAL.val_rmse` (5.6279) is from the selected configuration trained on the ETA fit rows before refitting on all training rows.

Selected by the shared validation split: **Lasso**, parameters `{"alpha": 0.03162277660168379}`. Validation RMSE: 5.6279 minutes. Final test RMSE: 5.7765 minutes; MAE: 4.5016; R²: 0.78908.

### Held-out residual and segment analysis

Residual is actual minus predicted. Test residual mean: 0.0243 minutes; sample standard deviation: 5.7776 minutes. RMSE is a typical absolute ETA error magnitude; here it is approximately **5.8 minutes** on held-out orders.

#### RMSE by city
| city | orders | rmse_min | residual_sd_min |
| --- | --- | --- | --- |
| Bengaluru | 466.0000 | 6.0049 | 5.9989 |
| Mumbai | 553.0000 | 5.8454 | 5.8497 |
| Delhi | 458.0000 | 5.7773 | 5.7832 |
| Pune | 489.0000 | 5.7428 | 5.7225 |
| Hyderabad | 426.0000 | 5.4608 | 5.4604 |

#### RMSE by distance segment

The two distance cut points are training-set non-missing tertiles: 2.0400 km and 3.8000 km. Missing distances form their own row and are not discarded.

| segment | orders | rmse_min | residual_sd_min |
| --- | --- | --- | --- |
| short | 778.0000 | 5.1910 | 5.1940 |
| medium | 777.0000 | 5.5130 | 5.5155 |
| long | 741.0000 | 5.7940 | 5.7957 |
| distance missing | 96.0000 | 10.3883 | 10.3408 |

Residual spread widens monotonically from short to medium to long distance. The residual standard deviations are short 5.1940, medium 5.5155, and long 5.7957 minutes. The observed segment with the largest RMSE is **distance missing**. ETA presentation should communicate the measured minute-scale uncertainty and give wider ranges to the least reliable segment rather than promise minute-level precision.

### Validation-based prediction interval

The nominal 90% interval uses the empirical quantile of absolute residuals from five-fold out-of-fold predictions on `train.csv`; each fold recomputes its restaurant-frequency map from that fold's training rows. The half-width is 9.2242 minutes, with 90.0188% observed coverage on the same out-of-fold rows (9,568 rows). This cross-validation estimate is not a formal split-conformal guarantee and the held-out test set is not used to fit it.

### Saved artifact and reproducibility

Saved and reloaded `models/eta_pipeline.joblib` (3,488 bytes, 0.003 MiB; SHA-256 `7b227330e65d3a314f967e14d8c2e728c152b6bf57f73b2b7581485b3caf2445`). Its full-test RMSE is 5.77648786, within 0 of the FINAL row. It also predicted five rows of `data/test.csv`: `[53.998, 50.902, 36.518, 46.965, 34.663]`. The artifact is below 25 MB. **Never load a model file from an untrusted source.**

Run from the repository root with `PYTHONPATH=.` and `python scripts/partB_eta.py` after installing the pinned `requirements.txt` packages.
