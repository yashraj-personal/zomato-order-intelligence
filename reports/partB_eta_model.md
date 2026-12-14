# Part B Stage 1 — Delivery-time regression

## Framing and data protocol

The business goal is to show a customer a delivery-time estimate they can trust. This is a regression task with `delivery_time_min` as the target and RMSE in minutes as the success metric. The model baseline predicts the Part A training mean (53.9511 minutes) for every order; its test RMSE is 14.5343 minutes. The required final-model improvement threshold is 30%; the selected model's measured improvement is 58.95% (**met**). Test results were computed after selection and did not influence tuning or model choice.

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
| categorical__weather_heavy_rain | 13.74633 | heavy_rain versus the clear baseline; difference in minutes. |
| numeric__distance_km | 11.46516 | Per one standardized unit; coefficient is in delivery-time minutes. |
| categorical__weather_rain | 5.67376 | rain versus the clear baseline; difference in minutes. |

### KNN 5-fold cross-validation

Every odd `k` from 3 through 31 was evaluated on the Part A training split using shuffled 5-fold CV (`random_state=42`). The chosen `k` by mean CV RMSE is 15; validation results are also recorded in `experiments/experiment_log.csv`.

| k | mean_cv_rmse | std_cv_rmse |
| --- | --- | --- |
| 3.00000 | 8.53379 | 0.12811 |
| 5.00000 | 8.08127 | 0.10862 |
| 7.00000 | 7.91328 | 0.07255 |
| 9.00000 | 7.82155 | 0.08702 |
| 11.00000 | 7.78461 | 0.08519 |
| 13.00000 | 7.77275 | 0.10163 |
| 15.00000 | 7.76253 | 0.09676 |
| 17.00000 | 7.76635 | 0.10016 |
| 19.00000 | 7.76542 | 0.09697 |
| 21.00000 | 7.78164 | 0.10491 |
| 23.00000 | 7.79173 | 0.10212 |
| 25.00000 | 7.80613 | 0.10364 |
| 27.00000 | 7.82832 | 0.09958 |
| 29.00000 | 7.84313 | 0.09023 |
| 31.00000 | 7.85756 | 0.08724 |

### Regularisation grids

Ridge, Lasso, and ElasticNet were each evaluated by exhaustive 5-fold CV over the listed logarithmic alpha grid on the ETA fit rows. ElasticNet uses `l1_ratio=0.5`. Selected penalties by CV: Ridge alpha 3.16228 (mean CV RMSE 6.03115); Lasso alpha 0.0316228 (mean CV RMSE 6.02285); ElasticNet alpha 0.00177828 (mean CV RMSE 6.03016).

#### Ridge
| alpha | mean_cv_rmse | std_cv_rmse | eta_validation_rmse |
| --- | --- | --- | --- |
| 0.00100 | 6.03122 | 0.21380 | 6.09403 |
| 0.00750 | 6.03122 | 0.21380 | 6.09403 |
| 0.05623 | 6.03122 | 0.21380 | 6.09403 |
| 0.42170 | 6.03119 | 0.21380 | 6.09402 |
| 3.16228 | 6.03115 | 0.21380 | 6.09404 |
| 23.71374 | 6.03806 | 0.21361 | 6.09887 |
| 177.82794 | 6.18372 | 0.20942 | 6.21333 |
| 1333.52143 | 6.80471 | 0.21061 | 6.75584 |
| 10000.00000 | 9.63600 | 0.27093 | 9.20583 |

#### Lasso
| alpha | mean_cv_rmse | std_cv_rmse | eta_validation_rmse |
| --- | --- | --- | --- |
| 0.00010 | 6.03106 | 0.21382 | 6.09397 |
| 0.00042 | 6.03055 | 0.21389 | 6.09376 |
| 0.00178 | 6.02879 | 0.21394 | 6.09305 |
| 0.00750 | 6.02515 | 0.21313 | 6.09079 |
| 0.03162 | 6.02285 | 0.21092 | 6.09553 |
| 0.13335 | 6.08935 | 0.21272 | 6.17159 |
| 0.56234 | 6.61000 | 0.18182 | 6.68263 |
| 2.37137 | 7.99771 | 0.21862 | 8.11998 |
| 10.00000 | 13.47640 | 0.35471 | 13.52520 |

#### ElasticNet
| alpha | mean_cv_rmse | std_cv_rmse | eta_validation_rmse |
| --- | --- | --- | --- |
| 0.00010 | 6.03112 | 0.21381 | 6.09399 |
| 0.00042 | 6.03082 | 0.21385 | 6.09388 |
| 0.00178 | 6.03016 | 0.21388 | 6.09392 |
| 0.00750 | 6.03522 | 0.21355 | 6.09986 |
| 0.03162 | 6.10739 | 0.21150 | 6.17398 |
| 0.13335 | 6.39287 | 0.20593 | 6.46724 |
| 0.56234 | 7.15912 | 0.21183 | 7.23631 |
| 2.37137 | 9.84928 | 0.26144 | 9.92276 |
| 10.00000 | 13.64969 | 0.32015 | 13.69111 |

At the selected Lasso alpha (0.0316228), 19 coefficients are exactly zero: `numeric__items`, `numeric__log_order_value`, `numeric__restaurant_order_frequency`, `numeric__hour_sin`, `numeric__items_x_distance`, `numeric__restaurant_rating`, `categorical__city_Delhi`, `categorical__city_Hyderabad`, `categorical__city_Mumbai`, `categorical__payment_mode_cod`, `categorical__payment_mode_wallet`, `categorical__cuisine_Desserts`, `categorical__cuisine_North Indian`, `categorical__cuisine_Pizza`, `categorical__restaurant_price_tier_2`, `categorical__restaurant_price_tier_3`, `categorical__distance_band_medium`, `categorical__item_count_band_single`, `categorical__item_count_band_small`. L1 regularisation can set coefficients exactly to zero through its absolute-value penalty; Ridge's squared penalty shrinks coefficients continuously but generally does not make them exactly zero.

### Random Forest and XGBoost

The Random Forest was fit on the 80% ETA fit partition with bootstrap/OOB scoring. OOB R² was 0.81415; shared validation R² was 0.80928, with validation RMSE 6.3871 minutes. Its test R² is omitted because it is optional and the test set is reserved for final reporting. Impurity importance favors features that provide many/high-cardinality split opportunities; permutation importance measures held-out error increase when a feature is shuffled, so correlated features and split bias can make the rankings differ.

#### Random Forest impurity-based top five
| rank | feature | mean_decrease_impurity |
| --- | --- | --- |
| 1.000000 | numeric__distance_km | 0.590291 |
| 2.000000 | numeric__restaurant_avg_prep_min | 0.132349 |
| 3.000000 | categorical__distance_band_long | 0.088009 |
| 4.000000 | numeric__distance_x_rain | 0.062858 |
| 5.000000 | numeric__is_peak_hour | 0.023434 |

#### Random Forest permutation-importance top five (validation rows)
| rank | feature | permutation_rmse_increase | std |
| --- | --- | --- | --- |
| 1.000000 | numeric__distance_km | 8.503567 | 0.069767 |
| 2.000000 | numeric__restaurant_avg_prep_min | 2.820397 | 0.049606 |
| 3.000000 | numeric__distance_x_rain | 1.006195 | 0.040572 |
| 4.000000 | numeric__is_peak_hour | 0.636010 | 0.040856 |
| 5.000000 | categorical__weather_clear | 0.286729 | 0.034232 |

A dedicated XGBoost regressor used early stopping on the same ETA validation split. It selected best iteration 169 (0-based) and validation RMSE 6.2438 minutes. `early_stopping_rounds` was not set on any cross-validated estimator.

### Tuning and experiment tracking

An exhaustive Ridge grid search evaluated 9 alpha values. An XGBoost `RandomizedSearchCV` evaluated exactly 20 sampled configurations with a fixed seed and 3-fold shuffled CV; its CV estimator did not enable early stopping. The experiment log contains 66 actual evaluations. SHA-256 `data_version` is `ebbc1ddbf30ad7146b8e58ab6359b2017069f3567eb72f250cb3062ad5c0e272` in every row; every non-`FINAL` row has empty test metrics, and exactly one `FINAL` row records the selected model's test RMSE, MAE, and R². `FINAL.val_rmse` (6.0939) is from the selected configuration trained on the ETA fit rows before refitting on all training rows.

Selected by the shared validation split: **ElasticNet**, parameters `{"alpha": 0.0017782794100389228}`. Validation RMSE: 6.0939 minutes. Final test RMSE: 5.9662 minutes; MAE: 4.5570; R²: 0.83143.

### Held-out residual and segment analysis

Residual is actual minus predicted. Test residual mean: -0.0273 minutes; sample standard deviation: 5.9673 minutes. RMSE is a typical absolute ETA error magnitude; here it is approximately **6.0 minutes** on held-out orders.

#### RMSE by city
| city | orders | rmse_min | residual_sd_min |
| --- | --- | --- | --- |
| Hyderabad | 450.0000 | 6.3424 | 6.3481 |
| Bengaluru | 450.0000 | 6.1020 | 6.1088 |
| Pune | 479.0000 | 5.9872 | 5.9864 |
| Mumbai | 542.0000 | 5.7839 | 5.7886 |
| Delhi | 471.0000 | 5.6404 | 5.6417 |

#### RMSE by distance segment

The two distance cut points are training-set non-missing tertiles: 2.6000 km and 4.8000 km. Missing distances form their own row and are not discarded.

| segment | orders | rmse_min | residual_sd_min |
| --- | --- | --- | --- |
| short | 799.0000 | 5.1321 | 5.1218 |
| medium | 732.0000 | 5.1712 | 5.1661 |
| long | 759.0000 | 6.0849 | 6.0792 |
| distance missing | 102.0000 | 12.6882 | 12.6142 |

Residual spread widens monotonically from short to medium to long distance. The residual standard deviations are short 5.1218, medium 5.1661, and long 6.0792 minutes. The observed segment with the largest RMSE is **distance missing**. ETA presentation should communicate the measured minute-scale uncertainty and give wider ranges to the least reliable segment rather than promise minute-level precision.

### Validation-based prediction interval

The nominal 90% interval uses the empirical quantile of absolute residuals from five-fold out-of-fold predictions on `train.csv`; each fold recomputes its restaurant-frequency map from that fold's training rows. The half-width is 9.6694 minutes, with 90.0188% observed coverage on the same out-of-fold rows (9,568 rows). This cross-validation estimate is not a formal split-conformal guarantee and the held-out test set is not used to fit it.

### Saved artifact and reproducibility

Saved and reloaded `models/eta_pipeline.joblib` (3,625 bytes, 0.003 MiB; SHA-256 `2b15dc9df81d5f0c5838f47d87a343669fe3e9896076fbfc3debf12e07c4d9a6`). Its full-test RMSE is 5.96616422, within 0 of the FINAL row. It also predicted five rows of `data/test.csv`: `[46.517, 49.95, 90.467, 75.94, 61.103]`. The artifact is below 25 MB. **Never load a model file from an untrusted source.**

Run from the repository root with `PYTHONPATH=.` and `python scripts/partB_eta.py` after installing the pinned `requirements.txt` packages.
