# Part A — Data foundation and statistical audit

## Dataset overview

The official generator was run with seed 2026 from the repository root. Dimensions and observed columns/keys are calculated from all eight outputs below. This run reports a cancellation rate of 0.0528 across the 12,000 unique generated orders. The attached brief gives 0.0653 as its reference figure; the generator semantics and observed labels are retained rather than adjusted to force agreement.

| Generated file | Observed dimensions | Observed columns or keys |
| --- | --- | --- |
| restaurants.csv | 240 rows x 5 columns | restaurant_id, cuisine, rating, avg_prep_min, price_tier |
| customers.csv | 1,800 rows x 6 columns | customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share |
| orders.csv | 12,400 rows x 16 columns | order_id, customer_id, restaurant_id, order_ts, city, items, order_value_inr, distance_km, prep_time_min, rider_load, weather, payment_mode, promo_used, delivery_time_min, cancelled, refund_issued |
| anomaly_truth.csv | 120 rows x 1 columns | order_id |
| interactions.csv | 19,694 rows x 3 columns | user_id, restaurant_id, rating |
| tickets.csv | 600 rows x 3 columns | ticket_id, text, category |
| help_center.json | 18 records x 2 keys | doc_id, text |
| golden_set.json | 16 records x 2 keys | question, expected_doc_id |

Other generated files: `restaurants.csv` holds restaurant features; `customers.csv` holds customer profiles and behavioral columns; `anomaly_truth.csv` identifies injected abnormal baskets for Part C scoring; `interactions.csv` is a separate user/restaurant ratings panel; `tickets.csv` contains synthetic support tickets; `help_center.json` contains policy documents; `golden_set.json` contains retrieval questions and expected document IDs.

## Orders data dictionary

| Column | Meaning |
| --- | --- |
| order_id | Order identifier. |
| customer_id | Customer key joining to customers.csv. |
| restaurant_id | Restaurant key joining to restaurants.csv. |
| order_ts | Order time, originally text in YYYY-MM-DD HH:MM or DD/MM/YYYY HH:MM format. |
| city | City with mixed case, stray whitespace, and the spelling Bangalore. |
| items | Number of items in the basket. |
| order_value_inr | Basket value in INR; some values are text such as INR 1,240. |
| distance_km | Restaurant-to-customer distance. |
| prep_time_min | Kitchen preparation time. |
| rider_load | Orders already assigned to the rider. |
| weather | clear, rain, heavy_rain, or text NA in the raw file. |
| payment_mode | Payment method. |
| promo_used | Promotion use indicator (0/1). |
| delivery_time_min | Delivery time in minutes; Part B Stage 1 target. |
| cancelled | Cancellation outcome (0/1); Part B Stage 2 target. |
| refund_issued | Refund outcome recorded after order outcome; unchanged in Part A. |

## Cleaning log

Missing-cell totals include only `distance_km`, `prep_time_min`, `rider_load`, and `weather`; all counts are calculated from the loaded data.

| Stage | Rows | Missing cells in audited fields |
| --- | --- | --- |
| Raw input | 12,400 | 1,245 |
| After step 1: exact duplicates removed | 12,000 | 1,200 |
| After step 2: strings standardized | 12,000 | 1,440 |
| After step 3: types corrected | 12,000 | 1,440 |
| After step 4: impossible rows removed | 11,960 | 1,437 |
| After stratified split — training | 9,568 | 1,156 |
| After stratified split — test | 2,392 | 281 |
| After training-fitted outlier flag — training | 9,568 | 1,156 |
| After training-fitted outlier flag — test | 2,392 | 281 |
| After training-fitted imputation — training | 9,568 | 0 |
| After training-fitted imputation — test | 2,392 | 0 |

Exact duplicates removed: 400. Impossible rows removed at step 4: 40. Extreme baskets were retained; order values and item counts were not capped.

## Post-cleaning assertions

All assertions passed on 11,960 cleaned rows: no duplicates; exactly the five required cities; item counts at least one; all observed distances positive; every timestamp parsed and within the inclusive 2026-01-01 00:00 to 2026-04-30 23:59 window; and numeric `order_value_inr`.

## Stratified train/test split

The split was made immediately after cleaning and before EDA, outlier fences, imputation, or feature engineering. It uses seed 42 and stratifies on `cancelled`. All exploratory statistics and hypothesis tests below use the training partition only. Test data are used only to apply training-learned fences/imputation and to validate required joins.

Training rows: 9,568; test rows: 2,392; total: 11,960.

| Partition | cancelled = 0 | cancelled = 1 | Rows |
| --- | --- | --- | --- |
| Training | 9,062 | 506 | 9,568 |
| Test | 2,265 | 127 | 2,392 |

## Training-only outlier flags

Training order values gave Q1 = 406.0000, Q3 = 1063.0000, and IQR = 657.0000. Applied fences: -579.5000 and 2048.5000. Flagged rows remain in both files.

| Partition | Rows flagged `is_value_outlier` | Rows retained |
| --- | --- | --- |
| Training | 127 | 9,568 |
| Test | 30 | 2,392 |

## Training-only imputation

Numeric medians and weather mode were learned from `data/train.csv` only and applied unchanged to both partitions. `train.csv` and `test.csv` retain missing cells; the two `_imputed.csv` files have zero missing cells in every column.

| Training-learned value | Imputation value |
| --- | --- |
| distance_km | 2.8200 |
| prep_time_min | 18.2000 |
| rider_load | 2.0000 |
| weather_mode | clear |

| Partition | Missing before imputation | Missing after imputation |
| --- | --- | --- |
| Training | 1,156 | 0 |
| Test | 281 | 0 |

## Dataset merge validation

The imputed training frame was left-joined first to restaurants on `restaurant_id` with `_merge_restaurant`, then to customers on `customer_id` with `_merge_customer` after dropping `customers.city`. The merged result has 9,568 rows; restaurant left-only rows: 0; customer left-only rows: 0. Both assertions passed.

### Mean delivery time, order count, and cancellation rate by city and weather

| city | weather | mean_delivery_time_min | order_count | cancellation_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 47.9183 | 1364 | 0.0513 |
| Bengaluru | rain | 54.2861 | 425 | 0.0424 |
| Bengaluru | heavy_rain | 61.7839 | 155 | 0.1355 |
| Mumbai | clear | 48.2426 | 1490 | 0.0497 |
| Mumbai | rain | 53.5729 | 428 | 0.0421 |
| Mumbai | heavy_rain | 60.9104 | 173 | 0.1445 |
| Delhi | clear | 47.6423 | 1294 | 0.0386 |
| Delhi | rain | 53.6427 | 417 | 0.0336 |
| Delhi | heavy_rain | 60.8147 | 143 | 0.1189 |
| Hyderabad | clear | 47.8116 | 1276 | 0.0462 |
| Hyderabad | rain | 53.7902 | 338 | 0.0562 |
| Hyderabad | heavy_rain | 62.1118 | 119 | 0.0756 |
| Pune | clear | 48.0913 | 1378 | 0.0530 |
| Pune | rain | 53.6440 | 409 | 0.0440 |
| Pune | heavy_rain | 63.3780 | 159 | 0.1321 |

### Percentage of orders with delivery time above 60 minutes by city

| city | percent_above_60 |
| --- | --- |
| Bengaluru | 20.524691 |
| Mumbai | 21.042563 |
| Delhi | 20.280475 |
| Hyderabad | 19.099827 |
| Pune | 20.811922 |

## NumPy verification

Boolean masks and axis reductions over NumPy arrays from the same imputed training frame reproduce the Pandas per-city percentages and 5 × 3 mean-delivery matrix.

Maximum absolute difference across both comparisons: 4.97379915032e-14; required tolerance: 1e-6.

### NumPy per-city percentage above 60 minutes

| city | percent_above_60 |
| --- | --- |
| Bengaluru | 20.524691 |
| Mumbai | 21.042563 |
| Delhi | 20.280475 |
| Hyderabad | 19.099827 |
| Pune | 20.811922 |

### NumPy mean delivery time (minutes), city × weather

| City | clear | rain | heavy_rain |
| --- | --- | --- | --- |
| Bengaluru | 47.918255 | 54.286118 | 61.783871 |
| Mumbai | 48.242617 | 53.572897 | 60.910405 |
| Delhi | 47.642272 | 53.642686 | 60.814685 |
| Hyderabad | 47.811599 | 53.790237 | 62.111765 |
| Pune | 48.091292 | 53.644010 | 63.377987 |

## Training-only exploratory analysis

### Skewness before and after natural-log transformation

| Variable | Original skewness | Skewness after log |
| --- | --- | --- |
| delivery_time_min | 0.626586 | -0.178297 |
| order_value_inr | 10.318016 | 0.710127 |

### Three strongest numeric correlations with delivery time

Ranked by absolute Pearson correlation on training rows; identifiers and the target are excluded. These are descriptive associations, not a modeling feature list.

| Feature | Pearson correlation |
| --- | --- |
| distance_km | 0.730741 |
| prep_time_min | 0.423104 |
| rider_load | 0.217012 |

### Data-quality dimensions

The data-quality table is a raw-source cleaning audit over unique orders after exact duplicate removal; counts are computed before the split because the listed defects are corrected during data preparation. Training-only EDA and all hypothesis tests do not use test statistics.

| Dimension | Concrete defect | Affected rows | Cleaning action |
| --- | --- | --- | --- |
| Accuracy | Zero-item orders or negative distances | 40 unique raw rows | Step 4 removes impossible records. |
| Completeness | Blank measurements and weather encoded as text NA | 1,382 unique raw rows | Step 2 turns text NA into missing; remaining numeric/weather gaps are filled from training-only values. |
| Consistency | Mixed timestamp formats, city case/spelling/whitespace, and INR-formatted text values | 4,408 unique raw rows | Steps 2 and 3 standardize text/cities and parse dates and currency explicitly. |
| Timeliness | Outside 2026-01-01 00:00:00 through 2026-04-30 23:59:00, or later than audit time | 0 cleaned rows | No defect found. |

## Hypothesis testing (training partition only)

Significance level: α = 0.05. Normality was tested on separate random samples of 500 clear and 500 rain training observations (random_state=42).

### Test 1 — Weather and delivery time

| Sample | Shapiro-Wilk W | p-value | Normal at α = 0.05? |
| --- | --- | --- | --- |
| Clear | 0.98595311 | 9.46132e-05 | False |
| Rain | 0.98220438 | 8.47791e-06 | False |

Selected comparison: **Mann-Whitney U test (large-sample two-sided approximation, tie and continuity corrected)**. Sample means: clear 48.1920 minutes; rain 54.0214 minutes.

- H0: Clear- and rain-weather delivery-time distributions are equal.
- H1: Clear- and rain-weather delivery-time distributions differ.
- Test statistic: 90009.50000000
- p-value: 1.8285115e-14
- Significance level: 0.05
- Business decision: Reject H0; the observed weather-group difference is statistically detectable, so weather should be considered when setting delivery expectations.

The normality decision selects the test: either sample failing Shapiro-Wilk leads to Mann-Whitney; both must pass for the pooled t-test.

### Test 2 — Delivery time across cities

Selected test: **Kruskal-Wallis test**, following Test 1's normality decision. Training means: Bengaluru: 50.4159 min; Mumbai: 50.3817 min; Delhi: 50.0079 min; Hyderabad: 49.9596 min; Pune: 50.5073 min.

- H0: Delivery-time distributions are equal across the five cities.
- H1: At least one city has a different delivery-time distribution.
- Test statistic: 3.76658969 (chi-square(4))
- p-value: 0.43851504
- Significance level: 0.05
- Business decision: Do not reject H0; this analysis does not provide evidence of a city-level delivery-time difference.

### Test 3 — Payment mode and cancellation

Observed frequency table:

| payment_mode | 0 | 1 |
| --- | --- | --- |
| upi | 4684 | 202 |
| card | 1844 | 78 |
| cod | 1664 | 196 |
| wallet | 870 | 30 |

Expected frequency table under independence:

| payment_mode | 0 | 1 |
| --- | --- | --- |
| upi | 4627.6058 | 258.3942 |
| card | 1820.3558 | 101.6442 |
| cod | 1761.6346 | 98.3654 |
| wallet | 852.4038 | 47.5962 |

- H0: Payment mode and cancellation are independent.
- H1: Payment mode and cancellation are associated.
- Test statistic: χ²(3) = 127.99132799
- p-value: 1.4652808e-27
- Significance level: 0.05
- Business interpretation: Reject H0; these synthetic orders show an association. Association does not establish causation because other order and customer conditions may influence both payment choice and cancellation.

### Test 4 — 95% confidence interval for mean delivery time

For training rows, n = 9,568, x̄ = 50.265332 minutes, and s = 12.678247 minutes. The specified x̄ ± 1.96 × s/√n interval is **[50.011291, 50.519374] minutes**.

Interpretation: over repeated samples constructed this way, 95% of such intervals would contain the population mean; it is not a 95% probability statement about a fixed mean.

For Test 1, a Type I error is declaring a clear-versus-rain difference when none exists; a Type II error is failing to detect a real difference.

## Reproduction and scope

The seeded generator output was compared with repository baseline `58d175f39e8a01c9dc5cee9717958afc0f8bb42a`: 22 cells differ across 1 column(s); changed columns: order_value_inr. The full order-ID/value reconciliation is in `reports/partA_generator_reconciliation.md`.

Source data hashes are recorded in `reports/partA_generator_reconciliation.json`; a two-directory test confirms deterministic regeneration. The attached brief lists 193 missing training weather rows, 46 missing test weather rows, and 184 heavy-rain test rows; this run observed 200, 39, and 191, respectively. Statistical test statistics, p-values, confidence limits, and summary tables above are recalculated from this run's data. Worked-example discrepancies remain visible rather than being overwritten.

Run from the repository root in PowerShell: `$env:PYTHONPATH="."; python scripts\partA_clean_and_audit.py`. After intentionally regenerating data, rerun Parts A–E and their verification steps. Every reported numerical result is calculated by the executable pipeline.
