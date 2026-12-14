# Part A — Data foundation and statistical audit

## Dataset overview

The official generator was run with seed 2026 from the repository root. Dimensions and observed columns/keys are calculated from all eight outputs below. This run reports a cancellation rate of 0.0653 across the 12,000 unique generated orders. The attached brief gives 0.0653 as its reference figure; the generator semantics and observed labels are retained rather than adjusted to force agreement.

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
| After stratified split — training | 9,568 | 1,164 |
| After stratified split — test | 2,392 | 273 |
| After training-fitted outlier flag — training | 9,568 | 1,164 |
| After training-fitted outlier flag — test | 2,392 | 273 |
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
| Training | 8,942 | 626 | 9,568 |
| Test | 2,235 | 157 | 2,392 |

## Training-only outlier flags

Training order values gave Q1 = 405.0000, Q3 = 1059.2500, and IQR = 654.2500. Applied fences: -576.3750 and 2040.6250. Flagged rows remain in both files.

| Partition | Rows flagged `is_value_outlier` | Rows retained |
| --- | --- | --- |
| Training | 113 | 9,568 |
| Test | 46 | 2,392 |

## Training-only imputation

Numeric medians and weather mode were learned from `data/train.csv` only and applied unchanged to both partitions. `train.csv` and `test.csv` retain missing cells; the two `_imputed.csv` files have zero missing cells in every column.

| Training-learned value | Imputation value |
| --- | --- |
| distance_km | 3.5500 |
| prep_time_min | 18.2000 |
| rider_load | 2.0000 |
| weather_mode | clear |

| Partition | Missing before imputation | Missing after imputation |
| --- | --- | --- |
| Training | 1,164 | 0 |
| Test | 273 | 0 |

## Dataset merge validation

The imputed training frame was left-joined first to restaurants on `restaurant_id` with `_merge_restaurant`, then to customers on `customer_id` with `_merge_customer` after dropping `customers.city`. The merged result has 9,568 rows; restaurant left-only rows: 0; customer left-only rows: 0. Both assertions passed.

### Mean delivery time, order count, and cancellation rate by city and weather

| city | weather | mean_delivery_time_min | order_count | cancellation_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.8042 | 1379 | 0.0587 |
| Bengaluru | rain | 57.1575 | 433 | 0.0485 |
| Bengaluru | heavy_rain | 65.9500 | 148 | 0.1419 |
| Mumbai | clear | 52.0586 | 1497 | 0.0675 |
| Mumbai | rain | 56.9310 | 423 | 0.0520 |
| Mumbai | heavy_rain | 64.8418 | 182 | 0.1538 |
| Delhi | clear | 51.4950 | 1292 | 0.0573 |
| Delhi | rain | 56.8700 | 400 | 0.0350 |
| Delhi | heavy_rain | 64.9913 | 149 | 0.1544 |
| Hyderabad | clear | 51.3973 | 1255 | 0.0598 |
| Hyderabad | rain | 57.2504 | 341 | 0.0704 |
| Hyderabad | heavy_rain | 66.3717 | 113 | 0.1504 |
| Pune | clear | 51.7239 | 1361 | 0.0507 |
| Pune | rain | 56.9500 | 428 | 0.0678 |
| Pune | heavy_rain | 66.9575 | 167 | 0.1617 |

### Percentage of orders with delivery time above 60 minutes by city

| city | percent_above_60 |
| --- | --- |
| Bengaluru | 30.357143 |
| Mumbai | 30.066603 |
| Delhi | 30.581206 |
| Hyderabad | 27.969573 |
| Pune | 30.470348 |

## NumPy verification

Boolean masks and axis reductions over NumPy arrays from the same imputed training frame reproduce the Pandas per-city percentages and 5 × 3 mean-delivery matrix.

Maximum absolute difference across both comparisons: 7.81597009336e-14; required tolerance: 1e-6.

### NumPy per-city percentage above 60 minutes

| city | percent_above_60 |
| --- | --- |
| Bengaluru | 30.357143 |
| Mumbai | 30.066603 |
| Delhi | 30.581206 |
| Hyderabad | 27.969573 |
| Pune | 30.470348 |

### NumPy mean delivery time (minutes), city × weather

| City | clear | rain | heavy_rain |
| --- | --- | --- | --- |
| Bengaluru | 51.804206 | 57.157506 | 65.950000 |
| Mumbai | 52.058584 | 56.930969 | 64.841758 |
| Delhi | 51.495046 | 56.870000 | 64.991275 |
| Hyderabad | 51.397291 | 57.250440 | 66.371681 |
| Pune | 51.723880 | 56.950000 | 66.957485 |

## Training-only exploratory analysis

### Skewness before and after natural-log transformation

| Variable | Original skewness | Skewness after log |
| --- | --- | --- |
| delivery_time_min | 0.742197 | -0.097698 |
| order_value_inr | 11.179683 | 0.573739 |

### Three strongest numeric correlations with delivery time

Ranked by absolute Pearson correlation on training rows; identifiers and the target are excluded. These are descriptive associations, not a modeling feature list.

| Feature | Pearson correlation |
| --- | --- |
| distance_km | 0.800720 |
| prep_time_min | 0.369187 |
| rider_load | 0.185232 |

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
| Clear | 0.97655036 | 3.43788e-07 | False |
| Rain | 0.96342178 | 8.01813e-10 | False |

Selected comparison: **Mann-Whitney U test (large-sample two-sided approximation, tie and continuity corrected)**. Sample means: clear 52.7084 minutes; rain 56.8852 minutes.

- H0: Clear- and rain-weather delivery-time distributions are equal.
- H1: Clear- and rain-weather delivery-time distributions differ.
- Test statistic: 104460.50000000
- p-value: 6.8710126e-06
- Significance level: 0.05
- Business decision: Reject H0; the observed weather-group difference is statistically detectable, so weather should be considered when setting delivery expectations.

The normality decision selects the test: either sample failing Shapiro-Wilk leads to Mann-Whitney; both must pass for the pooled t-test.

### Test 2 — Delivery time across cities

Selected test: **Kruskal-Wallis test**, following Test 1's normality decision. Training means: Bengaluru: 54.0550 min; Mumbai: 54.1459 min; Delhi: 53.7552 min; Hyderabad: 53.5553 min; Pune: 54.1680 min.

- H0: Delivery-time distributions are equal across the five cities.
- H1: At least one city has a different delivery-time distribution.
- Test statistic: 3.79606228 (chi-square(4))
- p-value: 0.43430877
- Significance level: 0.05
- Business decision: Do not reject H0; this analysis does not provide evidence of a city-level delivery-time difference.

### Test 3 — Payment mode and cancellation

Observed frequency table:

| payment_mode | 0 | 1 |
| --- | --- | --- |
| upi | 4648 | 244 |
| card | 1820 | 97 |
| cod | 1617 | 249 |
| wallet | 857 | 36 |

Expected frequency table under independence:

| payment_mode | 0 | 1 |
| --- | --- | --- |
| upi | 4571.9339 | 320.0661 |
| card | 1791.5776 | 125.4224 |
| cod | 1743.9143 | 122.0857 |
| wallet | 834.5742 | 58.4258 |

- H0: Payment mode and cancellation are independent.
- H1: Payment mode and cancellation are associated.
- Test statistic: χ²(3) = 176.61554386
- p-value: 4.7458597e-38
- Significance level: 0.05
- Business interpretation: Reject H0; these synthetic orders show an association. Association does not establish causation because other order and customer conditions may influence both payment choice and cancellation.

### Test 4 — 95% confidence interval for mean delivery time

For training rows, n = 9,568, x̄ = 53.951139 minutes, and s = 14.611658 minutes. The specified x̄ ± 1.96 × s/√n interval is **[53.658357, 54.243922] minutes**.

Interpretation: over repeated samples constructed this way, 95% of such intervals would contain the population mean; it is not a 95% probability statement about a fixed mean.

For Test 1, a Type I error is declaring a clear-versus-rain difference when none exists; a Type II error is failing to detect a real difference.

## Reproduction and scope

The generator uses the required seeded distance formula `rng.gamma(2.2, 1.9, N)`, clipped to [0.4, 18] and rounded to two decimals. Source-file hashes are recorded in `reports/partA_generator_reconciliation.json`; the reproducibility test compares two isolated runs rather than the pre-correction repository dataset.

The brief's worked sample counts are 193 missing training weather rows, 46 missing test weather rows, and 184 heavy-rain test rows; this run observed 195, 44, and 181, respectively. The formula and seed are retained exactly; the sampled counts are reported as generated. Statistical tests and summary tables are recalculated from this run's data.

Run from the repository root in PowerShell: `$env:PYTHONPATH="."; python scripts\partA_clean_and_audit.py`. After intentionally regenerating data, rerun Parts A–E and their verification steps. Every reported numerical result is calculated by the executable pipeline.
