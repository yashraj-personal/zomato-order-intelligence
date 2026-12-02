# Zomato Order Intelligence Platform

Part A creates the official synthetic datasets, cleans and audits the orders, makes the shared stratified split, and records the required exploratory and statistical results. The project is being completed in order; **only Part A is implemented in this checkout so far.**

## Part A scope

The data generator is the script printed in the official capstone brief, preserved without logic or seed changes. It uses seed 2026. The Part A cleaner applies duplicate removal, string normalization, explicit type correction, and impossible-value removal in that order. Training and test data are split with seed 42 before outlier fences, imputation, EDA, or hypothesis testing. Fences and imputation values are learned from training rows only.

The existing local `.venv` was preserved and not modified. It uses Python 3.12.10, NumPy 2.5.5, and pandas 3.1.2. Part A's statistical-test calculations use small self-contained implementations and the Python standard library, so no extra package is needed for this Part.

## Orders data dictionary

| File | Columns and meaning |
| --- | --- |
| `orders.csv` (raw, deliberately dirty) | `order_id` identifier; `customer_id` joins to `customers.csv`; `restaurant_id` joins to `restaurants.csv`; `order_ts` order time stored in `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM` formats; `city` includes mixed case, spaces, and the spelling `Bangalore`; `items` basket item count; `order_value_inr` basket value in INR, sometimes text such as `INR 1,240`; `distance_km` restaurant-to-customer distance; `prep_time_min` preparation time; `rider_load` orders already assigned to the rider; `weather` is `clear`, `rain`, `heavy_rain`, or text `NA`; `payment_mode`; `promo_used` (0/1); `delivery_time_min` ETA target for Part B Stage 1; `cancelled` (0/1) cancellation target for Part B Stage 2; `refund_issued` (0/1), recorded after the order outcome. |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, and `price_tier` (1 to 3). |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share`; the behavioral columns reflect three hidden segments for Part C. |
| `anomaly_truth.csv` | `order_id` for the 120 orders whose baskets were changed to 25–39 items and INR 14,000–40,000; reserved for Part C detector scoring. |
| `interactions.csv` | `user_id`, `restaurant_id`, and `rating` (1 to 5); a separate ratings panel, whose `user_id` is not the customer ID. |
| `tickets.csv` | `ticket_id`, ticket `text`, and one of six categories: `delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, or `account`. |
| `help_center.json` | 18 policy records with `doc_id` and `text`. |
| `golden_set.json` | 16 retrieval questions with their expected `doc_id`. |

## Layout

```text
.gitignore
README.md
requirements.txt
data/
  generate_data.py
  restaurants.csv, customers.csv, orders.csv
  anomaly_truth.csv, interactions.csv, tickets.csv
  help_center.json, golden_set.json
  train.csv, test.csv, train_imputed.csv, test_imputed.csv
src/
  __init__.py
  cleaning.py
  statistics.py
  partA_reporting.py
scripts/
  partA_clean_and_audit.py
reports/
  partA_data_audit.md
web/                 separate Next.js project; not changed by Part A
```

## Environment setup

For a fresh Python 3.12 checkout, create and activate a project environment, then install the pinned Part A requirements. In this supplied checkout, the already-existing `.venv` was used as-is.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Reproduce Part A

Run these commands from the repository root in PowerShell, in order. The generator's self-report is calculated each run; this local run produced 12,400 raw order rows, 12,000 unique order IDs, 400 exact duplicates, 240 restaurants, 1,800 customers, 19,694 interactions, 600 tickets, 18 policy documents, and 16 golden questions. The generator printed a clean-order cancellation rate of 0.0528 here; the brief lists 0.0653 as its reference. The official generator is unchanged, and the measured value is retained.

```powershell
.\.venv\Scripts\python.exe data\generate_data.py
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe scripts\partA_clean_and_audit.py
```

The first command prints generated record counts. The second prints the cleaned row count, train/test sizes, outlier flags, imputation status, successful merge checks, maximum Pandas/NumPy difference, four statistical-test results, confidence interval, and the final assertion status. Exact measured results are in `reports/partA_data_audit.md` and are calculated at execution time rather than copied from reference values.

## Dependencies

The pinned versions below match the packages already present in the preserved local environment. Parts B–E dependencies are not claimed as installed or completed.

```text
numpy==2.5.5
pandas==3.1.2
```

## Work status

The repository currently implements Part A only. Parts B, C, D, and E have not been started. No commit or push was made. The `/web` project and the existing `.venv` were left intact.