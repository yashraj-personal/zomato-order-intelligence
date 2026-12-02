# Zomato Order Intelligence Platform

Part A creates the official synthetic datasets, cleans and audits the orders, makes the shared stratified split, and records the required exploratory and statistical results. Part B trains the delivery-time regressor, cancellation-risk classifier, and neural challenger using that preserved split. Part C implements customer segmentation, anomaly detection, and recommendations. Part D adds support-ticket triage and a guarded retrieval-based policy assistant. Part E has not been started.

## Part A scope

The data generator is the script printed in the official capstone brief, preserved without logic or seed changes. It uses seed 2026. The Part A cleaner applies duplicate removal, string normalization, explicit type correction, and impossible-value removal in that order. Training and test data are split with seed 42 before outlier fences, imputation, EDA, or hypothesis testing. Fences and imputation values are learned from training rows only.

The existing local `.venv` was preserved in place. Part B dependencies were installed into it without changing NumPy 2.5.5 or pandas 3.1.2. Part A's statistical-test calculations use small self-contained implementations and the Python standard library.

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
  help_center.json, golden_set.json, oos_questions.json, partD_human_review.json
  train.csv, test.csv, train_imputed.csv, test_imputed.csv
src/
  __init__.py
  cleaning.py
  statistics.py
  partA_reporting.py
  features.py
  partb_common.py
  ticket_classifier.py, embeddings.py, retrieval.py, rag_pipeline.py, partd_eval_support.py, partd_report.py
scripts/
  partA_clean_and_audit.py
  partB_eta.py
  partB_cancel.py
  partB_neural.py
  partC_customer_intelligence.py
  partD_ticket_classification.py, partD_build_index.py, partD_evaluation.py
app/
  support_assistant.py
guardrails/
  input_guard.py, output_guard.py
prompts/
  triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
tests/
  test_partD.py
reports/
  partA_data_audit.md
  partB_eta_model.md
  partB_cancel_risk.md
  partB_neural_challenger.md
  partB_acceptance_checklist.md
  partD_support_assistant.md and Part D evaluation JSON files
experiments/
  experiment_log.csv
models/
  eta_pipeline.joblib
  cancel_pipeline.joblib
  cancel_threshold.json
  cancel_mlp.pt
web/                 separate Next.js project; left untouched
```

## Environment setup

For a fresh Python 3.12 checkout, create and activate a project environment, then install the pinned requirements. The CPU-only PyTorch wheel is selected from the official CPU wheel index declared in `requirements.txt`.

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

## Reproduce Part B

Part B consumes the existing Part A outputs; do not rerun the generator when reproducing only Part B. Run from the repository root in PowerShell:

```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe scripts\partB_eta.py
.\.venv\Scripts\python.exe scripts\partB_cancel.py
.\.venv\Scripts\python.exe scripts\partB_neural.py
```

The ETA model selected by the shared validation procedure is Lasso. Its test RMSE is 5.7765 minutes versus the 12.5805-minute mean-baseline RMSE, a measured 54.08% reduction. The cancellation model selected by five-fold PR-AUC is default Logistic Regression; its training OOF cost threshold is 0.15. The neural challenger was evaluated at that same threshold; the measured comparison and serving recommendation are in the Stage 3 report. Reports, experiment log, model hashes, and the itemized acceptance checklist are under `reports/` and `experiments/`.

## Dependencies

These direct dependencies are pinned for the completed Parts A–D run. Part D uses ChromaDB 1.5.9, scikit-learn TF-IDF vectors, and Python standard-library tests; no Transformers model packages or weights were installed.

```text
numpy==2.5.5
pandas==3.1.2
scipy==1.18.1
scikit-learn==1.9.1
xgboost==3.4.1
imbalanced-learn==0.14.2
shap==0.54.1
joblib==1.6.0
threadpoolctl==3.6.0
torch==2.15.0+cpu
chromadb==1.5.9
```

## Reproduce Part D

Run these commands from the repository root in PowerShell. Running the index builder twice confirms that records are upserted without duplicates.

```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe scripts/partD_ticket_classification.py
.\.venv\Scripts\python.exe scripts/partD_build_index.py
.\.venv\Scripts\python.exe scripts/partD_build_index.py
.\.venv\Scripts\python.exe scripts/partD_evaluation.py
.\.venv\Scripts\python.exe -m unittest tests.test_partD -v
```

### Part D model and fallback path

This run uses the permitted deterministic ticket-classification stub, extractive answer stub, overlap judge, TF-IDF dense-retrieval fallback (202 dimensions), and the permitted cross-encoder fallback that exactly preserves the hybrid RRF ranking. Transformers and sentence-transformers were not present and no model weights were cached; the existing system drive had about 596 MB free when Part D began. The report labels these choices as fallbacks and includes measured results. The Chroma index persists in `chroma_store/`, which remains gitignored.

## Work status

Parts A, B, and C are implemented and verified. Part D is implemented and verified; its acceptance report is `reports/partD_support_assistant.md`. Part E has not been started. The `/web` project was not changed. The existing `.venv` was preserved and gained the pinned ChromaDB dependency for Part D.