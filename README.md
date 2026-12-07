# Zomato Order Intelligence Platform

## Running locally vs the live site

Everything graded in this repository (Parts A to E) runs locally with the commands below and requires no hosted site or API key. The hosted AI chatbot is optional. On a plain local run, Gemini and Cloudflare Workers AI are unavailable without server-side credentials; the support assistant uses its built-in fallback, or local Qwen after the model files are downloaded.

**Live working site:** ______________________________________________

For the full offline local assistant, run `PYTHONPATH=. python scripts/setup_local_models.py` once while online (about 1 GB for the three model folders). Set `ZOI_OFFLINE=1` afterward; the FastAPI app, graded scripts, and web static export use only local files and deterministic fallbacks. The optional cross-encoder is `cross-encoder/ms-marco-MiniLM-L-6-v2`.

Part A creates the official synthetic datasets, cleans and audits the orders, makes the shared stratified split, and records the required exploratory and statistical results. Part B trains the delivery-time regressor, cancellation-risk classifier, and neural challenger using that preserved split. Part C implements customer segmentation, anomaly detection, and recommendations. Part D adds support-ticket triage and a guarded retrieval-based policy assistant. Part E adds serving, release gates, monitoring, drift, responsible-AI analysis, documentation, and Docker packaging around Parts A–D.

## Optional capabilities

The core coursework runs without these add-ons. They extend the local project and web app:

| Capability | What it provides | How to use it |
| --- | --- | --- |
| Local language models | Qwen2.5-0.5B-Instruct for answer generation, all-MiniLM-L6-v2 for embeddings, and `cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking. The download is about 1 GB total. | Run `PYTHONPATH=. python scripts/setup_local_models.py` once while online. Set `LOCAL_QWEN_ENABLED=1` to select Qwen and `ZOI_OFFLINE=1` to require local files and disable cloud calls. |
| Provider selection | The chat UI offers Auto, Gemini, Cloudflare Workers AI, and local Qwen; the FastAPI contract also accepts the deterministic extractive stub. The Auto chain tries configured cloud providers, then enabled local Qwen, then the fallback. Responses report provider, model, latency, and fallback status. | Start the FastAPI service and use the provider selector in the chat header. Check `GET /support/providers` for availability. |
| Optional cloud generation | Gemini and Cloudflare Workers AI add hosted text generation. They are not required by scripts, tests, or release gates. | Set `GEMINI_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, and `CLOUDFLARE_API_TOKEN` only in the server environment. `GEMINI_MODEL` and `CLOUDFLARE_AI_MODEL` are optional. Without credentials, those providers are unavailable and the fallback remains active. |
| Vercel server API | The Next.js server routes expose health, model info, predictions, and support without a separate Python service; model artifacts are exported from the saved Python pipelines and checked with a parity fixture. | Import with Root Directory `web`, configure server-only provider variables if desired, and redeploy. Re-export artifacts with `PYTHONPATH=. python web/tools/export_models.py`, then run the web parity tests. |
| Static web export | A static build for GitHub Pages and Capacitor, with a service-worker app shell for offline page loading. | Use `npm run build:static` in `web/`; use the server build `npm run build` for Vercel. Local development proxies `/api/*` to FastAPI. |
| Guarded policy assistant | Input and output checks, retrieval over policy documents, a relevance gate, grounding validation, source ids, and masking of sensitive values. Local deterministic retrieval and answer fallbacks remain available. | Build the local policy index with `PYTHONPATH=. python scripts/partD_build_index.py`; run the Part D tests and API checks described below. |
| Operations and responsible AI | Release gates, API monitoring, drift and fairness checks, model cards, structured prediction logging, and Docker packaging. | See `mlops/`, `docs/`, and the Part E commands below. Offline Docker use can mount `models_local/` and set `ZOI_OFFLINE=1`. |

Keep API credentials out of source control and out of every `NEXT_PUBLIC_*` variable. The frontend's optional local API address is `NEXT_PUBLIC_LOCAL_API_URL` (default `http://127.0.0.1:8000`) and can also be edited in Settings. `ZOI_CORS_ORIGINS` extends the backend's existing allowed origins; it does not replace them.

## Problem and system overview

The project addresses four order-intelligence needs: estimate delivery time, identify cancellation risk, understand customer groups and unusual baskets, and answer support questions from the help-centre policies. It is a reproducible, local-first capstone system; the synthetic data is for coursework and is not production customer data.

```mermaid
flowchart LR
  A[Part A: generated data, cleaning, split] --> B[Part B: ETA, cancellation, neural challenger]
  A --> C[Part C: segments, anomalies, recommendations]
  D[Part D: ticket triage, retrieval, guardrails] --> E[Part E: FastAPI support endpoint]
  B --> E
  E --> M[Release gates, logging, monitoring, drift, fairness]
```

Part B's selected saved models are a Lasso ETA regressor and Logistic Regression cancellation classifier; the cost-selected cancellation threshold is 0.15. The Part D free path uses deterministic ticket, answer and judge fallbacks, TF-IDF dense retrieval, local persistent ChromaDB and hybrid retrieval. Part E exposes both saved prediction pipelines and the guarded Part D assistant through FastAPI. No paid API or hosted service is required.

## Part A scope

The data generator uses seed 2026. Its order-value expression now matches the formula printed in the official capstone brief: clip the per-item price before multiplying by item count. A verification run of that formula still printed a 0.0528 cancellation rate, while the brief states 0.0653; the existing generated data, reports, and models were preserved, so that reference-rate discrepancy remains explicit rather than being tuned or presented as resolved. If intentionally regenerating data, rerun the downstream Part A–E pipeline before relying on saved results. The Part A cleaner applies duplicate removal, string normalization, explicit type correction, and impossible-value removal in that order. Training and test data are split with seed 42 before outlier fences, imputation, EDA, or hypothesis testing. Fences and imputation values are learned from training rows only.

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
.dockerignore
Dockerfile
README.md
requirements.txt
data/
  generate_data.py and generated CSV/JSON files
  train.csv, test.csv, train_imputed.csv, test_imputed.csv
src/
  cleaning.py, statistics.py, features.py, partb_common.py and Part C/D modules
scripts/
  partA_clean_and_audit.py, partB_*.py, partC_customer_intelligence.py
  partD_*.py and partE_verify_gates.py, partE_drift.py
  partE_responsible_ai.py, partE_generate_docs.py
app/
  main.py, model_registry.py, schemas.py, support_assistant.py
mlops/
  pipeline_gates.py, monitoring.py, drift.py, responsible_ai.py
guardrails/
  input_guard.py, output_guard.py
prompts/
  Part D prompts
tests/
  test_partD.py, api_checks.py
reports/
  Part A–D reports, partE_serving_and_responsible_ai.md
  final_project_reproduction.json, final_project_audit.md
  Part E JSON result and verification evidence
experiments/
  experiment_log.csv
docs/
  verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
models/
  eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt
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

The first command regenerates files under `data/`; preserve a copy of the current files before intentionally running it. The second prints the cleaned row count, train/test sizes, outlier flags, imputation status, successful merge checks, maximum Pandas/NumPy difference, four statistical-test results, confidence interval, and the final assertion status. Exact measured results for the committed dataset are in `reports/partA_data_audit.md` and are calculated at execution time rather than copied from reference values.

## Reproduce Part B

Part B consumes the existing Part A outputs; do not rerun the generator when reproducing only Part B. Run from the repository root in PowerShell:

```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe scripts\partB_eta.py
.\.venv\Scripts\python.exe scripts\partB_cancel.py
.\.venv\Scripts\python.exe scripts\partB_neural.py
```

The ETA model selected by the shared validation procedure is Lasso. Its test RMSE is 5.7765 minutes versus the 12.5805-minute mean-baseline RMSE, a measured 54.08% reduction. The cancellation model selected by five-fold PR-AUC is default Logistic Regression; its training OOF cost threshold is 0.15. The neural challenger uses its own validation-selected cost threshold; the held-out comparison and serving recommendation are in the Stage 3 report. Verify canonical LF hashes with `PYTHONPATH=. python scripts/verify_artifact_hashes.py`. Reports, experiment log, model hashes, and the itemized acceptance checklist are under `reports/` and `experiments/`.

## Reproduce Part C

Part C reads the Part A customer, cleaned-order and interactions files. Run from the repository root:

```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe scripts\partC_customer_intelligence.py
```

The verified run selected K=3, scored the 120 injected anomalies, and reduced recommender RMSE from 1.175105 (global baseline) to 1.005450 (item-based). It also ran the Isolation Forest sensitivity sweep and edge-case assertions. Full tables are in `reports/partC_customer_intelligence.md`.

## Dependencies

These direct dependencies are pinned for the completed Parts A–E run. Part D uses ChromaDB 1.5.9, scikit-learn TF-IDF vectors and deterministic fallbacks; no Transformers model packages or weights were installed. Part E uses local FastAPI/Uvicorn. PyTorch uses the CPU-only wheel. No paid APIs or mandatory API keys are used.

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
fastapi==0.142.2
starlette==1.10.0
uvicorn==0.55.0
pydantic==2.14.4
httpx2==2.17.0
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

## Part E — Serving, MLOps, monitoring, and responsible AI

The FastAPI service serves the saved ETA/cancellation models and the actual Part D support assistant. Models and the saved cancellation threshold load once at startup. The free local path uses FastAPI/Uvicorn, the existing deterministic extractive support fallback, TF-IDF and local ChromaDB; no paid APIs or keys are required.

### Part E reproduction
Run from repository root in PowerShell, after installing requirements and building the Part D index. These commands preserve the existing dataset and do not retrain models.
```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\partE_verify_gates.py 2>&1 | Tee-Object -FilePath reports\partE_gate_verification_output.txt
.\.venv\Scripts\python.exe scripts\partE_drift.py 2>&1 | Tee-Object -FilePath reports\partE_drift_console.txt
.\.venv\Scripts\python.exe scripts\partE_responsible_ai.py 2>&1 | Tee-Object -FilePath reports\partE_responsible_ai_console.txt
.\.venv\Scripts\python.exe tests\api_checks.py 2>&1 | Tee-Object -FilePath reports\partE_api_test_output.txt
.\.venv\Scripts\python.exe scripts\partE_generate_docs.py
```

Expected one-line results:
- Gates: all three pass; temporary constant-items case exits nonzero and names items.
- Drift: normal maximum PSI is 0.004488; the controlled shift identifies significant distance drift.
- Responsible AI: computes five-city fairness, oversight policy, model-card metrics and field-level privacy inventory.
- API: all endpoint/input checks pass; five-row API/offline equality is within 1e-9; 200 requests finish with zero errors.
- Documentation: regenerates the Part E report, cards, decisions and verification log from measured outputs.

### API
Order requests require restaurant_id, order_ts, city, items, order_value_inr, distance_km, weather, payment_mode and promo_used. items must be at least 1; weather is clear, rain, or heavy_rain; unexpected fields are rejected. Routes: GET /, /health, /info; POST /predict/eta, /predict/cancel-risk, /support/ask.

Start from repository root:
```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
Invoke-RestMethod http://127.0.0.1:8000/health
```
Expected health body: status is ok. Rebuild the ignored local Chroma index with scripts/partD_build_index.py when absent; until then support discloses degraded status and returns the exact Part D refusal.

### Docker
On a machine with Docker:
```powershell
docker build -t zomato-order-intelligence:part-e .
docker run --rm -p 8000:8000 zomato-order-intelligence:part-e
Invoke-RestMethod http://127.0.0.1:8000/health
```
Docker was unavailable in the verified environment. The Dockerfile is present and the API was run locally with Uvicorn; see docs/verification_log.md.

For offline local models in Docker, mount the downloaded folders with `-v ./models_local:/app/models_local` and set `ZOI_OFFLINE=1` (for example, add `-e ZOI_OFFLINE=1` to `docker run`).

### Results and constraints
Full report: reports/partE_serving_and_responsible_ai.md. Verification evidence, 20 sanitized log lines, model hashes and detailed outputs: docs/verification_log.md. Model cards and decision/risk register: docs/.
The detailed audit matrix is `reports/final_project_audit.md`; the exact 18-step clean-room commands, exit statuses and captured output are in `reports/final_project_reproduction.json`. The temporary project copy reused the existing `.venv` packages; this is not a fresh GitHub clone or an isolated dependency installation.

### Reproduction results

The following are the observed one-line results for the documented commands in order. The detailed stdout/stderr for each step is preserved in the reproduction JSON above.

| Step/command | Observed result |
|---|---|
| `data/generate_data.py` | 12,400 raw orders; 12,000 unique IDs; 400 duplicates; cancellation rate 0.0528; 19,694 interactions; 600 tickets; 18 policies; 16 golden questions. |
| `scripts/partA_clean_and_audit.py` | 11,960 cleaned; 9,568 train / 2,392 test; all Part A assertions passed. |
| `scripts/partB_eta.py` | Lasso RMSE 5.7765 vs baseline 12.5805; 54.08% improvement; saved model reloaded. |
| `scripts/partB_cancel.py` | Logistic Regression selected; threshold 0.15; saved model reloaded; assertions passed. |
| `scripts/partB_neural.py` | Parameter counts matched at 4,481; checkpoint reload maximum difference 0. |
| `scripts/partC_customer_intelligence.py` | Selected K=3; z-score F1 1.0000; item recommender RMSE 1.005450 vs global baseline 1.175105; edge assertions passed. |
| `scripts/partD_ticket_classification.py` | Zero-shot and few-shot accuracy 0.8800; invalid-output rate 0.0000; example text-disjoint assertion passed. |
| First `scripts/partD_build_index.py` | 18 indexed policy chunks; cosine distance; TF-IDF fallback dimension 202; unit-norm validation passed. |
| Second `scripts/partD_build_index.py` | Rebuild/reload retained collection count 18 (no duplicate chunks). |
| `scripts/partD_evaluation.py` | 16 golden questions scored by four retrievers; each measured Hit Rate@3 0.8125 and MRR 0.716146. |
| `python -m unittest tests.test_partD -v` | `OK`; exit status 0. |
| `scripts/partE_verify_gates.py` | Passing gates exit 0; deliberate constant-`items` case exits 1 and names `items`. |
| `scripts/partE_drift.py` | Normal maximum PSI 0.004488; controlled distance PSI 5.983866 and weather PSI 0.237578. |
| `scripts/partE_responsible_ai.py` | DPD 0.025114; equal-opportunity difference 0.132104; selection-rate ratio 0.596446, flagged below 0.80. |
| `tests/api_checks.py` | PASS; 200 requests / zero errors; five ETA and cancel-probability equality differences were 0.0. |
| `scripts/partE_generate_docs.py` | Model cards, decisions, report and verification log regenerated. |
| Live Uvicorn `/health` and `/info` requests | Both returned HTTP 200; health body `{"status":"ok"}`; process stopped. |
| Final docs regeneration after live-server check | Completed; exit status 0. |

### Work status

Parts A–E remain available with their saved data and models. API responses now include confidence values, and optional local/cloud support providers and a Vercel server frontend are included. Deterministic fallbacks remain available when model files, keys, or network access are absent. Current validation results and limitations are recorded in `docs/verification_log.md` and the Part D reports.

## Vercel setup and provider choices

Import this repository into Vercel with **Root Directory = `web`**, then set `GEMINI_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, and `CLOUDFLARE_API_TOKEN` in the server environment. Optional model names are `GEMINI_MODEL` and `CLOUDFLARE_AI_MODEL`; the local API address setting is `NEXT_PUBLIC_LOCAL_API_URL`. Keep all credentials server-side, never in `NEXT_PUBLIC_*` variables. No environment value is needed during the build; redeploy after setting the variables.

To use the providers with FastAPI, set `LOCAL_QWEN_ENABLED=1` after installing `requirements-local-models.txt` and downloading `models_local/`; choose `local_qwen`, `gemini`, `cloudflare`, `stub`, or `auto` in `POST /support/ask`. `auto` tries Gemini, Cloudflare Workers AI, local Qwen, then the built-in extractive answer. Cloud providers need network access and credentials set only in the server environment; missing credentials keep the extractive fallback available.

To regenerate the Vercel model artifacts and the 200-row Python parity fixture after saved models change, run `PYTHONPATH=. python web/tools/export_models.py` from the repository root. It reads the saved pipelines and test rows without changing `models/` or `data/`; commit the generated JSON only after the parity tests pass.
