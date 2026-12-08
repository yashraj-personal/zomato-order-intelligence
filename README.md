# Zomato Order Intelligence

> **Optional UI with live AI routes for checking:** [Visit the deployed website](https://zomato-order-intelligence-yash.vercel.app/). The support chat can use the hosted Gemini and Cloudflare AI providers. If a generated policy answer does not pass grounding checks, the service returns a verified extractive answer instead.

A reproducible capstone project for a synthetic food-delivery platform. It covers data quality, delivery-time and cancellation predictions, customer intelligence, support automation, model serving, monitoring, and responsible-AI checks. The repository contains the analysis code, saved model artifacts, reports, tests, a FastAPI service, and an optional Next.js web interface.

All project records are synthetic. This is an educational decision-support demo, not a connection to Zomato's production systems. Predictions and risk flags should be reviewed by a person before action.

## What the project does

| Area | Capability | Where to look |
|---|---|---|
| Data foundation | Generate, clean, audit, split, and document order data | `data/`, `src/cleaning.py`, `scripts/partA_clean_and_audit.py`, `reports/partA_data_audit.md` |
| Delivery ETA | Train and serve a delivery-time regression model with an empirical prediction interval | `scripts/partB_eta.py`, `models/eta_pipeline.joblib`, `reports/partB_eta_model.md` |
| Cancellation risk | Compare classifiers, calibrate probabilities, select a business-cost threshold, and save a decision model | `scripts/partB_cancel.py`, `models/cancel_pipeline.joblib`, `models/cancel_threshold.json`, `reports/partB_cancel_risk.md` |
| Neural challenger | Train a small PyTorch network and compare it with the cancellation model at the same threshold | `scripts/partB_neural.py`, `models/cancel_mlp.pt`, `reports/partB_neural_challenger.md` |
| Customer intelligence | Segment customers, compare anomaly detectors, and evaluate restaurant recommendations | `scripts/partC_customer_intelligence.py`, `src/segmentation.py`, `src/anomaly_detection.py`, `src/recommender.py`, `reports/partC_customer_intelligence.md` |
| Support assistant | Classify support tickets, retrieve policy text, answer in-scope questions, refuse unsupported questions, and apply input/output guardrails | `app/support_assistant.py`, `src/`, `guardrails/`, `prompts/`, `reports/partD_support_assistant.md` |
| Serving and monitoring | Serve predictions and support responses; check model/data gates, log privacy-safe metrics, measure drift, and document fairness and oversight | `app/`, `mlops/`, `scripts/partE_*.py`, `reports/partE_serving_and_responsible_ai.md` |

## Results at a glance

These are measured results recorded in the repository's reports and artifacts. They are not guarantees of production performance.

| Part | Reported result |
|---|---|
| A — data | 12,400 raw order rows; 12,000 unique order IDs; 11,960 cleaned orders; 9,568 train / 2,392 test rows |
| B — ETA | Lasso test RMSE 5.7765 minutes, compared with a 12.5805-minute training-mean baseline (54.08% lower) |
| B — cancellation | Logistic Regression test average precision 0.20518; positive-class rate 0.05309; saved decision threshold 0.15 |
| B — neural challenger | Test average precision 0.17727 at the same 0.15 threshold; the report compares recall, precision, and accuracy with the tree model |
| C — segmentation | Three customer segments selected (K=3); Dunn index 0.33418 |
| C — anomalies | Z-score is the report's recommended review-queue method on the labelled synthetic anomaly set |
| C — recommendations | Item-based model test RMSE 1.00545 versus 1.17511 for the global-mean baseline |
| D — support | 16/16 expected policy sources, 0 wrong-source answers, and 8/8 out-of-scope refusals in the reported evaluation |
| E — serving | Five API/offline prediction rows matched exactly; the recorded 200-request simulation had 0 errors |

The generated dataset is deterministic, but some observed counts differ from worked examples in the brief. The discrepancy is documented in `reports/partA_data_audit.md` and `reports/partE_serving_and_responsible_ai.md`; the generator was not altered to force those example counts.

## How the system fits together

```text
Synthetic data ──> cleaning and fixed train/test split ──> Parts B and C models/reports
                                                    └──> Part D policy index and assistant
Saved ETA/cancellation models ──> FastAPI routes ──> local client or web interface
Support corpus/prompts/guardrails ──> support route ──> cited, grounded answer or safe fallback
Inference requests ──> privacy-safe JSONL logs and monitoring snapshots
```

The Python FastAPI application is the capstone serving backend. The `web/` directory is an optional Next.js interface with its own `/api` routes for the hosted UI. The web interface exposes live ETA and cancellation predictions, system status, and support chat; customer segmentation, anomaly analysis, and recommendations are presented as saved project results because the current API does not expose live endpoints for them.

## Repository map

```text
app/            FastAPI routes, request schemas, model loading, support assistant
data/           Deterministic generator, synthetic datasets, split data, policy/evaluation sets
docs/           Model cards, decisions, verification log, local-model notes
experiments/    Part B model experiment log
guardrails/     Support input and output safety checks
mlops/          Release gates, monitoring, drift, and responsible-AI calculations
models/         Saved ETA/cancellation pipelines, calibration, threshold, neural checkpoint
prompts/        Ticket, retrieval, answer, guardrail, and judge prompts
reports/        Part A–E results, acceptance checks, fallback disclosures, verification evidence
scripts/        Reproducible Part A–E workflows and artifact checks
src/            Importable cleaning, feature, model, retrieval, and reporting modules
tests/          Python unit, reproducibility, local-model, and API checks
web/            Optional Next.js UI, hosted API routes, and frontend checks
Dockerfile      FastAPI container definition
requirements*.txt  Pinned training, serving, and optional local-model dependencies
```

Important data files include `orders.csv` (raw orders), `train.csv` / `test.csv` (cleaned split), `restaurants.csv`, `customers.csv`, `interactions.csv`, `tickets.csv`, `help_center.json`, `golden_set.json`, `oos_questions.json`, and `anomaly_truth.csv`. All data is synthetic. `refund_issued` is a post-order outcome and is excluded from prediction inputs to avoid leakage.

## Requirements

- Python 3.12 for the analysis pipeline and FastAPI service.
- Node.js/npm for the optional web interface (versions and packages are pinned in `web/package-lock.json`).
- The Python dependencies are pinned in `requirements.txt`. The API-only subset is in `requirements-api.txt`; optional local Qwen/transformer dependencies are in `requirements-local-models.txt`.
- PyTorch is configured for CPU use; CUDA is not required.
- Docker is optional. The Dockerfile builds a deterministic offline retrieval index and exposes a `/health` container health check. The image has not been built in the recorded verification environment because the Docker CLI was unavailable.

The local Qwen, sentence-transformer, and cross-encoder weights are optional and are not included in this checkout. Without them, the project uses documented deterministic, TF-IDF, or hybrid-retrieval fallbacks. These fallbacks are labeled in the reports; no local model-weight result is claimed when the weights were not present.

## Set up and reproduce the project

Run commands from the repository root. A fresh full reproduction can regenerate files under `data/`, `models/`, `reports/`, and `experiments/`; review your working tree before doing so if you have local edits.

### Create the Python environment

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "."
$env:ZOI_OFFLINE = "1"
```

macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=.
export ZOI_OFFLINE=1
```

`ZOI_OFFLINE=1` disables cloud-model paths and forces the documented local fallbacks. Leave it unset only when you intentionally want to use configured cloud providers. Never commit API keys or tokens.

### Run the analysis in dependency order

The Parts share generated data and artifacts, so run them in order:

```text
python data/generate_data.py
python scripts/partA_clean_and_audit.py
python scripts/partB_eta.py
python scripts/partB_cancel.py
python scripts/partB_neural.py
python scripts/partC_customer_intelligence.py
python scripts/partD_build_index.py
python scripts/partD_ticket_classification.py
python scripts/partD_evaluation.py
python scripts/partD_novel_guard_eval.py
python scripts/partD_real_model_evaluation.py
python scripts/partE_verify_gates.py
python scripts/partE_drift.py
python scripts/partE_responsible_ai.py
python -m unittest discover -s tests -v
python tests/api_checks.py
python scripts/partE_uvicorn_smoke.py
python scripts/verify_artifact_hashes.py
python scripts/partE_generate_docs.py
```

The generator uses seed 2026; most analysis and model scripts use seed 42. Reports, console captures, and JSON result files under `reports/` preserve the measured outputs and document where a fallback was used.

## Run the FastAPI service

The checked-in prediction pipelines are under `models/`. Build or refresh the ignored local Chroma index before serving policy retrieval:

```powershell
$env:PYTHONPATH = "."
$env:ZOI_OFFLINE = "1"
python scripts/partD_build_index.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The service loads saved models once at startup. If the support index is unavailable, the API reports degraded support status and returns its safe refusal rather than claiming retrieval succeeded.

### API routes

| Method and route | Purpose |
|---|---|
| `GET /` | Welcome payload |
| `GET /health` | Required prediction-model health |
| `GET /info` | Model names, versions, features, threshold, and support status |
| `GET /support/providers` | Provider availability without exposing credential values |
| `POST /predict/eta` | Delivery-time estimate and model version |
| `POST /predict/cancel-risk` | Cancellation probability, saved-threshold flag, and model version |
| `POST /support/ask` | Policy-grounded support answer, source IDs, provider, and guardrail details |

The prediction request uses `restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `weather`, `payment_mode`, and `promo_used`. Invalid, incomplete, or extra fields return HTTP 422.

Example requests:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/info
curl -X POST http://127.0.0.1:8000/predict/eta \
  -H 'Content-Type: application/json' \
  -d '{"restaurant_id":101,"order_ts":"2026-04-15T19:30:00","city":"Bengaluru","items":3,"order_value_inr":620,"distance_km":2.4,"weather":"clear","payment_mode":"upi","promo_used":0}'
curl -X POST http://127.0.0.1:8000/support/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How long does a pre-acceptance cancellation refund take?","provider":"stub"}'
```

The API writes allowlisted, input-free inference summaries to `logs/predictions.jsonl` for ETA, cancellation, and support requests. The log schema omits request bodies, order/customer IDs, and support text. The `logs/` directory is gitignored.

## Optional web interface

The hosted app is linked at the top of this README. It is a demonstration and inspection UI, not a replacement for the analysis reports or the FastAPI contract. Hosted support uses server-side provider credentials; credentials must never be exposed through `NEXT_PUBLIC_*` variables or committed to Git. Provider availability can change, and policy answers use a verified extractive fallback if generated text fails grounding checks.

To run the interface locally, start FastAPI on port 8000 first, then in another terminal:

```powershell
Set-Location .\web
npm ci
if (!(Test-Path .env.local)) { Copy-Item .env.example .env.local }
npm run dev
```

Open `http://localhost:3000`. The default `NEXT_PUBLIC_API_BASE_URL=/api` keeps browser requests on the Next.js origin. In development, `/api/*` is proxied to FastAPI at `127.0.0.1:8000`. To deploy the UI on Vercel, use `web/` as the project root and keep `NEXT_PUBLIC_API_BASE_URL=/api`. Set `GEMINI_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, and `CLOUDFLARE_API_TOKEN` only in Vercel's server environment. Optional model selectors are `GEMINI_MODEL` and `CLOUDFLARE_AI_MODEL`; never expose credentials through `NEXT_PUBLIC_*` variables.

Frontend checks, run from `web/`:

```bash
npm ci
npm run lint
npm run typecheck
npm test
npm run build
```

The frontend includes TypeScript parity artifacts for ETA and cancellation predictions; the test suite checks 200 saved Python fixtures for parity.

## Docker

Build and run the FastAPI image from the repository root:

```bash
docker build -t zomato-order-intelligence .
docker run --rm -p 8000:8000 -e ZOI_OFFLINE=1 zomato-order-intelligence
```

The Dockerfile creates the support index with `ZOI_OFFLINE=1` during image construction to avoid model downloads and keep the retrieval fallback deterministic. This setting is scoped to the build step; runtime provider behavior remains controlled by runtime environment variables. Docker health checks call `GET /health`. The current verification record includes a passing local Uvicorn smoke check; it does not claim a Docker image build or container run.

## Responsible use and known limits

- All rows, customer profiles, orders, ratings, tickets, and policy examples are synthetic; no real Zomato data or policy system is involved.
- ETA intervals are empirical training-only intervals, not per-order confidence guarantees. Cancellation decisions use the saved threshold of 0.15; a flag is a review signal, not proof an order will cancel.
- The five-city fairness report flags a selection-rate ratio below 0.80 and has sparse positive counts per city. The report recommends human review and treats the synthetic estimates as unstable; no city-specific thresholds are applied.
- The project uses a deterministic support fallback when local model weights are unavailable or a generated answer fails validation. The web UI may use hosted AI providers when configured; model responses remain subject to retrieval grounding and guardrails.
- Customer segmentation, anomaly results, and restaurant recommendations are historical/offline analyses in the current web UI. They are not live API predictions.
- The dataset generator's measured weather counts differ from worked examples in the brief; this is documented rather than adjusted after the fact.
- The Dockerfile is present and includes an image health check, but image build/run evidence is not available because Docker was not installed in the recorded environment.

See `reports/`, `docs/verification_log.md`, and `reports/final_project_audit.md` for detailed methods, per-part results, verification logs, and limitations.
