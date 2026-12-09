# Zomato Order Intelligence

This capstone builds a local food-delivery Order Intelligence Platform from synthetic data: delivery-time regression, cancellation-risk classification with a neural challenger, customer segmentation, anomaly detection, restaurant recommendation, a retrieval-grounded support assistant, and a served API with monitoring and responsible-AI checks.

## Project links

- **Live web app:** [https://zomato-order-intelligence-yash.vercel.app/](https://zomato-order-intelligence-yash.vercel.app/)
- **GitHub repository:** [https://github.com/yashraj-personal/zomato-order-intelligence](https://github.com/yashraj-personal/zomato-order-intelligence)

The web app is an interactive demonstration of the project's saved analysis and prediction/support services. It is not a production Zomato service, and its training data is synthetic.

## Results at a glance

All figures are generated from the current datasets or measured result artifacts. The seeded generator follows the capstone formula; reproducibility is checked against the committed data, and differences from the brief's worked examples are reported explicitly.

| Part | Measured result |
|---|---|
| A — data | 12,400 raw rows / 12,000 unique order IDs; unique-order cancellation share 5.2833%; 0 changed `order_value_inr` cells versus the repository baseline; 9,568/2,392 train/test rows |
| A — reference differences | Weather missing: 200 train and 39 test; heavy rain in test: 191. The brief examples are 193, 46, and 184. |
| B — ETA | Lasso: test RMSE 5.7765 min versus training-mean baseline 12.5805 min (54.08% lower) |
| B — cancellation | LogisticRegression: test PR-AUC 0.20518 versus positive rate 0.05309; threshold 0.15; test cost INR 5198.58/1,000 |
| B — neural challenger | Same Stage 2 threshold 0.15; neural PR-AUC/recall/precision/accuracy 0.17727/0.98425/0.05768/0.14548 (Stage 2 and neural results are in `reports/partB_neural_challenger.md`) |
| C — segmentation | Selected K=3; Dunn index 0.33418249 |
| C — anomaly detection | Z-score is the reported deployment recommendation; the full detector comparison is in `reports/partC_customer_intelligence.md` |
| C — recommender | Test RMSE: global mean 1.175105; item-based 1.005450 |
| D — retrieval/support | dense HitRate@3 0.9375, MRR 0.9437; 16/16 expected-source answers, 0 wrong-source answers, 8/8 OOS refusals; selected threshold 0.45, combined behaviour 1.0000 |
| E — API and gates | 5 API/offline rows matched (max ETA and cancellation deltas 0.0e+00/0.0e+00); 200 simulated requests, 0 errors; passing release-gate exit 0, deliberate failing exit 1 |
| E — monitoring/fairness | Normal max PSI 0.004488; shifted distance/weather PSI 5.983866/0.237578; city selection-rate ratio 0.5964 (flagged below 0.80) |
| B — artifact size | Largest file in `models/`: `cancel_mlp.pt` at 24,565 bytes; all saved model artifacts are below 25 MB. |

## Stack and local fallbacks

Python 3.12 is required. The pinned stack includes NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, XGBoost 3.4.1, SHAP 0.54.1, FastAPI 0.142.2, PyTorch 2.15.0+cpu (CPU), and ChromaDB 1.5.9. Install the listed requirements; use the CPU-only PyTorch wheel, with no CUDA setup. On Intel macOS, set `OMP_NUM_THREADS=1` if OpenMP libraries conflict.

| Component | Current local path |
|---|---|
| Ticket triage and answer generation | Local Qwen weights loaded and evaluated on CPU. |
| Retrieval embeddings | Local MiniLM embeddings were used. |
| Reranking | Local cross-encoder reranking was used. |
| Container | `Dockerfile` and build context are present; Docker CLI was unavailable, so no image build/run is claimed. |

The measured Part A–E results below describe the committed local evaluation artifacts; the hosted UI may use configured server-side providers for support responses. Optional local weights are installed with `python -m pip install -r requirements-local-models.txt` followed by `python scripts/setup_local_models.py`; the evaluation is `python scripts/partD_real_model_evaluation.py`. Qwen falls back when available physical memory is below 4 GiB.

## Web app features

The Next.js app lives in `web/` and is deployed at the live link above. Navigation works on desktop and mobile, supports light/dark appearance, and includes installable-app metadata. The main screens are:

| Screen | What it does |
|---|---|
| `/` — Overview | Summarizes the project and current saved results; lets users rearrange or hide dashboard widgets and check service/provider availability. |
| `/eta` — Delivery time | Validates an order form, requests an ETA prediction, and displays the estimate and model information. Users can reset, copy, or download the result. |
| `/cancellation` — Cancellation risk | Submits order details to the cancellation classifier and presents the estimated risk with the model's configured decision threshold. |
| `/insights` — Customer intelligence | Shows saved segmentation, anomaly, and recommendation analysis with report export. These are project results, not live recomputations from the deployed site. |
| `/support` — AI support | Answers policy questions using available configured support providers, displays provider status, and supports selecting a route, retrying, clearing, and copying conversation content. Unsupported questions can be refused. |
| `/settings` — System health and settings | Checks API health and model metadata, lets users configure/test an API base URL, search and copy route paths, and view available model/provider status. |

The browser calls same-origin Next.js routes under `/api`; those routes use the deployed server configuration. The local development proxy forwards them to FastAPI at `127.0.0.1:8000`. Keep provider credentials server-side. If a cloud provider is not configured, support can report it unavailable or use the documented fallback; the app does not imply a cloud response was used when it was not.

### Web API routes

| Method and path | Purpose |
|---|---|
| `GET /api` | Service overview. |
| `GET /api/health` | Health status. |
| `GET /api/info` | Loaded model and feature metadata. |
| `GET /api/support/providers` | Available support-provider status. |
| `POST /api/predict/eta` | Validate order features and return delivery-time estimate. |
| `POST /api/predict/cancel-risk` | Validate order features and return cancellation risk. |
| `POST /api/support/ask` | Validate a question and return a grounded support response or safe refusal. |

The local FastAPI service exposes the same seven route paths without the `/api` prefix. The Insights page displays committed reports because no live monitoring or recomputation endpoint is exposed for those analyses.

## Repository layout

```text
data/          Synthetic source files, Part A splits, and Part D evaluation sets
src/           Importable cleaning, features, models, retrieval, and reporting modules
scripts/       Reproducible Part A–E entry points and artifact checks
reports/       Generated metrics, audit tables, and fallback disclosures
experiments/   Part B experiment log
models/        Saved prediction models, threshold, calibration, and neural checkpoint
prompts/       Triage, answer, retrieval-expansion, guard, and judge prompts
web/           Next.js frontend, same-origin API routes, parity fixtures, and frontend checks
app/           FastAPI app, schemas, and model loading
guardrails/    Support input and output checks
mlops/         Release gates, metrics, responsible AI, and drift checks
tests/         Unit, reproducibility, local-model, and API checks
docs/          Model cards, decisions, and verification evidence
logs/          Runtime JSONL prediction log; gitignored and created on request
chroma_store/  Rebuildable local Chroma index; gitignored
```

## Data dictionary

`orders.csv` is the raw generated order table. It has 12,400 rows, including duplicate order rows; cleaning retains 12,000 unique order IDs.

| `orders.csv` column | Meaning |
|---|---|
| `order_id` | Synthetic order identifier. |
| `customer_id` | Key joining to `customers.csv`. |
| `restaurant_id` | Key joining to `restaurants.csv`. |
| `order_ts` | Order timestamp, with two source text formats. |
| `city` | Synthetic city; raw text includes case, whitespace, and Bangalore spelling variation. |
| `items` | Basket item count. |
| `order_value_inr` | Order value in INR; raw text may include currency formatting. |
| `distance_km` | Restaurant-to-customer distance. |
| `prep_time_min` | Restaurant preparation time. |
| `rider_load` | Rider's existing assigned-order count. |
| `weather` | `clear`, `rain`, `heavy_rain`, or raw missing marker. |
| `payment_mode` | Synthetic payment method. |
| `promo_used` | Binary promotion indicator. |
| `delivery_time_min` | Delivery duration; Part B Stage 1 target. |
| `cancelled` | Binary cancellation outcome; Part B Stage 2 target. |
| `refund_issued` | Synthetic post-order refund outcome; excluded from prediction inputs. |

Other data files: `restaurants.csv` has restaurant attributes; `customers.csv` has customer-behaviour aggregates; `interactions.csv` is a user/restaurant rating panel; `tickets.csv` contains synthetic triage tickets; `help_center.json` contains the policy corpus; `golden_set.json` maps 16 questions to expected policy IDs; `oos_questions.json` has near- and far-domain unsupported prompts; `anomaly_truth.csv` identifies injected anomalous order IDs; `train.csv` and `test.csv` are the stratified cleaned partitions with the outlier flag and source missingness retained; `train_imputed.csv` and `test_imputed.csv` apply training-fitted imputers; `partD_human_review_template.json` stores the eight current answer snapshots and user ratings; `partD_human_review.json` is a legacy file and is accepted only if its ratings match exact current snapshots.

## Reproduce from a fresh clone

Use Python 3.12, install the pinned requirements, and run commands from the repository root. On macOS, set `OMP_NUM_THREADS=1` if the local OpenMP runtime conflicts. The data generator uses its required seed 2026; analysis and model scripts use seed 42.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=.
export ZOI_OFFLINE=1
```

Run in order because regenerated Part A files feed the downstream parts:

```bash
PYTHONPATH=. python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
PYTHONPATH=. python scripts/partB_eta.py
PYTHONPATH=. python scripts/partB_cancel.py
PYTHONPATH=. python scripts/partB_neural.py
PYTHONPATH=. python scripts/partC_customer_intelligence.py
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_ticket_classification.py
PYTHONPATH=. python scripts/partD_evaluation.py
PYTHONPATH=. python scripts/partD_novel_guard_eval.py
PYTHONPATH=. python scripts/partD_real_model_evaluation.py
PYTHONPATH=. python scripts/partE_verify_gates.py
PYTHONPATH=. python scripts/partE_drift.py
PYTHONPATH=. python scripts/partE_responsible_ai.py
PYTHONPATH=. python -m unittest discover -s tests -v
PYTHONPATH=. python tests/api_checks.py
PYTHONPATH=. python scripts/partE_uvicorn_smoke.py
PYTHONPATH=. python scripts/verify_artifact_hashes.py
PYTHONPATH=. python scripts/partE_generate_docs.py
```

Expected measured completion summaries from this run:

| Stage | Expected result |
|---|---|
| Part A | 11,960 cleaned orders; 9,568 train / 2,392 test; all assertions pass. |
| ETA | Lasso test RMSE 5.7765 min; baseline 12.5805 min. |
| Cancellation | Test PR-AUC 0.20518; saved threshold 0.15; reloaded pipeline assertion passes. |
| Neural challenger | Same threshold 0.15; test PR-AUC 0.17727; checkpoint reload assertion passes. |
| Part C | K=3; item-based recommender RMSE 1.005450, below global-mean 1.175105. |
| Part D | Local CPU model evaluation completed; Direct grounded Qwen answers: 1/16; Qwen policy-ID selections rendered from saved text: 13/16; exact policy-fragment resolutions: 1/16; exact policy-ID lookups: 1/16; deterministic answer fallbacks: 0/16; judge overlap fallbacks: 16/16. Qwen judge output was invalid in 16/16 cases; the deterministic overlap judge supplied those values, so no Qwen-judge scores are claimed. See `reports/partD_support_assistant_real_models.md` for component paths and fallback reasons. 16/16 expected sources; 8/8 OOS refusals; combined rate 1.0000. |
| Release gates | Passing run exits 0; deliberate constant-feature failure exits 1 with `items` named. |
| API and tests | API/offline deltas are 0.0e+00/0.0e+00; 200 requests / 0 errors; unit-suite record: 36 tests. |
| Artifacts/docs | Eight generated-source hashes and normalized train/calibration hashes verify; reports and docs regenerate from current result files. |

The reproducibility test regenerates the eight source datasets in two isolated directories and compares hashes. Rebuild the Chroma store with `PYTHONPATH=. python scripts/partD_build_index.py`. The human-review template preserves ratings only when all reviewed answer and source snapshots still match.

Optional local-model evaluation downloads open-source weights into ignored `models_local/` and checks all three CPU model paths:

```bash
python -m pip install -r requirements-local-models.txt
python scripts/setup_local_models.py
python scripts/partD_real_model_evaluation.py
```

Qwen evaluation requires at least 4 GiB of currently available physical memory; otherwise it uses the deterministic fallback and records the reason. No downloaded model weights are committed.

## Run the API

Build the saved models and Part D index first. Start the local service with:

```bash
PYTHONPATH=. ZOI_OFFLINE=1 python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The seven routes are `GET /`, `GET /health`, `GET /info`, `GET /support/providers`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask`. Check the service and submit valid local requests:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/info
curl http://127.0.0.1:8000/support/providers
curl -X POST http://127.0.0.1:8000/predict/eta -H 'Content-Type: application/json' -d '{"restaurant_id":101,"order_ts":"2026-04-15T19:30:00","city":"Bengaluru","items":3,"order_value_inr":620,"distance_km":2.4,"weather":"clear","payment_mode":"upi","promo_used":0}'
curl -X POST http://127.0.0.1:8000/predict/cancel-risk -H 'Content-Type: application/json' -d '{"restaurant_id":101,"order_ts":"2026-04-15T19:30:00","city":"Bengaluru","items":3,"order_value_inr":620,"distance_km":2.4,"weather":"clear","payment_mode":"upi","promo_used":0}'
curl -X POST http://127.0.0.1:8000/support/ask -H 'Content-Type: application/json' -d '{"question":"How long does a pre-acceptance cancellation refund take?","provider":"stub"}'
```

Invalid inputs return HTTP 422 (for example, `items` below 1, an unsupported weather value, a missing required field, or an extra field). Prediction logs are written to the gitignored `logs/predictions.jsonl`; successful prediction records include generated request IDs, hashed transformed feature vectors, confidence values and their meanings, and no request bodies, source IDs, or support text. ETA uncertainty is a training-only empirical interval, not an instance confidence score. Cancellation decision confidence uses an out-of-fold-trained calibration map.

The Dockerfile can be exercised with `docker build -t zomato-order-intelligence .` and `docker run --rm -p 8000:8000 -e ZOI_OFFLINE=1 zomato-order-intelligence`. Docker was unavailable during this audit, so these commands and the image are not reported as verified; the local Uvicorn smoke test passed.

## Method summary

- **Part A:** remove exact duplicate rows, normalize strings/cities, parse currency and both date formats explicitly, remove impossible item/distance values, then split 80/20 with seed 42 stratified by cancellation. Outlier fences, imputation, EDA, and hypothesis tests are fit or computed from training data only; the test split is only transformed/evaluated.
- **Part B:** all three models use the same Part A split. ETA selection uses validation/CV RMSE and reports held-out RMSE against the training-mean baseline. Cancellation compares five approaches with stratified CV, selects on mean PR-AUC, chooses its threshold from training out-of-fold predictions using false-negative cost INR 120 and false-positive cost INR 15, and reports SHAP checks. The PyTorch 64/32-unit network uses training-only validation for early stopping and is evaluated at the unchanged Stage 2 threshold.
- **Part C:** standardize four customer behavior fields for K-Means/PCA; score anomaly detectors against truth only after unsupervised fitting; fit item similarities and user means on training ratings and keep held-out ratings for RMSE. Recommendations exclude restaurants the user already rated.
- **Part D:** local Qwen triage, metadata-filterable Chroma cosine retrieval, BM25 and k=60 reciprocal-rank fusion, MiniLM embeddings and cross-encoder retrieval when available. Direct grounded Qwen answers: 1/16; Qwen policy-ID selections rendered from saved text: 13/16; exact policy-fragment resolutions: 1/16; exact policy-ID lookups: 1/16; deterministic answer fallbacks: 0/16; judge overlap fallbacks: 16/16. Qwen judge output was invalid in 16/16 cases; the deterministic overlap judge supplied those values, so no Qwen-judge scores are claimed. The deterministic, TF-IDF, and hybrid-only fallbacks remain available and are labeled. The eight human ratings apply only to their exact deterministic-baseline answer snapshots.
- **Part E:** load saved pipelines once, reuse their embedded `build_features` transform, compare API with offline predictions, run data/model/output gates, log allowlisted summaries, monitor PSI and request metrics, and report city fairness, privacy decisions, model cards, oversight bands and risks.

## Limitations and responsible AI

All records are synthetic. The seeded generator's current unique-order cancellation share and weather counts differ from worked figures in the brief; see `reports/partA_data_audit.md` and `reports/partE_serving_and_responsible_ai.md`. Direct grounded Qwen answers: 1/16; Qwen policy-ID selections rendered from saved text: 13/16; exact policy-fragment resolutions: 1/16; exact policy-ID lookups: 1/16; deterministic answer fallbacks: 0/16; judge overlap fallbacks: 16/16. Qwen judge output was invalid in 16/16 cases; the deterministic overlap judge supplied those values, so no Qwen-judge scores are claimed. Docker was not verified. City slices have only 21–31 positive test cases, and the selection-rate ratio is below 0.80; treat fairness estimates as unstable and use human review. Never load model files from untrusted sources.

## Version control

This checkout uses the single `main` branch. Part B results are recorded in `experiments/experiment_log.csv`; reports identify measured results and limitations. Review the final audit for the genuine commit count and calendar-day requirement status.
