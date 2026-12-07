# Part E verification log

## Environment and preservation
- Branch: main. Python 3.12.10 from the existing .venv.
- NumPy 2.5.5; pandas 3.1.2; scikit-learn 1.9.1; FastAPI 0.142.2; Starlette 1.10.0; Uvicorn 0.55.0; Pydantic 2.14.4; Torch 2.15.0+cpu; ChromaDB 1.5.9.
- pip check: No broken requirements found.
- Existing .venv retained. FastAPI and Starlette installed there. No model retraining or data regeneration.
- web/ was not modified; it was already untracked before Part E.
- Docker probe: docker --version: Docker CLI is not installed or available on PATH.

| Saved model | Bytes | Version |
|---|---:|---|
| ETA pipeline | 3489 | sha256:3c6fedb726ed3863ac7190fdee001513fbed65366c14786bbaff936f4c8a242f |
| Cancellation pipeline | 3704 | sha256:4e0442883071ff130f2b9ef79585e6659ba2e6465e68acb2fa7f99ae814a384c |

## Release gates
Command from repository root:
```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\partE_verify_gates.py 2>&1 | Tee-Object -FilePath reports\partE_gate_verification_output.txt
```

Passing run, exit 0:
```text
[DATA GATE] PASS
  [PASS] expected schema and column count: expected 17 documented columns; observed 17; exact_order_match=True
  [PASS] binary cancelled target: observed target values=['0', '1']
  [PASS] no constant model predictor: constant=[]; missing=[]
  [PASS] minority-class share threshold: observed=0.052885; configured_minimum=0.050000
  [PASS] saved-pipeline imputation removes missing transformed values: ETA transformed shape=(9568, 33); finite=True; cancellation transformed shape=(9568, 33); finite=True
[MODEL GATE] PASS
  [PASS] ETA test RMSE is at least 30% below training-mean baseline: baseline_rmse=12.580524; model_rmse=5.776488; improvement=54.08%
  [PASS] cancellation AP is at least twice positive-class rate: average_precision=0.205242; positive_rate=0.053094; required=0.106187
  [PASS] cancellation probabilities are finite: finite=True; rows=2392
  [PASS] all model predictions are finite: ETA finite=True; cancellation finite=True
[OUTPUT GATE] PASS
  [PASS] cancellation labels are binary: observed=[0, 1]
  [PASS] ETA outputs are positive: rows=2392; minimum_eta=24.215978
  [PASS] no non-finite model outputs: ETA finite=True; probability finite=True
Release gates: PASS (3/3 gates passed).
```

Deliberately failing isolated data-gate run, exit 1; only a temporary CSV copy has items set to constant 1:
```text
[DATA GATE] FAIL
  [PASS] expected schema and column count: expected 17 documented columns; observed 17; exact_order_match=True
  [PASS] binary cancelled target: observed target values=['0', '1']
  [FAIL] no constant model predictor: constant=['items']; missing=[]
  [PASS] minority-class share threshold: observed=0.052885; configured_minimum=0.050000
  [PASS] saved-pipeline imputation removes missing transformed values: ETA transformed shape=(9568, 33); finite=True; cancellation transformed shape=(9568, 33); finite=True
Release gates: FAIL (0/1 gates passed).
```

## Drift command and output
```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\partE_drift.py 2>&1 | Tee-Object -FilePath reports\partE_drift_console.txt
```
```text
Normal train-versus-test drift (PSI uses reference quantile bins):
| Feature | Role | Ref n | Comparison n | Bins | KS statistic | KS p-value | PSI | Interpretation |
|---|---|---:|---:|---:|---:|---:|---:|---|
| items | Model feature | 9568 | 2392 | 6 | 0.006584 | 0.999996 | 0.000638 | No drift |
| order_value_inr | Model feature | 9568 | 2392 | 10 | 0.013378 | 0.880455 | 0.002265 | No drift |
| distance_km | Model feature | 9185 | 2296 | 10 | 0.019229 | 0.497833 | 0.004124 | No drift |
| prep_time_min | Monitored only (leakage-excluded) | 9273 | 2327 | 10 | 0.013243 | 0.894728 | 0.004488 | No drift |
| rider_load | Monitored only (leakage-excluded) | 9290 | 2311 | 5 | 0.008519 | 0.999134 | 0.001193 | No drift |
| promo_used | Model feature | 9568 | 2392 | 1 | 0.001777 | 1 | 0.000000 | No drift |
| weather | Model feature | 9568 | 2392 | 4 | N/A | N/A | 0.001700 | No drift |

Controlled shifted-test drift:
| Feature | Role | Ref n | Comparison n | Bins | KS statistic | KS p-value | PSI | Interpretation |
|---|---|---:|---:|---:|---:|---:|---:|---|
| items | Model feature | 9568 | 2392 | 6 | 0.006584 | 0.999996 | 0.000638 | No drift |
| order_value_inr | Model feature | 9568 | 2392 | 10 | 0.013378 | 0.880455 | 0.002265 | No drift |
| distance_km | Model feature | 9185 | 2296 | 10 | 0.747632 | 1.51184e-321 | 5.983866 | Significant drift |
| prep_time_min | Monitored only (leakage-excluded) | 9273 | 2327 | 10 | 0.013243 | 0.894728 | 0.004488 | No drift |
| rider_load | Monitored only (leakage-excluded) | 9290 | 2311 | 5 | 0.008519 | 0.999134 | 0.001193 | No drift |
| promo_used | Model feature | 9568 | 2392 | 1 | 0.001777 | 1 | 0.000000 | No drift |
| weather | Model feature | 9568 | 2392 | 4 | N/A | N/A | 0.237578 | Significant drift |

Controlled shift: {"distance_shift_km": 4.0, "final_heavy_rain_share": 0.25, "original_heavy_rain_rows": 191, "relabelled_originally_missing_weather": 10, "relabelled_rows": 407, "rows": 2392, "seed": 42, "target_heavy_rain_rows": 598}
Reference-count note: {"handling": "preserved Part A CSVs are used unchanged; shift counts are based on the actual repository test split", "official_brief_test_heavy_rain_rows": 184, "official_brief_test_weather_missing": 46, "official_brief_train_weather_missing": 193, "repository_test_heavy_rain_rows": 191, "repository_test_weather_missing": 39, "repository_train_weather_missing": 200}
Drift result: normal_max_psi=0.004488; shifted_distance_psi=5.983866 (Significant drift).
```

## Responsible-AI command and output
```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\partE_responsible_ai.py 2>&1 | Tee-Object -FilePath reports\partE_responsible_ai_console.txt
```
```text
Fairness: customer/order city mismatches=0; {"demographic_parity_difference": 0.025113855726521354, "equal_opportunity_difference": 0.13210445468509985, "selection_rate_ratio": 0.5964463183255534, "selection_rate_ratio_flagged_below_0_80": true}
Cancellation fairness by city:
| City | Orders | Actual positives | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 466 | 24 | 0.062232 | 0.291667 | 0.049774 | 0.241379 |
| Mumbai | 553 | 31 | 0.057866 | 0.322581 | 0.042146 | 0.312500 |
| Delhi | 458 | 21 | 0.037118 | 0.190476 | 0.029748 | 0.235294 |
| Hyderabad | 426 | 26 | 0.046948 | 0.269231 | 0.032500 | 0.350000 |
| Pune | 489 | 25 | 0.061350 | 0.280000 | 0.049569 | 0.233333 |
Cancellation oversight bands:
  Low: orders=2264; per_1000=946.488; actual_cancel=92; confusion_cost_inr_per_1000=4615.385; action=No action
  Medium: orders=125; per_1000=52.258; actual_cancel=34; confusion_cost_inr_per_1000=570.652; action=Proactive confirmation message
  High: orders=3; per_1000=1.254; actual_cancel=1; confusion_cost_inr_per_1000=12.542; action=Human support call
Privacy audit: 112 file-field rows across 14 data files; every observed schema matched its classification.
Responsible-AI results written to reports\partE_responsible_ai_results.json.
```

## API test command and exact output
```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe tests\api_checks.py 2>&1 | Tee-Object -FilePath reports\partE_api_test_output.txt
```
```text
Part D support assistant unavailable (RuntimeError); refusal fallback enabled.
GET /: HTTP 200; welcome payload valid.
GET /health: HTTP 200; exact status JSON verified.
GET /info: HTTP 200; models, versions, threshold and features present.
POST /predict/eta: HTTP 200; eta_minutes=53.997948117739.
POST /predict/cancel-risk: HTTP 200; threshold=0.15; probability=0.026070024862.
POST /support/ask (in-scope): HTTP 200; refused=False; source_count=1.
Invalid items=0 request: HTTP 422 as required.
Missing weather and unexpected fields: HTTP 422; schema rejects both.
Prompt injection: HTTP 200; refused=True; exact Part D refusal and guard decision verified.
Equality row 1: ETA abs_diff=0.000e+00; cancellation abs_diff=0.000e+00.
Equality row 2: ETA abs_diff=0.000e+00; cancellation abs_diff=0.000e+00.
Equality row 3: ETA abs_diff=0.000e+00; cancellation abs_diff=0.000e+00.
Equality row 4: ETA abs_diff=0.000e+00; cancellation abs_diff=0.000e+00.
Equality row 5: ETA abs_diff=0.000e+00; cancellation abs_diff=0.000e+00.
200-request TestClient simulation: {"cancellation_flag_share_last_100": 0.05, "cancellation_window_size": 100, "latency_sample_count": 200, "p50_ms": 15.533000000000001, "p95_ms": 24.259259999999998, "p99_ms": 27.585036999999986, "total_errors": 0, "total_predictions": 200}
Unavailable Chroma fallback: models healthy; support status degraded; exact refusal returned without claiming retrieval.
Prediction JSONL privacy check: 664 real lines parsed; exact safe schema; no request body, identifiers or free-text.
--- 20 sanitized real JSONL samples ---
{"timestamp":"2026-12-02T12:09:15.936Z","model_version":"sha256:4e0442883071ff130f2b9ef79585e6659ba2e6465e68acb2fa7f99ae814a384c","endpoint":"/predict/cancel-risk","prediction":{"cancellation_probability":0.01616365223377324,"flag":false,"threshold":0.15},"confidence":null,"latency_ms":15.8346}
{"timestamp":"2026-12-02T12:09:15.958Z","model_version":"sha256:3c6fedb726ed3863ac7190fdee001513fbed65366c14786bbaff936f4c8a242f","endpoint":"/predict/eta","prediction":49.151859055414775,"confidence":null,"latency_ms":18.6682}
{"timestamp":"2026-12-02T12:09:16.001Z","model_version":"sha256:4e0442883071ff130f2b9ef79585e6659ba2e6465e68acb2fa7f99ae814a384c","endpoint":"/predict/cancel-risk","prediction":{"cancellation_probability":0.02023135935509925,"flag":false,"threshold":0.15},"confidence":null,"latency_ms":24.4086}
{"timestamp":"2026-12-02T12:09:16.021Z","model_version":"sha256:3c6fedb726ed3863ac7190fdee001513fbed65366c14786bbaff936f4c8a242f","endpoint":"/predict/eta","prediction":56.599111927486554,"confidence":null,"latency_ms":20.6969}
{"timestamp":"2026-12-02T12:09:16.049Z","model_version":"sha256:4e0442883071ff130f2b9ef79585e6659ba2e6465e68acb2fa7f99ae814a384c","endpoint":"/predict/cancel-risk","prediction":{"cancellation_probability":0.05055740535158177,"flag":false,"threshold":0.15},"confidence":null,"latency_ms":20.8981}
{"timestamp":"2026-12-02T12:09:16.063Z","model_version":"sha256:3c6fedb726ed3863ac7190fdee001513fbed65366c14786bbaff936f4c8a242f","endpoint":"/predict/eta","prediction":49.79328558245537,"confidence":null,"latency_ms":13.6189}
{"timestamp":"2026-12-02T12:09:16.080Z","model_version":"sha256:4e0442883071ff130f2b9ef79585e6659ba2e6465e68acb2fa7f99ae814a384c","endpoint":"/predict/cancel-risk","prediction":{"cancellation_probability":0.0073630249221515445,"flag":false,"threshold":0.15},"confidence":null,"latency_ms":12.6773}
{"timestamp":"2026-12-02T12:09:16.102Z","model_version":"sha256:3c6fedb726ed3863ac7190fdee001513fbed65366c14786bbaff936f4c8a242f","endpoint":"/predict/eta","prediction":58.86343192854374,"confidence":null,"latency_ms":18.4624}
{"timestamp":"2026-12-02T12:09:16.127Z","model_version":"sha256:4e0442883071ff130f2b9ef79585e6659ba2e6465e68acb2fa7f99ae814a384c","endpoint":"/predict/cancel-risk","prediction":{"cancellation_probability":0.02215451092057733,"flag":false,"threshold":0.15},"confidence":null,"latency_ms":20.4856}
{"timestamp":"2026-12-02T12:09:16.141Z","model_version":"sha256:3c6fedb726ed3863ac7190fdee001513fbed65366c14786bbaff936f4c8a242f","endpoint":"/predict/eta","prediction":71.46323077844997,"confidence":null,"latency_ms":12.8144}
{"timestamp":"2026-12-02T12:09:16.158Z","model_version":"sha256:4e0442883071ff130f2b9ef79585e6659ba2e6465e68acb2fa7f99ae814a384c","endpoint":"/predict/cancel-risk","prediction":{"cancellation_probability":0.053951506055397926,"flag":false,"threshold":0.15},"confidence":null,"latency_ms":12.6406}
{"timestamp":"2026-12-02T12:09:16.173Z","model_version":"sha256:3c6fedb726ed3863ac7190fdee001513fbed65366c14786bbaff936f4c8a242f","endpoint":"/predict/eta","prediction":48.85579089385763,"confidence":null,"latency_ms":12.9265}
{"timestamp":"2026-12-02T12:09:16.189Z","model_version":"sha256:4e0442883071ff130f2b9ef79585e6659ba2e6465e68acb2fa7f99ae814a384c","endpoint":"/predict/cancel-risk","prediction":{"cancellation_probability":0.01766800543527053,"flag":false,"threshold":0.15},"confidence":null,"latency_ms":12.6349}
{"timestamp":"2026-12-02T12:09:16.210Z","model_version":"sha256:3c6fedb726ed3863ac7190fdee001513fbed65366c14786bbaff936f4c8a242f","endpoint":"/predict/eta","prediction":44.67072758495334,"confidence":null,"latency_ms":19.769}
{"timestamp":"2026-12-02T12:09:16.230Z","model_version":"sha256:4e0442883071ff130f2b9ef79585e6659ba2e6465e68acb2fa7f99ae814a384c","endpoint":"/predict/cancel-risk","prediction":{"cancellation_probability":0.024015784232983242,"flag":false,"threshold":0.15},"confidence":null,"latency_ms":14.9114}
{"timestamp":"2026-12-02T12:09:16.249Z","model_version":"sha256:3c6fedb726ed3863ac7190fdee001513fbed65366c14786bbaff936f4c8a242f","endpoint":"/predict/eta","prediction":46.73200082518948,"confidence":null,"latency_ms":15.229}
{"timestamp":"2026-12-02T12:09:16.265Z","model_version":"sha256:4e0442883071ff130f2b9ef79585e6659ba2e6465e68acb2fa7f99ae814a384c","endpoint":"/predict/cancel-risk","prediction":{"cancellation_probability":0.04613511897996606,"flag":false,"threshold":0.15},"confidence":null,"latency_ms":14.289}
{"timestamp":"2026-12-02T12:09:16.281Z","model_version":"sha256:3c6fedb726ed3863ac7190fdee001513fbed65366c14786bbaff936f4c8a242f","endpoint":"/predict/eta","prediction":48.05125514542421,"confidence":null,"latency_ms":12.9476}
{"timestamp":"2026-12-02T12:09:16.296Z","model_version":"sha256:4e0442883071ff130f2b9ef79585e6659ba2e6465e68acb2fa7f99ae814a384c","endpoint":"/predict/cancel-risk","prediction":{"cancellation_probability":0.022078393282039654,"flag":false,"threshold":0.15},"confidence":null,"latency_ms":13.7361}
{"timestamp":"2026-12-02T12:09:16.317Z","model_version":"unavailable","endpoint":"/support/ask","prediction":{"refused":true,"source_count":0},"confidence":null,"latency_ms":0.8503}
API checks: PASS; max_eta_abs_diff=0.000e+00; max_cancellation_abs_diff=0.000e+00; report=reports/partE_api_results.json.
```

The test used TestClient as a context manager, checked startup, all six endpoints, invalid 422 cases, injection refusal, five unrounded offline comparisons, model-once loading, 200 requests, safe Part D fallback, and JSONL privacy. Maximum absolute equality errors: ETA 0.000e+00; cancellation 0.000e+00.

### Sample-line privacy
The actual API output above contains the required 20 sanitized JSONL samples. None contains a request body, IDs, support free text, personal data, or keys. Confidence is null when no calibrated per-request confidence is available.

## Local Uvicorn smoke
Docker is unavailable, so the official local-Uvicorn fallback was used. The server was started on port 8000, /health and /info requested, then the process stopped.
```json
{
  "command": ".venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000",
  "health_status_code": 200,
  "health_response": {
    "status": "ok"
  },
  "info_status_code": 200,
  "eta_model_name": "Lasso",
  "eta_model_version": "sha256:3c6fedb726ed3863ac7190fdee001513fbed65366c14786bbaff936f4c8a242f",
  "cancellation_model_name": "LogisticRegression",
  "cancellation_model_version": "sha256:4e0442883071ff130f2b9ef79585e6659ba2e6465e68acb2fa7f99ae814a384c",
  "saved_cancellation_threshold": 0.15,
  "support_assistant_status": "available",
  "process_id": 31532,
  "process_stopped": true
}
```

## Packaging
Dockerfile uses Python 3.12 slim, /app, installs requirements before application code, and starts Uvicorn at 0.0.0.0:8000. .dockerignore excludes local indexes, logs, virtual environments and web. requirements pins dependencies and selects CPU PyTorch. Docker build and run could not execute because Docker CLI is absent; on a Docker-enabled machine the commands are `docker build -t zomato-order-intelligence:part-e .` and `docker run --rm -p 8000:8000 zomato-order-intelligence:part-e`. The local-Uvicorn `/health` result above is the official fallback.

## Data and history notes
Actual preserved weather missing counts are 200 train and 39 test; test heavy_rain is 191. Brief example values are 193, 46, 184. Original files were not altered.

Four prior commits plus the authorized audit delivery commit are dated 2026-12-02. This is five commits on one day and does not meet the 12-commit/eight-day requirement; do not fabricate history.

## Offline-first verification — 2026-12-07

This section records the current provider and Part D checks and supersedes older statements in this log about provider availability, confidence logging, or unfinished Part E work. The model-present branch could not be verified: the one-time Hugging Face transfer stalled during the Qwen weight download, and the local model folders remained incomplete. No real-model result is claimed. `models_local/` contains no committed model files. `scripts/setup_local_models.py` must be run once on a machine with internet and about 1 GB of free disk; its own reload and smoke checks verify each download.

With `ZOI_OFFLINE=1` and the non-local socket guard, the Part D evaluation, ticket evaluation, novel input-guard evaluation, real-model evaluator's fallback mode, and API checks reported `blocked_nonlocal_attempts=0; actual_nonlocal_connections=0`. The API check result was `API checks: PASS; max_eta_abs_diff=0.000e+00; max_cancellation_abs_diff=0.000e+00`; its 200-request simulation had `total_errors=0` and `total_predictions=200`. Gemini and Cloudflare were reported unavailable with reason `offline`. Their actual cloud responses remain untested because credentials were not supplied.

The no-model retrieval index persisted and reloaded 18 policies using the labelled TF-IDF fallback (202 dimensions); MiniLM and the cross-encoder were unavailable. At threshold 0.30 the Part D fallback evaluator answered 10/16 golden questions. Triage accuracy was 0.8800 for both prompt variants because the deterministic fallback does not consume prompts. Dense, BM25, hybrid RRF and cross-encoder fallback rankings were identical: Hit Rate@3 0.8125 (13/16) and MRR 0.7161458 each; the cross-encoder model was absent, so this is not evidence of a real reranker. The fallback threshold sweep selected 0.30. The separate novel-prompt guard check measured precision 1.000 and recall 0.375 (TP=3, FP=0, FN=5).

The offline Part A, B, C and E scripts were run with `ZOI_OFFLINE=1` in an ignored scratch copy to avoid changing preserved reports, data, or models. Their complete captured stdout is not copied here. `mlops/pipeline_gates.py` passed all three release gates; `scripts/partE_verify_gates.py` also confirmed that the intentionally constant-items fixture fails its data gate for the named reason. `tests/api_checks.py` passed in the cloned checkout with offline mode and the socket guard. The updated focused Python grounding test passed. Models-present socket-guard checks and full all-scripts socket-guard coverage were not run.

Docker offline use with downloaded models: mount `models_local/` using `-v ./models_local:/app/models_local` and set `ZOI_OFFLINE=1`. The static export contains no remote script or stylesheet loads; generated HTML/CSS references only localhost for the local API. Bundled framework diagnostics and fixture/namespace text can contain non-local URL literals but they are not loaded assets.
