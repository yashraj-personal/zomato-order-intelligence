# Part E verification log

## Environment and regeneration
- Python 3.12.10 at `C:\Users\LENOVO\Documents\Codex\2026-12-09\repo-link-https-github-com-yashraj\work\zomato-order-intelligence\work\.venv-cleanroom\Scripts\python.exe`.
- Installed versions: numpy 2.5.5; pandas 3.1.2; scikit-learn 1.9.1; fastapi 0.142.2; starlette 1.10.0; uvicorn 0.55.0; pydantic 2.14.4; torch 2.15.0+cpu; chromadb 1.5.9; optional local models: transformers 4.57.1, huggingface-hub 0.36.0, safetensors 0.7.0, sentencepiece 0.2.1.
- `pip check`: No broken requirements found.
- The seeded source data and Parts A–D artifacts were rebuilt together; calibration, API and report artifacts use the resulting current `train.csv`.
- Docker probe: Docker CLI unavailable; container image build and run were not executed. Loopback Uvicorn smoke check passed.

| Saved model | Bytes | Version |
|---|---:|---|
| ETA pipeline | 3488 | sha256:7b227330e65d3a314f967e14d8c2e728c152b6bf57f73b2b7581485b3caf2445 |
| Cancellation pipeline | 3697 | sha256:d9dd88bbcee96df9cbc2f587322b65a15328bc15fdaf7c0fb726f81f2fac3eda |

## Release gates
Command from repository root:
```powershell
$env:PYTHONPATH = "."
python scripts\partE_verify_gates.py 2>&1 | Tee-Object -FilePath reports\partE_gate_verification_output.txt
```

Passing run, exit 0:
```text
[DATA GATE] PASS
  [PASS] expected schema and column count: expected 17 documented columns; observed 17; exact_order_match=True
  [PASS] binary cancelled target: observed target values=['0', '1']
  [PASS] no constant model predictor: constant=[]; missing=[]
  [PASS] minority-class share threshold: observed=0.052885; configured_minimum=0.050000
  [PASS] saved-pipeline imputation removes missing transformed values: ETA transformed shape=(9568, 33); finite=True; cancellation transformed shape=(9568, 33); finite=True
[ETA GATE] PASS
  [PASS] ETA test RMSE is at least 30% below training-mean baseline: baseline_rmse=12.580524; model_rmse=5.776488; improvement=54.08%
  [PASS] ETA predictions and metric are finite: finite=True; rows=2392
[CANCEL GATE] PASS
  [PASS] cancellation AP is at least twice positive-class rate: average_precision=0.205183; positive_rate=0.053094; required=0.106187
  [PASS] cancellation probabilities are finite: finite=True; rows=2392
[FAIRNESS GATE] PASS
  [REVIEW] Fairness disparity is flagged; inspect the five-city analysis before operational use.
  [PASS] all five city fairness rates are computable: cities=5/5; min_positive_cases=21; selection_rate_ratio=0.596446
  [PASS] selection-rate disparity status is explicit: below_0_80=True; human_review_required=True
[OUTPUT GATE] PASS
  [PASS] cancellation labels are binary: observed=[0, 1]
  [PASS] ETA outputs are positive: rows=2392; minimum_eta=24.215978
  [PASS] no non-finite model outputs: ETA finite=True; probability finite=True
Release gates: PASS (5/5 gates passed).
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

Deliberately failing isolated fairness-gate run, exit 1; only a temporary test CSV copy has city labels replaced:
```text
[FAIRNESS GATE] FAIL
  [REVIEW] Fairness disparity is flagged; inspect the five-city analysis before operational use.
  [FAIL] five-city fairness inputs and calculations are valid: ValueError: Unexpected or missing test cities: ['Unrecognized test city']
Release gates: FAIL (0/1 gates passed).
```

## Drift command and output
```powershell
$env:PYTHONPATH = "."
python scripts\partE_drift.py 2>&1 | Tee-Object -FilePath reports\partE_drift_console.txt
```
```text
Normal train-versus-test drift (binary inputs use category shares; continuous numeric inputs use reference quantiles):
| Feature | Role | PSI method | Ref n | Comparison n | Bins | KS statistic | KS p-value | PSI | Interpretation |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| items | Model feature | reference quantile bins | 9568 | 2392 | 6 | 0.006584 | 0.999996 | 0.000638 | No drift |
| order_value_inr | Model feature | reference quantile bins | 9568 | 2392 | 10 | 0.013587 | 0.868763 | 0.002208 | No drift |
| distance_km | Model feature | reference quantile bins | 9185 | 2296 | 10 | 0.019229 | 0.497833 | 0.004124 | No drift |
| prep_time_min | Monitored only (leakage-excluded) | reference quantile bins | 9273 | 2327 | 10 | 0.013243 | 0.894728 | 0.004488 | No drift |
| rider_load | Monitored only (leakage-excluded) | reference quantile bins | 9290 | 2311 | 5 | 0.008519 | 0.999134 | 0.001193 | No drift |
| promo_used | Model feature | two-category binary PSI | 9568 | 2392 | 2 | 0.001777 | 1 | 0.000015 | No drift |
| weather | Model feature | four-category PSI, including missing | 9568 | 2392 | 4 | N/A | N/A | 0.001700 | No drift |

Controlled shifted-test drift:
| Feature | Role | PSI method | Ref n | Comparison n | Bins | KS statistic | KS p-value | PSI | Interpretation |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| items | Model feature | reference quantile bins | 9568 | 2392 | 6 | 0.006584 | 0.999996 | 0.000638 | No drift |
| order_value_inr | Model feature | reference quantile bins | 9568 | 2392 | 10 | 0.013587 | 0.868763 | 0.002208 | No drift |
| distance_km | Model feature | reference quantile bins | 9185 | 2296 | 10 | 0.747632 | 1.51184e-321 | 5.983866 | Significant drift |
| prep_time_min | Monitored only (leakage-excluded) | reference quantile bins | 9273 | 2327 | 10 | 0.013243 | 0.894728 | 0.004488 | No drift |
| rider_load | Monitored only (leakage-excluded) | reference quantile bins | 9290 | 2311 | 5 | 0.008519 | 0.999134 | 0.001193 | No drift |
| promo_used | Model feature | two-category binary PSI | 9568 | 2392 | 2 | 0.001777 | 1 | 0.000015 | No drift |
| weather | Model feature | four-category PSI, including missing | 9568 | 2392 | 4 | N/A | N/A | 0.237578 | Significant drift |

Controlled shift: {"distance_shift_km": 4.0, "final_heavy_rain_share": 0.25, "original_heavy_rain_rows": 191, "relabelled_originally_missing_weather": 10, "relabelled_rows": 407, "rows": 2392, "seed": 42, "target_heavy_rain_rows": 598}
Reference-count note: {"handling": "preserved Part A CSVs are used unchanged; shift counts are based on the actual repository test split", "official_brief_test_heavy_rain_rows": 184, "official_brief_test_weather_missing": 46, "official_brief_train_weather_missing": 193, "repository_test_heavy_rain_rows": 191, "repository_test_weather_missing": 39, "repository_train_weather_missing": 200}
Drift result: normal_max_psi=0.004488; shifted_distance_psi=5.983866 (Significant drift).
```

## Responsible-AI command and output
```powershell
$env:PYTHONPATH = "."
python scripts\partE_responsible_ai.py 2>&1 | Tee-Object -FilePath reports\partE_responsible_ai_console.txt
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
Privacy audit: 124 file-field rows across 15 data files; every observed schema matched its classification.
Responsible-AI results written to reports\partE_responsible_ai_results.json.
```

## API test command and exact output
```powershell
$env:PYTHONPATH = "."
python tests\api_checks.py 2>&1 | Tee-Object -FilePath reports\partE_api_test_output.txt
```
```text
Part D support assistant unavailable (RuntimeError); refusal fallback enabled.
GET /: HTTP 200; welcome payload valid.
GET /health: HTTP 200; exact status JSON verified.
GET /info: HTTP 200; models, versions, threshold and features present.
GET /support/providers: HTTP 200; offline providers disabled with reasons; no credential values.
POST /predict/eta: HTTP 200; eta_minutes=53.997948117739.
POST /predict/cancel-risk: HTTP 200; threshold=0.15; probability=0.026011963362.
POST /support/ask (in-scope): HTTP 200; refused=False; source_count=1.
Invalid support provider: HTTP 422 as required.
Provider requests: auto, saved-reply Local AI, Gemini, Cloudflare, and stub all returned their offline-safe paths.
Invalid items=0 request: HTTP 422 as required.
Missing weather and unexpected fields: HTTP 422; schema rejects both.
Prompt injection: HTTP 200; refused=True; exact Part D refusal and guard decision verified.
Equality row 1: ETA abs_diff=0.000e+00; cancellation abs_diff=0.000e+00.
Equality row 2: ETA abs_diff=0.000e+00; cancellation abs_diff=0.000e+00.
Equality row 3: ETA abs_diff=0.000e+00; cancellation abs_diff=0.000e+00.
Equality row 4: ETA abs_diff=0.000e+00; cancellation abs_diff=0.000e+00.
Equality row 5: ETA abs_diff=0.000e+00; cancellation abs_diff=0.000e+00.
200-request TestClient simulation: {"cancellation_flag_share_last_100": 0.05, "cancellation_window_size": 100, "error_counts_by_endpoint": {}, "latency_sample_count": 200, "p50_ms": 22.29725, "p95_ms": 30.479094999999997, "p99_ms": 34.38260499999999, "prediction_counts_by_endpoint": {"/predict/cancel-risk": 100, "/predict/eta": 100}, "total_errors": 0, "total_predictions": 200, "total_requests": 200}
Unavailable Chroma fallback: models healthy; support status degraded; exact refusal returned without claiming retrieval.
Prediction JSONL privacy check: 902 real lines parsed; exact safe schema; no request body, identifiers or free-text.
--- 20 sanitized real JSONL samples ---
{"timestamp":"2026-12-09T04:31:09.241Z","request_id":"a250ca1f36ce4eefa9bca972d5e16791","record_type":"prediction","model_version":"sha256:d9dd88bbcee96df9cbc2f587322b65a15328bc15fdaf7c0fb726f81f2fac3eda","endpoint":"/predict/cancel-risk","feature_hash":"sha256:18eba1f709fe9c0ddc631fd18e97defd4abde56139862d38b0a18c218a404369","prediction":{"cancellation_probability":0.016148213346352698,"flag":false,"threshold":0.15},"confidence":0.9794444444444445,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":20.7057}
{"timestamp":"2026-12-09T04:31:09.276Z","request_id":"e1f551eacdd34e088f5888cee19dd0b4","record_type":"prediction","model_version":"sha256:7b227330e65d3a314f967e14d8c2e728c152b6bf57f73b2b7581485b3caf2445","endpoint":"/predict/eta","feature_hash":"sha256:221f188cfacb80775c53504fb9715b6f8d5950c19213271ac62771191b795b49","prediction":49.151859055414775,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":25.4439}
{"timestamp":"2026-12-09T04:31:09.305Z","request_id":"111b2595f0a34dc8a8f20976ae1479a3","record_type":"prediction","model_version":"sha256:d9dd88bbcee96df9cbc2f587322b65a15328bc15fdaf7c0fb726f81f2fac3eda","endpoint":"/predict/cancel-risk","feature_hash":"sha256:dd94a1b2aa02effc169e083413c9df0037e909cd44b2435c8ba99b6eb939dc96","prediction":{"cancellation_probability":0.020210504887691296,"flag":false,"threshold":0.15},"confidence":0.9794444444444445,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":19.9327}
{"timestamp":"2026-12-09T04:31:09.321Z","request_id":"15bd407fec764847813db3b46636a7ce","record_type":"prediction","model_version":"sha256:7b227330e65d3a314f967e14d8c2e728c152b6bf57f73b2b7581485b3caf2445","endpoint":"/predict/eta","feature_hash":"sha256:74a3ba6463b405fd0906e823308af2cb732273560302562e739e076027f1e149","prediction":56.599111927486554,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":19.9112}
{"timestamp":"2026-12-09T04:31:09.337Z","request_id":"41325185e85341d6a99f04a97f5fd7c1","record_type":"prediction","model_version":"sha256:d9dd88bbcee96df9cbc2f587322b65a15328bc15fdaf7c0fb726f81f2fac3eda","endpoint":"/predict/cancel-risk","feature_hash":"sha256:62b3d446c857f912bc29fa4e0dd8848e1c45f9c795435cf50d927549c0542f99","prediction":{"cancellation_probability":0.05058723076956607,"flag":false,"threshold":0.15},"confidence":0.9548458149779736,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":22.3599}
{"timestamp":"2026-12-09T04:31:09.368Z","request_id":"576f32f0e68248bc82fde2a59a5c7c93","record_type":"prediction","model_version":"sha256:7b227330e65d3a314f967e14d8c2e728c152b6bf57f73b2b7581485b3caf2445","endpoint":"/predict/eta","feature_hash":"sha256:0e5d911550652481c2e2ef8f306e5c76ba099da4b7443792d82e933b7485654e","prediction":49.79328558245537,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":20.8973}
{"timestamp":"2026-12-09T04:31:09.400Z","request_id":"9612a089b1364511a59b75a940d32bfa","record_type":"prediction","model_version":"sha256:d9dd88bbcee96df9cbc2f587322b65a15328bc15fdaf7c0fb726f81f2fac3eda","endpoint":"/predict/cancel-risk","feature_hash":"sha256:42f3ce5528538cbb461cef2043c09356bbdeb104c4b773c7af287a42332fbc70","prediction":{"cancellation_probability":0.0073505465747424285,"flag":false,"threshold":0.15},"confidence":0.9820689655172414,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":27.0015}
{"timestamp":"2026-12-09T04:31:09.416Z","request_id":"ecc17b972d5e4d98a1babd52f35102ef","record_type":"prediction","model_version":"sha256:7b227330e65d3a314f967e14d8c2e728c152b6bf57f73b2b7581485b3caf2445","endpoint":"/predict/eta","feature_hash":"sha256:c4118eaebb0ab908bd7107f279607cef9a73720125370e18562e4a7256c5cb3e","prediction":58.86343192854374,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":20.8383}
{"timestamp":"2026-12-09T04:31:09.447Z","request_id":"932cbcd97c30430db87235a3a645592a","record_type":"prediction","model_version":"sha256:d9dd88bbcee96df9cbc2f587322b65a15328bc15fdaf7c0fb726f81f2fac3eda","endpoint":"/predict/cancel-risk","feature_hash":"sha256:a4bcbe068eac30070e5e39be4d13a75890bc9ac360c28657c00e1bb4ca91ac39","prediction":{"cancellation_probability":0.02215939614420344,"flag":false,"threshold":0.15},"confidence":0.9747416762342136,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":21.4017}
{"timestamp":"2026-12-09T04:31:09.463Z","request_id":"49bc61ec496b467e830591a84f354058","record_type":"prediction","model_version":"sha256:7b227330e65d3a314f967e14d8c2e728c152b6bf57f73b2b7581485b3caf2445","endpoint":"/predict/eta","feature_hash":"sha256:7d6687cd425e15f01cfce7e0ae0cfdd16d8bc340879045e59e4919c2502fd440","prediction":71.46323077844997,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":20.9279}
{"timestamp":"2026-12-09T04:31:09.495Z","request_id":"4596b1f1aac44681a3bfef853b882052","record_type":"prediction","model_version":"sha256:d9dd88bbcee96df9cbc2f587322b65a15328bc15fdaf7c0fb726f81f2fac3eda","endpoint":"/predict/cancel-risk","feature_hash":"sha256:ac032a78c7d1cc934fbd066d37f9dbad1a462bb2d4edc07d59287b03ce6cba53","prediction":{"cancellation_probability":0.05395598888846666,"flag":false,"threshold":0.15},"confidence":0.9483065953654188,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":20.9861}
{"timestamp":"2026-12-09T04:31:09.511Z","request_id":"4f41e6618fac43cd9b49d5bfa62f01d4","record_type":"prediction","model_version":"sha256:7b227330e65d3a314f967e14d8c2e728c152b6bf57f73b2b7581485b3caf2445","endpoint":"/predict/eta","feature_hash":"sha256:18adb4d414cc9411b4e3cbd1912799428db5681dc6ad48b441f8295e4ba77664","prediction":48.85579089385763,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":21.5143}
{"timestamp":"2026-12-09T04:31:09.543Z","request_id":"fae563b011be4be3a7a8470053d6c7b7","record_type":"prediction","model_version":"sha256:d9dd88bbcee96df9cbc2f587322b65a15328bc15fdaf7c0fb726f81f2fac3eda","endpoint":"/predict/cancel-risk","feature_hash":"sha256:2801b639f3b2af8af4fb43b0b93be95a7c7c09f824e2d7deb523174b524abf15","prediction":{"cancellation_probability":0.017666185402244322,"flag":false,"threshold":0.15},"confidence":0.9794444444444445,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":24.982}
{"timestamp":"2026-12-09T04:31:09.575Z","request_id":"2043cc6e870240dcb49e802af8c5e664","record_type":"prediction","model_version":"sha256:7b227330e65d3a314f967e14d8c2e728c152b6bf57f73b2b7581485b3caf2445","endpoint":"/predict/eta","feature_hash":"sha256:f59840bfd2847f46243d2adf93a1b5fcddd27c5e0a1c8ff0e362d97f89785e95","prediction":44.67072758495334,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":21.115}
{"timestamp":"2026-12-09T04:31:09.591Z","request_id":"bc5c95fa797444ab9b53be6639b5e761","record_type":"prediction","model_version":"sha256:d9dd88bbcee96df9cbc2f587322b65a15328bc15fdaf7c0fb726f81f2fac3eda","endpoint":"/predict/cancel-risk","feature_hash":"sha256:7781771acd7a6472404d736349752762f2680e24c6b66bf44aa0fff001082d5f","prediction":{"cancellation_probability":0.02399679995481616,"flag":false,"threshold":0.15},"confidence":0.9747416762342136,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":20.7516}
{"timestamp":"2026-12-09T04:31:09.623Z","request_id":"3fc6720c08c3417cad1b207e88c934b7","record_type":"prediction","model_version":"sha256:7b227330e65d3a314f967e14d8c2e728c152b6bf57f73b2b7581485b3caf2445","endpoint":"/predict/eta","feature_hash":"sha256:8f47537b0bd44af95bd5da4a23d4d16952fd74bb63a5f94b6fab36f66bb758c8","prediction":46.73200082518948,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":21.2332}
{"timestamp":"2026-12-09T04:31:09.648Z","request_id":"1a8386c57e3b404f8a12d00d584e0e12","record_type":"prediction","model_version":"sha256:d9dd88bbcee96df9cbc2f587322b65a15328bc15fdaf7c0fb726f81f2fac3eda","endpoint":"/predict/cancel-risk","feature_hash":"sha256:27e9b2bfe987f121e22d832449cf398c1b5dc739b31fb918ac1cf6b3a0b22b95","prediction":{"cancellation_probability":0.046127346611655864,"flag":false,"threshold":0.15},"confidence":0.9548458149779736,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":22.4241}
{"timestamp":"2026-12-09T04:31:09.660Z","request_id":"248cbe8cd6154811beab65bb907ba6bb","record_type":"prediction","model_version":"sha256:7b227330e65d3a314f967e14d8c2e728c152b6bf57f73b2b7581485b3caf2445","endpoint":"/predict/eta","feature_hash":"sha256:f9001bc2a2db334eae270c3addfc2827de3d3fb58f464674a923f5dc6b56f045","prediction":48.05125514542421,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":20.4659}
{"timestamp":"2026-12-09T04:31:09.692Z","request_id":"1e88cf5e00224907809403f224da4e19","record_type":"prediction","model_version":"sha256:d9dd88bbcee96df9cbc2f587322b65a15328bc15fdaf7c0fb726f81f2fac3eda","endpoint":"/predict/cancel-risk","feature_hash":"sha256:2a17b7e7610b974bf1930e0d994bd3909d6e9a3ee30338a076d4724285d402ef","prediction":{"cancellation_probability":0.02206392635745656,"flag":false,"threshold":0.15},"confidence":0.9747416762342136,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":21.6846}
{"timestamp":"2026-12-09T04:31:09.708Z","request_id":"0a99c3b51cd24d959fef29b3cb10d345","record_type":"support_response","model_version":"unavailable","endpoint":"/support/ask","feature_hash":null,"prediction":{"refused":true,"source_count":0},"confidence":null,"confidence_basis":"not_applicable_non_prediction","latency_ms":0.7507}
API checks: PASS; max_eta_abs_diff=0.000e+00; max_cancellation_abs_diff=0.000e+00; report=reports/partE_api_results.json.
```

The test used TestClient as a context manager, checked all seven application endpoints, invalid 422 cases, injection refusal, five unrounded offline comparisons, model-once loading, 200 requests, safe Part D fallback, and JSONL privacy. Maximum absolute equality errors: ETA 0.000e+00; cancellation 0.000e+00.

### Sample-line privacy
The actual API output above contains 20 sanitized JSONL samples. None contains a request body, source IDs, support free text, personal data, or keys. Successful ETA and cancellation predictions contain finite confidence values with explicit meanings; support and error records are typed separately.

## Local Uvicorn smoke
Command: `python scripts\\partE_uvicorn_smoke.py`. Docker probe: Docker CLI unavailable; container image build and run were not executed. Loopback Uvicorn smoke check passed. The short-lived loopback server checked /health and /info, then stopped.
```json
{
  "status": "PASS",
  "url": "http://127.0.0.1:49357",
  "health": {
    "status": "ok"
  },
  "info_status": "PASS",
  "eta_model": "Lasso",
  "cancellation_model": "LogisticRegression",
  "cancellation_threshold": 0.15,
  "support_assistant_status": "available",
  "server_stopped_after_check": true,
  "shutdown_method": "short-lived smoke process terminated after successful HTTP checks"
}
```

## Packaging
Dockerfile uses Python 3.12 slim, /app, installs requirements before application code, and starts Uvicorn at 0.0.0.0:8000. .dockerignore excludes local indexes, logs, virtual environments and web. requirements pins dependencies and selects CPU PyTorch. Docker build and run could not execute because Docker CLI is absent; on a Docker-enabled machine the commands are `docker build -t zomato-order-intelligence:part-e .` and `docker run --rm -p 8000:8000 zomato-order-intelligence:part-e`. The local-Uvicorn `/health` result above is the official fallback.

## Data and history notes
Regenerated data have 200 missing train weather rows and 39 missing test weather rows; test heavy_rain count is 191. The brief examples are 193, 46, and 184 respectively.

Repository history currently contains 44 commits over 5 calendar dates. The 12-commit/eight-date criterion is not met; no commit dates are manufactured.
