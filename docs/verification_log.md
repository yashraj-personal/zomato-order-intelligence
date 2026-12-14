# Part E verification log

## Environment and regeneration
- Python 3.12.10 using `python.exe`.
- Installed versions: numpy 2.5.5; pandas 3.1.2; scikit-learn 1.9.1; fastapi 0.142.2; starlette 1.10.0; uvicorn 0.55.0; pydantic 2.14.4; torch 2.15.0+cpu; chromadb 1.5.9; optional local models: huggingface-hub 2.7.0.
- `pip check`: No broken requirements found.
- The seeded source data and Parts A–D artifacts were rebuilt together; calibration, API and report artifacts use the resulting current `train.csv`.
- Docker probe: Docker CLI unavailable; container image build and run were not executed. Loopback Uvicorn smoke check passed.

| Saved model | Bytes | Version |
|---|---:|---|
| ETA pipeline | 3625 | sha256:2b15dc9df81d5f0c5838f47d87a343669fe3e9896076fbfc3debf12e07c4d9a6 |
| Cancellation pipeline | 3692 | sha256:fa1fcfa100d58b386ea33ad8e486c4416ee87e923dc49ca9e9e214182bda0fdf |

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
  [PASS] minority-class share threshold: observed=0.065426; configured_minimum=0.050000
  [PASS] saved-pipeline imputation removes missing transformed values: ETA transformed shape=(9568, 33); finite=True; cancellation transformed shape=(9568, 33); finite=True
[ETA GATE] PASS
  [PASS] ETA test RMSE is at least 30% below training-mean baseline: baseline_rmse=14.534281; model_rmse=5.966164; improvement=58.95%
  [PASS] ETA predictions and metric are finite: finite=True; rows=2392
[CANCEL GATE] PASS
  [PASS] cancellation AP is at least twice positive-class rate: average_precision=0.217354; positive_rate=0.065635; required=0.131271
  [PASS] cancellation probabilities are finite: finite=True; rows=2392
[FAIRNESS GATE] PASS
  [REVIEW] Fairness disparity is flagged; inspect the five-city analysis before operational use.
  [PASS] all five city fairness rates are computable: cities=5/5; min_positive_cases=21; selection_rate_ratio=0.706397
  [PASS] selection-rate disparity status is explicit: below_0_80=True; human_review_required=True
[OUTPUT GATE] PASS
  [PASS] cancellation labels are binary: observed=[0, 1]
  [PASS] ETA outputs are positive: rows=2392; minimum_eta=23.335472
  [PASS] no non-finite model outputs: ETA finite=True; probability finite=True
Release gates: PASS (5/5 gates passed).
```

Deliberately failing isolated data-gate run, exit 1; only a temporary CSV copy has items set to constant 1:
```text
[DATA GATE] FAIL
  [PASS] expected schema and column count: expected 17 documented columns; observed 17; exact_order_match=True
  [PASS] binary cancelled target: observed target values=['0', '1']
  [FAIL] no constant model predictor: constant=['items']; missing=[]
  [PASS] minority-class share threshold: observed=0.065426; configured_minimum=0.050000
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
Normal train-versus-test drift (numeric PSI uses reference-quantile bins; weather uses four category shares):
| Feature | Role | PSI method | Ref n | Comparison n | Bins | KS statistic | KS p-value | PSI | Interpretation |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| items | Model feature | reference quantile bins | 9568 | 2392 | 6 | 0.015991 | 0.708309 | 0.002305 | No drift |
| order_value_inr | Model feature | reference quantile bins | 9568 | 2392 | 10 | 0.017768 | 0.57785 | 0.003874 | No drift |
| distance_km | Model feature | reference quantile bins | 9191 | 2290 | 10 | 0.015841 | 0.73955 | 0.003869 | No drift |
| prep_time_min | Monitored only (leakage-excluded) | reference quantile bins | 9268 | 2332 | 10 | 0.012722 | 0.919101 | 0.006626 | No drift |
| rider_load | Monitored only (leakage-excluded) | reference quantile bins | 9276 | 2325 | 5 | 0.010550 | 0.984208 | 0.001555 | No drift |
| promo_used | Model feature | reference quantile bins | 9568 | 2392 | 1 | 0.006062 | 1 | 0.000000 | No drift |
| weather | Model feature | four-category PSI, including missing | 9568 | 2392 | 4 | N/A | N/A | 0.000530 | No drift |

Controlled shifted-test drift:
| Feature | Role | PSI method | Ref n | Comparison n | Bins | KS statistic | KS p-value | PSI | Interpretation |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| items | Model feature | reference quantile bins | 9568 | 2392 | 6 | 0.015991 | 0.708309 | 0.002305 | No drift |
| order_value_inr | Model feature | reference quantile bins | 9568 | 2392 | 10 | 0.017768 | 0.57785 | 0.003874 | No drift |
| distance_km | Model feature | reference quantile bins | 9191 | 2290 | 10 | 0.622627 | 3.33494e-321 | 4.910969 | Significant drift |
| prep_time_min | Monitored only (leakage-excluded) | reference quantile bins | 9268 | 2332 | 10 | 0.012722 | 0.919101 | 0.006626 | No drift |
| rider_load | Monitored only (leakage-excluded) | reference quantile bins | 9276 | 2325 | 5 | 0.010550 | 0.984208 | 0.001555 | No drift |
| promo_used | Model feature | reference quantile bins | 9568 | 2392 | 1 | 0.006062 | 1 | 0.000000 | No drift |
| weather | Model feature | four-category PSI, including missing | 9568 | 2392 | 4 | N/A | N/A | 0.230972 | Significant drift |

Controlled shift: {"distance_shift_km": 4.0, "final_heavy_rain_share": 0.25, "original_heavy_rain_rows": 181, "relabelled_originally_missing_weather": 4, "relabelled_rows": 417, "rows": 2392, "seed": 42, "target_heavy_rain_rows": 598}
Reference-count note: {"handling": "preserved Part A CSVs are used unchanged; shift counts are based on the actual repository test split", "official_brief_test_heavy_rain_rows": 184, "official_brief_test_weather_missing": 46, "official_brief_train_weather_missing": 193, "repository_test_heavy_rain_rows": 181, "repository_test_weather_missing": 44, "repository_train_weather_missing": 195}
Drift result: normal_max_psi=0.006626; shifted_distance_psi=4.910969 (Significant drift).
```

## Responsible-AI command and output
```powershell
$env:PYTHONPATH = "."
python scripts\partE_responsible_ai.py 2>&1 | Tee-Object -FilePath reports\partE_responsible_ai_console.txt
```
```text
Fairness: customer/order city mismatches=0; {"demographic_parity_difference": 0.054712043935725985, "equal_opportunity_difference": 0.09999999999999998, "selection_rate_ratio": 0.7063967543251141, "selection_rate_ratio_flagged_below_0_80": true}
Cancellation fairness by city:
| City | Orders | Actual positives | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 450 | 34 | 0.153333 | 0.411765 | 0.132212 | 0.202899 |
| Mumbai | 542 | 45 | 0.186347 | 0.488889 | 0.158954 | 0.217822 |
| Delhi | 471 | 21 | 0.131635 | 0.476190 | 0.115556 | 0.161290 |
| Hyderabad | 450 | 21 | 0.146667 | 0.428571 | 0.132867 | 0.136364 |
| Pune | 479 | 36 | 0.162839 | 0.388889 | 0.144470 | 0.179487 |
Cancellation oversight bands:
  Low: orders=2016; per_1000=842.809; actual_cancel=88; confusion_cost_inr_per_1000=4414.716; action=No action
  Medium: orders=367; per_1000=153.428; actual_cancel=64; confusion_cost_inr_per_1000=1900.084; action=Proactive confirmation message
  High: orders=9; per_1000=3.763; actual_cancel=5; confusion_cost_inr_per_1000=25.084; action=Human support call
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
POST /predict/eta: HTTP 200; eta_minutes=49.950389697116.
POST /predict/cancel-risk: HTTP 200; threshold=0.11; probability=0.224946211210.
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
200-request TestClient simulation: {"cancellation_flag_share_last_100": 0.24, "cancellation_window_size": 100, "error_counts_by_endpoint": {}, "latency_sample_count": 200, "p50_ms": 152.59545, "p95_ms": 374.8154199999997, "p99_ms": 521.1775139999995, "prediction_counts_by_endpoint": {"/predict/cancel-risk": 100, "/predict/eta": 100}, "total_errors": 0, "total_predictions": 200, "total_requests": 200}
Unavailable Chroma fallback: models healthy; support status degraded; exact refusal returned without claiming retrieval.
Prediction JSONL privacy check: 448 real lines parsed; exact safe schema; no request body, identifiers or free-text.
--- 20 sanitized real JSONL samples ---
{"timestamp":"2026-12-14T16:28:37.353Z","request_id":"879c5a16ba524f7bbffcb0db18c68817","record_type":"prediction","model_version":"sha256:fa1fcfa100d58b386ea33ad8e486c4416ee87e923dc49ca9e9e214182bda0fdf","endpoint":"/predict/cancel-risk","feature_hash":"sha256:febd3cf875220d59bd28cc76d469c6a90bc5b92d339f0305d9fd4fad33775d2a","prediction":{"cancellation_probability":0.10007875249853765,"flag":false,"threshold":0.11},"confidence":0.9032258064516129,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":81.1189}
{"timestamp":"2026-12-14T16:28:37.458Z","request_id":"57cc532d221d46cfb04158560d69ef01","record_type":"prediction","model_version":"sha256:2b15dc9df81d5f0c5838f47d87a343669fe3e9896076fbfc3debf12e07c4d9a6","endpoint":"/predict/eta","feature_hash":"sha256:91d2ac789ad0a05fe47ddfdbda5a02a037266eeff9aa2546016a70cf71ba1617","prediction":50.17055661015792,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":98.3068}
{"timestamp":"2026-12-14T16:28:37.529Z","request_id":"300e42414bd841869fcc6c4a12707502","record_type":"prediction","model_version":"sha256:fa1fcfa100d58b386ea33ad8e486c4416ee87e923dc49ca9e9e214182bda0fdf","endpoint":"/predict/cancel-risk","feature_hash":"sha256:342f4f22b8a15dc7534be0554968f42e371b666c8723d0f34436d4de56cb5637","prediction":{"cancellation_probability":0.13818986865543317,"flag":true,"threshold":0.11},"confidence":0.14727272727272728,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":63.7891}
{"timestamp":"2026-12-14T16:28:37.612Z","request_id":"b3d3d8f331314ff580fff99f9848da5f","record_type":"prediction","model_version":"sha256:2b15dc9df81d5f0c5838f47d87a343669fe3e9896076fbfc3debf12e07c4d9a6","endpoint":"/predict/eta","feature_hash":"sha256:f18dfc36a1b731ad0aa8b21b2c5e6ab77a9713c631daf3f95e2cf09f8fb7a684","prediction":40.10675411343077,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":74.8524}
{"timestamp":"2026-12-14T16:28:37.688Z","request_id":"e5f0db0a190e42949f6f6c028c296054","record_type":"prediction","model_version":"sha256:fa1fcfa100d58b386ea33ad8e486c4416ee87e923dc49ca9e9e214182bda0fdf","endpoint":"/predict/cancel-risk","feature_hash":"sha256:29c7e2a72fea40393a06ac12619a2b961c8d5f716bccfdf7d1da2e02bdbf4b3c","prediction":{"cancellation_probability":0.01101143329374646,"flag":false,"threshold":0.11},"confidence":0.9877300613496932,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":66.3584}
{"timestamp":"2026-12-14T16:28:37.765Z","request_id":"14173d465b844d81ab5833407499bb06","record_type":"prediction","model_version":"sha256:2b15dc9df81d5f0c5838f47d87a343669fe3e9896076fbfc3debf12e07c4d9a6","endpoint":"/predict/eta","feature_hash":"sha256:70cf1c63ec479bfcaff6f5efeb768e0a37bc7791f95c2523f0c30ab01181699e","prediction":71.61365099392042,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":68.7574}
{"timestamp":"2026-12-14T16:28:37.868Z","request_id":"0432390bd62541b6a469e9494b63a569","record_type":"prediction","model_version":"sha256:fa1fcfa100d58b386ea33ad8e486c4416ee87e923dc49ca9e9e214182bda0fdf","endpoint":"/predict/cancel-risk","feature_hash":"sha256:b2e52593d4af629f34edb9b1cd4c06c87f0bac5508db3fa3cb0224d91045dc3c","prediction":{"cancellation_probability":0.038141162581825684,"flag":false,"threshold":0.11},"confidence":0.9564489112227805,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":95.4456}
{"timestamp":"2026-12-14T16:28:37.962Z","request_id":"32699e3ae9524543bd21c632712feefd","record_type":"prediction","model_version":"sha256:2b15dc9df81d5f0c5838f47d87a343669fe3e9896076fbfc3debf12e07c4d9a6","endpoint":"/predict/eta","feature_hash":"sha256:cfbfe1ff56f6d71660fde627651f06fe3d3466dcf1761a2b477acccc3500c9c8","prediction":39.856964937223054,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":82.7037}
{"timestamp":"2026-12-14T16:28:38.053Z","request_id":"97ad4466a73c4a729bc850569020d102","record_type":"prediction","model_version":"sha256:fa1fcfa100d58b386ea33ad8e486c4416ee87e923dc49ca9e9e214182bda0fdf","endpoint":"/predict/cancel-risk","feature_hash":"sha256:6c488f48416f95774dd9f26637c45b6b6d657eac29fa6523670c89cfbccf1f0f","prediction":{"cancellation_probability":0.09828537689304438,"flag":false,"threshold":0.11},"confidence":0.9032258064516129,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":81.063}
{"timestamp":"2026-12-14T16:28:38.125Z","request_id":"ec2408a42f5a4ccc8d9a8200819ce415","record_type":"prediction","model_version":"sha256:2b15dc9df81d5f0c5838f47d87a343669fe3e9896076fbfc3debf12e07c4d9a6","endpoint":"/predict/eta","feature_hash":"sha256:0613d17f91ec2ae0fb1cd783a306efc186371bd52bb197990fe7b77a789684ce","prediction":61.9613354791887,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":61.3712}
{"timestamp":"2026-12-14T16:28:38.200Z","request_id":"244d611dbe9c4c9b94076fc489c8677f","record_type":"prediction","model_version":"sha256:fa1fcfa100d58b386ea33ad8e486c4416ee87e923dc49ca9e9e214182bda0fdf","endpoint":"/predict/cancel-risk","feature_hash":"sha256:4118c5dfca359f410868cd8d9ec6a27648c2f9c4066832eae5b867b3a5280acf","prediction":{"cancellation_probability":0.023447626325177665,"flag":false,"threshold":0.11},"confidence":0.9773691654879774,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":66.7342}
{"timestamp":"2026-12-14T16:28:38.292Z","request_id":"1a941783453c4fc2a2e33f22b3d96b57","record_type":"prediction","model_version":"sha256:2b15dc9df81d5f0c5838f47d87a343669fe3e9896076fbfc3debf12e07c4d9a6","endpoint":"/predict/eta","feature_hash":"sha256:9ea08678702d0fd936ae5a2a17c4d0d27b916dbbfff480bad7a7d7de3da3c050","prediction":51.913490971819115,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":83.6263}
{"timestamp":"2026-12-14T16:28:38.378Z","request_id":"9bf6d8052aed497e987563264c7c2424","record_type":"prediction","model_version":"sha256:fa1fcfa100d58b386ea33ad8e486c4416ee87e923dc49ca9e9e214182bda0fdf","endpoint":"/predict/cancel-risk","feature_hash":"sha256:f2c53c270b0bd84949e35061306568bb4976e236b9b487456cfcd592430b5734","prediction":{"cancellation_probability":0.07340342375501284,"flag":false,"threshold":0.11},"confidence":0.9292035398230089,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":77.4011}
{"timestamp":"2026-12-14T16:28:38.458Z","request_id":"7509899f09f34db9a84798dbd266607a","record_type":"prediction","model_version":"sha256:2b15dc9df81d5f0c5838f47d87a343669fe3e9896076fbfc3debf12e07c4d9a6","endpoint":"/predict/eta","feature_hash":"sha256:b20233fba8226e23c37dff1ce669330c949142264dec0c88deeb49e8fc59aa57","prediction":50.439578941978915,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":71.6068}
{"timestamp":"2026-12-14T16:28:38.540Z","request_id":"8ae465b94b3c4271943b771d44c335eb","record_type":"prediction","model_version":"sha256:fa1fcfa100d58b386ea33ad8e486c4416ee87e923dc49ca9e9e214182bda0fdf","endpoint":"/predict/cancel-risk","feature_hash":"sha256:4dea9a5bd65c0cca84881e76d071049bca546a5e9f70bd1077d2c17b78b70ccf","prediction":{"cancellation_probability":0.010204961169936858,"flag":false,"threshold":0.11},"confidence":0.9894957983193278,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":72.3143}
{"timestamp":"2026-12-14T16:28:38.618Z","request_id":"3268c74f9b4d485f8ca2980306e5d636","record_type":"prediction","model_version":"sha256:2b15dc9df81d5f0c5838f47d87a343669fe3e9896076fbfc3debf12e07c4d9a6","endpoint":"/predict/eta","feature_hash":"sha256:9032bd703195a857cf8658104a9f3d64d4072847411c8d92e522b18eba1155c0","prediction":48.67133101319817,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":71.096}
{"timestamp":"2026-12-14T16:28:38.694Z","request_id":"b8ce767f76d14fc089b02d5cdfad90e9","record_type":"prediction","model_version":"sha256:fa1fcfa100d58b386ea33ad8e486c4416ee87e923dc49ca9e9e214182bda0fdf","endpoint":"/predict/cancel-risk","feature_hash":"sha256:b1b3906f3cafa41d91a0c91198b509872ee592df39928098b4e32d53ceac0f8d","prediction":{"cancellation_probability":0.007345206883030852,"flag":false,"threshold":0.11},"confidence":0.9894957983193278,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":66.7903}
{"timestamp":"2026-12-14T16:28:38.776Z","request_id":"12d0d25832314a1799c1ed27bcf0b866","record_type":"prediction","model_version":"sha256:2b15dc9df81d5f0c5838f47d87a343669fe3e9896076fbfc3debf12e07c4d9a6","endpoint":"/predict/eta","feature_hash":"sha256:0abcda904bcab12af9248db41b4aef54a53602b6a0dfd94d932881e66b237f4e","prediction":66.49408889409335,"confidence":0.900188127090301,"confidence_basis":"observed_training_oof_empirical_interval_coverage","latency_ms":74.87}
{"timestamp":"2026-12-14T16:28:38.848Z","request_id":"c1255ee753e6417cab1e16de35fe0943","record_type":"prediction","model_version":"sha256:fa1fcfa100d58b386ea33ad8e486c4416ee87e923dc49ca9e9e214182bda0fdf","endpoint":"/predict/cancel-risk","feature_hash":"sha256:04fdef409f087391e28c5b151ac504dbbb09ad258a76ebb06dc0c056b2533389","prediction":{"cancellation_probability":0.18506994536608593,"flag":true,"threshold":0.11},"confidence":0.17857142857142858,"confidence_basis":"oof_isotonic_probability_of_selected_class","latency_ms":62.4438}
{"timestamp":"2026-12-14T16:28:38.943Z","request_id":"a089dde9123744d68d0e4f72c7e57dbd","record_type":"support_response","model_version":"unavailable","endpoint":"/support/ask","feature_hash":null,"prediction":{"refused":true,"source_count":0},"confidence":null,"confidence_basis":"not_applicable_non_prediction","latency_ms":4.4709}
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
  "url": "http://127.0.0.1:62329",
  "health": {
    "status": "ok"
  },
  "info_status": "PASS",
  "eta_model": "ElasticNet",
  "cancellation_model": "LogisticRegression",
  "cancellation_threshold": 0.11,
  "support_assistant_status": "available",
  "server_stopped_after_check": true,
  "shutdown_method": "short-lived smoke process terminated after successful HTTP checks"
}
```

## Packaging
Dockerfile uses Python 3.12 slim, /app, installs requirements before application code, and starts Uvicorn at 0.0.0.0:8000. .dockerignore excludes local indexes, logs, virtual environments and web. requirements pins dependencies and selects CPU PyTorch. Docker build and run could not execute because Docker CLI is absent; on a Docker-enabled machine the commands are `docker build -t zomato-order-intelligence:part-e .` and `docker run --rm -p 8000:8000 zomato-order-intelligence:part-e`. The local-Uvicorn `/health` result above is the official fallback.

## Data sampling note
Regenerated data have 195 missing train weather rows and 44 missing test weather rows; test heavy_rain count is 181. The brief examples are 193, 46, and 184 respectively.
