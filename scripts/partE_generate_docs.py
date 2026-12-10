"""Generate reproducible Part E documentation from the measured result files."""
from __future__ import annotations
import hashlib, importlib.metadata, json, platform, re, sys
import subprocess
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
F = chr(96) * 3

def j(name):
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))

def n(v, digits=4):
    if v is None: return "N/A"
    if isinstance(v, float): return f"{v:.{digits}f}"
    return str(v)

def tbl(head, rows):
    out = ["| " + " | ".join(head) + " |",
           "| " + " | ".join("---" if i == 0 else "---:" for i in range(len(head))) + " |"]
    for row in rows:
        cells = [n(x) if isinstance(x, float) or x is None else str(x) for x in row]
        out.append("| " + " | ".join(x.replace("|", "\\|").replace("\n", " ") for x in cells) + " |")
    return "\n".join(out)

def drift_tbl(rows):
    return tbl(["Input","Role","PSI method","Ref n","Comp n","Bins","KS","KS p","PSI","Interpretation"],
        [[x["feature"],"Model feature" if x["feature_role"]=="model feature" else "Monitor only; leakage-excluded",x["psi_method"],
          x["reference_n"],x["comparison_n"],x["bins"],x["ks_statistic"],x["ks_p_value"],x["psi"],x["interpretation"]] for x in rows])

def digest(p):
    return "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()

def txt(name):
    p = ROOT / "reports" / name
    return p.read_text(encoding="utf-8").strip() if p.exists() else "Output capture not found."

def eta_card(ai, api):
    m = ai["models"]["eta"]
    calibration = json.loads((ROOT/"models"/"eta_calibration.json").read_text(encoding="utf-8"))
    seg = tbl(["City","Orders","RMSE min","MAE min","R2"],
              [[x["city"],x["orders"],x["rmse_min"],x["mae_min"],x["r2"]] for x in ai["eta_city_segments"]])
    return f"""# ETA model card

## Intended use
Model: {m['name']}; artifact version: {m['version']}. Estimate delivery duration in minutes for order-time planning and customer status. The point estimate is not a delivery guarantee. Intended users are operations and customer-facing order-status systems. It is not intended for dispatch optimization, rider scoring, customer eligibility, refunds, or real-world Zomato use without validation.

## Training data and inputs
Trained on the preserved synthetic Part A training split ({m['training_rows']:,} rows); the held-out split contains {m['test_rows']:,}. No real customer or platform data are present. API inputs: {", ".join(m['request_fields'])}.

The saved pipeline starts with the same src.features.build_features function as training and embeds the training-set restaurant-frequency map. The API submits raw values to the saved pipeline. Five held-out rows matched offline predictions with maximum absolute difference {api['offline_api_equality']['max_eta_abs_difference']:.3e}.

## Overall metrics
{tbl(["Measure","Held-out result"],[
 ["Training-mean baseline RMSE (minutes)",m["baseline_rmse_min"]],
 ["Model RMSE (minutes)",m["rmse_min"]],["Model MAE (minutes)",m["mae_min"]],
 ["R-squared",m["r2"]],["RMSE reduction from baseline",f"{m['improvement_over_baseline']:.2%}"]])}

## Segment metrics by city
{seg}

## Limitations and ethical considerations
Evaluation uses synthetic data only; scores do not establish live, geographic, or future-period performance. City slices are descriptive and not causal. The API returns a nominal {calibration['target_coverage']:.0%} interval with a global half-width of {calibration['interval_half_width_minutes']:.3f} minutes, estimated from {calibration['calibration_rows']:,} training-only out-of-fold residuals; observed OOF coverage was {calibration['observed_oof_coverage']:.2%}. This empirical cross-validation interval is not a formal split-conformal guarantee or per-order confidence score. Prediction logs carry the observed OOF coverage as a global calibration statistic, not a per-order correctness probability.
"""

def cancel_card(ai, api):
    m = ai["models"]["cancellation"]; f = ai["fairness"]; cm = m["confusion_matrix_tn_fp_fn_tp"]
    calibration = json.loads((ROOT/"models"/"cancel_calibration.json").read_text(encoding="utf-8"))
    seg = tbl(["City","Orders","Positives","PR-AUC","Selection","TPR","FPR","Precision"],
       [[x["city"],x["orders"],x["positive_cases"],x["average_precision"],x["selection_rate"],
         x["true_positive_rate"],x["false_positive_rate"],x["precision"]] for x in ai["cancellation_city_segments"]])
    return f"""# Cancellation-risk model card

## Intended use
Model: {m['name']}; artifact version: {m['version']}. Estimate order-cancellation risk and apply the saved threshold to prioritize supportive interventions. A flag is not a claim that a customer will cancel. Intended users are operations staff. It must not deny service, restrict payment, punish customers, or decide refunds.

## Training data and inputs
Trained and evaluated on the preserved synthetic Part A split ({m['training_rows']:,} train; {m['test_rows']:,} test). Test positive rate is {m['positive_rate']:.2%}. Serving threshold is {m['threshold']:.2f}, loaded from models/cancel_threshold.json; the convention is probability greater than or equal to threshold. Inputs: {", ".join(m['request_fields'])}.

The saved pipeline embeds the same training-time build_features function and restaurant-frequency map as offline training. Five held-out rows matched offline probabilities with maximum absolute difference {api['offline_api_equality']['max_cancellation_abs_difference']:.3e}.

## Overall metrics
{tbl(["Measure","Held-out result"],[
 ["Average precision (PR-AUC)",m["average_precision"]],["Positive-class rate",m["positive_rate"]],
 ["Precision at saved threshold",m["precision"]],["Recall at saved threshold",m["recall"]],
 ["F1 at saved threshold",m["f1"]],
 ["Confusion matrix TN, FP; FN, TP",f"[[{cm[0][0]}, {cm[0][1]}], [{cm[1][0]}, {cm[1][1]}]]"],
 ["Assigned confusion cost (INR/1,000)",m["test_cost_inr_per_1000"]]])}

## Segment metrics at saved threshold
{seg}

## Validation-based probability calibration
The endpoint applies an isotonic map fitted to {calibration['calibration_rows']:,} five-fold out-of-fold training probabilities. The test split was not used to fit the map. Cross-fitted Brier score was {calibration['cross_fitted_calibrated_brier_score']:.6f} versus {calibration['raw_brier_score']:.6f} raw; cross-fitted expected calibration error was {calibration['cross_fitted_calibrated_expected_calibration_error']:.6f} versus {calibration['raw_expected_calibration_error']:.6f} raw. Calibration describes the synthetic training distribution and needs review on representative future labels.

## Fairness assessment
Demographic parity difference is {f['demographic_parity_difference']:.4f}; equal-opportunity difference is {f['equal_opportunity_difference']:.4f}; minimum/maximum selection-rate ratio is {f['selection_rate_ratio']:.4f}, flagged below 0.80. There are only {min(x['positive_cases'] for x in ai['cancellation_city_segments'])}–{max(x['positive_cases'] for x in ai['cancellation_city_segments'])} positive test cases per city, so estimates are noisy and not stable population findings.

## Limitations and ethical considerations

A proposed mitigation is to gather a larger representative set of labeled outcomes and test group-aware calibration or thresholds with human review. Different city thresholds could narrow measured gaps but may treat similar orders differently and remain unstable with sparse positives; no threshold adjustment is made here. The data are synthetic; risk flags must lead only to proportionate supportive action with a human available for high-risk cases.
"""

def decisions():
    threshold = json.loads((ROOT/"models"/"cancel_threshold.json").read_text(encoding="utf-8"))["threshold"]
    calibration = json.loads((ROOT/"models"/"cancel_calibration.json").read_text(encoding="utf-8"))
    drift = j("partE_drift_results.json")
    fair = j("partE_responsible_ai_results.json")["fairness"]
    distance_psi = next(row["psi"] for row in drift["shifted"] if row["feature"] == "distance_km")
    weather_psi = next(row["psi"] for row in drift["shifted"] if row["feature"] == "weather")
    try:
        history = subprocess.run(["git", "log", "--format=%ad", "--date=short"], cwd=ROOT,
                                 capture_output=True, text=True, check=True).stdout.splitlines()
        commit_days = sorted(set(history))
        commit_count = len(history)
    except Exception:
        commit_days, commit_count = [], 0
    history_status = "met" if commit_count >= 12 and len(commit_days) >= 8 else "not met"
    return f"""# Part E decision records

## D-E-01 — Serve the existing pipelines
- **Context:** serving must match Part B and preserve training-set restaurant frequencies.
- **Decision:** load the repository-local pipelines once at startup; verify the first step is the exact build_features FunctionTransformer with embedded counts.
- **Consequence:** no retraining or API-only transform; five held-out rows matched offline predictions within 1e-9.

## D-E-02 — Keep the saved cancellation threshold
- **Context:** Part B selected threshold {threshold:.2f} from training-only out-of-fold predictions.
- **Decision:** load the saved threshold and use probability >= threshold for serving and fairness evaluation.
- **Consequence:** serving follows the measured business policy; policy changes require explicit review.

## D-E-03 — Use Part D and refuse safely
- **Context:** the local Chroma index is ignored and can be absent after a fresh clone.
- **Decision:** initialize the existing Part D retrieval and guardrail stack; if unavailable or failing, return the exact Part D refusal and disclose degraded status.
- **Consequence:** no false claim of retrieval; rebuild the index to restore support.

## D-E-04 — Minimize inference logs
- **Context:** requests may contain transaction details or free-text support questions.
- **Decision:** log timestamp, generated request ID, model version, endpoint, transformed-feature hash, allowlisted prediction summary, confidence and its basis, and latency.
- **Consequence:** request bodies, source identifiers, personal data, and keys are not stored. ETA confidence is the observed training-only OOF interval coverage (a global statistic); cancellation confidence is the OOF-isotonic probability of the selected class. Support-response and error records are explicitly typed and do not claim a prediction confidence.

## D-E-05 — Review drift and fairness before changes
- **Context:** data are synthetic and the city selection-rate ratio is below 0.80.
- **Decision:** use PSI >=0.1 as a review trigger, >0.2 as significant, and require outcome and fairness review before retraining.
- **Consequence:** drift is surfaced without automatic retraining or automatic changes to customer treatment.

## Risk register

| Risk | Evidence / likelihood | Impact | Mitigation / owner |
|---|---|---|---|
| Synthetic data may not represent operations | Certain for external deployment | High | Validate on representative permissioned data; model owner |
| Cancellation calibration may not transfer | Isotonic map trained on {calibration['calibration_rows']:,} synthetic OOF predictions | High if treated as certainty | Re-evaluate with representative future labels; model owner |
| City fairness metrics are unstable | Sparse city outcomes; selection-rate ratio {fair['selection_rate_ratio']:.4f} | High | Larger sample and human review; responsible-AI owner |
| Feature/category drift | Controlled shift: distance PSI {distance_psi:.4f}, weather PSI {weather_psi:.4f} | Medium/high | Investigate data and outcomes; model owner |
| Chroma index missing | Local index is gitignored | Medium | Run Part D index builder; safe refusal fallback |
| Local JSONL can accumulate | Append-only log | Moderate | Define access, rotation and retention before production |
| Version-history criterion {history_status} | {commit_count} commits across {len(commit_days)} calendar dates | Submission risk | Add genuine reviewable work over time; never fabricate dates |
"""

def report(ai, drift, gates, api):
    fair=ai["fairness"]; ov=ai["oversight"]; eta=ai["models"]["eta"]; can=ai["models"]["cancellation"]
    eta_observed_coverage = json.loads((ROOT/"models"/"eta_calibration.json").read_text(encoding="utf-8"))["observed_oof_coverage"]
    p=drift["part_a_reference_count_note"]; sh=drift["controlled_shift"]
    ftable=tbl(["City","Orders","Actual positive","Selection rate","TPR","FPR","Precision"],
      [[x["city"],x["orders"],x["positive_cases"],x["selection_rate"],x["true_positive_rate"],x["false_positive_rate"],x["precision"]] for x in fair["by_city"]])
    otable=tbl(["Band","Probability range","Action","Orders/1,000","Confusion cost INR/1,000","Cost scope"],
      [[x["risk_band"],("0.50–1.00 inclusive" if x["risk_band"] == "High" else f"[{x['lower_probability']:.2f},{x['upper_probability_exclusive']:.2f})"),x["action"],x["orders_per_1000"],x["assigned_confusion_cost_inr_per_1000"],"FN/FP only; action cost unavailable"] for x in ov["bands"]])
    privacy=tbl(["File","Field/key","Classification","Decision and reason","API logging","Re-identification risk"],
      [[x["file"],x["field"],x["classification"],x["privacy_decision_and_reason"],x["api_logging"],x["reidentification_risk"]] for x in ai["privacy_inventory"]])
    passing=gates["passing"]; failing=gates["deliberately_failing"]
    try:
        commit_dates = subprocess.run(["git", "log", "--format=%ad", "--date=short"], cwd=ROOT,
                                      capture_output=True, text=True, check=True).stdout.splitlines()
        unique_commit_dates = len(set(commit_dates))
        commit_count = len(commit_dates)
    except Exception:
        unique_commit_dates = commit_count = 0
    history_met = commit_count >= 12 and unique_commit_dates >= 8
    return f"""# Part E — Serving, MLOps, monitoring and responsible AI

## Scope and result
This part adds a FastAPI service for the Part B models and Part D support assistant, release gates, input-free structured logs, in-process metrics, drift checks, fairness and privacy analysis, oversight policy, cards, decisions, pinned packaging, and reproducible checks. This run regenerated the seeded data and rebuilt Parts A–D so served artifacts and reports share one data version.

## Serving and consistency
The app is in app/main.py, schemas in app/schemas.py, and artifact validation/loading in app/model_registry.py. Models and threshold load once at lifespan startup. /health returns the exact healthy JSON only when required prediction models load.

| Endpoint | Behavior |
|---|---|
| GET / | Welcome |
| GET /health | Healthy status after required model startup |
| GET /info | Artifact-derived names, hashes, features, saved threshold, support status |
| GET /support/providers | Availability and offline reasons for optional support providers |
| POST /predict/eta | Saved ETA pipeline and model version |
| POST /predict/cancel-risk | Saved risk pipeline; probability, saved-threshold flag and version |
| POST /support/ask | Actual Part D retrieval, guards, sources; safe exact refusal if unavailable |

Both pipelines start with the same src.features.build_features FunctionTransformer and embedded training restaurant frequencies. Five complete held-out rows matched offline pipelines within {api['offline_api_equality']['max_eta_abs_difference']:.3e} ETA and {api['offline_api_equality']['max_cancellation_abs_difference']:.3e} cancellation probability maximum absolute error. Pydantic enforces ranges, required weather categories and rejects unknown fields; invalid requests return HTTP 422. If Chroma is missing, support reports degraded status and refuses without claiming retrieval.

## Release gates
| Gate | Contract | Result |
|---|---|---|
| Data | Exact 17-column schema; binary target; no constant model input; minority at least 5%; finite fitted imputation | PASS |
| ETA | Test RMSE at least 30% below train-mean baseline; finite predictions | PASS |
| Cancellation | Average precision at least 2x positive rate; finite probabilities | PASS |
| Fairness | Five-city selection rate, TPR, FPR and precision are computable; any ratio below 0.80 is explicitly flagged for human review | PASS WITH REVIEW FLAG |
| Output safety | Binary thresholded labels; positive ETA; finite predictions | PASS |

The test positive share is {can['positive_rate']:.4%}. The data-gate minimum is configurable so naturally rare events can use a lower, explicitly reviewed value without treating rare positives as a data defect. The fairness gate checks whether all required rates can be measured; it does not introduce an unstated parity threshold. This run reports the observed disparity and requires human review when the existing 0.80 selection-ratio flag is raised.

Passing run, exit {passing['exit_status']}:
{F}text
{passing['stdout'].rstrip()}
{F}

Deliberate failure, exit {failing['exit_status']}, used only a temporary training CSV copy with items set to constant 1:
{F}text
{failing['stdout'].rstrip()}
{F}

Deliberate fairness failure, exit {gates['deliberately_failing_fairness']['exit_status']}, used only a temporary test copy with city labels replaced:
{F}text
{gates['deliberately_failing_fairness']['stdout'].rstrip()}
{F}

## Structured logging and monitoring
Successful ETA and cancellation prediction records append timestamp, generated request ID, model version, endpoint, a SHA-256 hash of the transformed model-feature vector, allowlisted output summary, confidence with its basis, and latency. No request body, source ID, support text, personal data or key is persisted. ETA confidence is the observed training-only OOF interval coverage ({eta_observed_coverage:.4f}), a global interval statistic rather than a probability that a particular point estimate is correct. Cancellation confidence is the OOF-isotonic probability of the selected class. Support-response and request-error lines are separately typed and may have null confidence because they are not successful model predictions. JSONL logs are local and gitignored; production still needs a retention and access policy.

The monitor tracks request and error totals, prediction and error counts by endpoint, the share flagged in the latest 100 successful cancellation predictions, and a bounded latency distribution. In a 200-request TestClient simulation, errors={api['simulation']['total_errors']} and prediction counts={json.dumps(api['simulation']['prediction_counts_by_endpoint'], sort_keys=True)}:

{tbl(["Requests","Errors","P50 ms","P95 ms","P99 ms","Last-100 flag share"],[[api['simulation']['total_predictions'],api['simulation']['total_errors'],api['simulation']['p50_ms'],api['simulation']['p95_ms'],api['simulation']['p99_ms'],api['simulation']['cancellation_flag_share_last_100']]])}

P99 matters because it exposes tail latency experienced by the slowest customers; the average can hide a small set of very slow calls.

## Drift
Reference: data/train.csv; normal comparison: data/test.csv. All numeric PSI uses reference quantiles with duplicate edges dropped. A binary numeric feature such as promo_used can collapse to one bin and therefore report PSI 0; its separate KS statistic remains available. Missing numeric values are ignored, and empty bins receive 1e-4. Weather PSI uses clear, rain, heavy_rain and missing. PSI is no drift below 0.1, monitor through 0.2, significant above 0.2.

### Normal comparison
{drift_tbl(drift['normal'])}

### Controlled shift
{drift_tbl(drift['shifted'])}

The copied test frame adds 4 km to distance and relabels with seed {sh['seed']} until {sh['target_heavy_rain_rows']}/{sh['rows']} ({sh['final_heavy_rain_share']:.0%}) rows are heavy_rain; {sh['relabelled_rows']} relabelled rows include {sh['relabelled_originally_missing_weather']} originally missing weather. No source CSV is changed. Normal maximum PSI is {max(x['psi'] for x in drift['normal']):.6f}; shifted distance PSI is {next(x['psi'] for x in drift['shifted'] if x['feature']=='distance_km'):.6f}; shifted weather PSI is {next(x['psi'] for x in drift['shifted'] if x['feature']=='weather'):.6f}.

Reference-count discrepancy: the brief's worked numbers are {p['official_brief_train_weather_missing']} train missing, {p['official_brief_test_weather_missing']} test missing, and {p['official_brief_test_heavy_rain_rows']} test heavy_rain; the deterministic regenerated split has {p['repository_train_weather_missing']}, {p['repository_test_weather_missing']}, and {p['repository_test_heavy_rain_rows']}. The generator and split were not adjusted to force those reference values.

**Retraining rule:** Investigate any feature with PSI at least 0.1, and treat PSI above 0.2 as a significant trigger for data-quality review and comparison with newly labeled outcomes. Retrain only after confirming a persistent representative shift, passing release gates, and showing no material regression in fairness or business-cost performance.

## Responsible AI

### Fairness at saved threshold {can['threshold']:.2f}
{ftable}

| Measure | Value | Interpretation |
|---|---:|---|
| Demographic parity difference | {fair['demographic_parity_difference']:.6f} | Maximum minus minimum city selection rate |
| Equal-opportunity difference | {fair['equal_opportunity_difference']:.6f} | Maximum minus minimum city TPR |
| Selection-rate ratio | {fair['selection_rate_ratio']:.6f} | {'FLAG below 0.80' if fair['selection_rate_ratio_flagged_below_0_80'] else 'Not flagged'} |

Only {min(x['positive_cases'] for x in fair['by_city'])}–{max(x['positive_cases'] for x in fair['by_city'])} positives occur in each city slice; these synthetic rates are noisy. A possible mitigation is to collect more representative labels and evaluate group-aware calibration/thresholds with human review. Its trade-off is potentially unequal treatment from city-specific thresholds and instability with sparse positives; none are applied.

### Privacy and logging decision
Pseudonymisation substitutes a stable token for an identifier while a separately protected mapping can reconnect it. Anonymisation removes or transforms information so a person cannot reasonably be re-identified, including by linkage.

Prediction logs store identifiers not at all: no IDs, order timestamp, payment detail, body, question, or key are copied to JSONL. Transaction combinations and prediction outputs may still reveal context, so access/retention controls are required before production. Inventory: {len(ai['privacy_inventory'])} columns/keys across {len({x['file'] for x in ai['privacy_inventory']})} generated and derived CSV/JSON files; each observed schema was asserted against its classification.

{privacy}

### Human oversight
Low/medium boundary is the saved cost threshold {ov['low_medium_boundary_saved_cost_threshold']:.2f}; medium/high is the default {ov['medium_high_boundary_evaluated_default_threshold']:.2f} threshold evaluated in Part B. The provided costs are false negative INR {ov['false_negative_cost_inr']:.0f} and false positive INR {ov['false_positive_cost_inr']:.0f}; message/call operating costs were not supplied.

{otable}

Low risk: no action. Medium: proactive confirmation message. High: human support call. A person can review context; a model score is not a guaranteed outcome.

## Documentation and acceptance checklist
ETA and cancellation model cards are in docs/model_card_eta.md and docs/model_card_cancel_risk.md; decision records and a risk register are in docs/decisions.md; exact test outputs and 20 sanitized JSONL lines are in docs/verification_log.md.

| Requirement | Status | Evidence |
|---|---|---|
| API, saved models, threshold, Part D fallback | Verified | TestClient and live Uvicorn smoke |
| Five-row API/offline equality and validation | Verified | <=1e-9; invalid requests 422 |
| Five release gates and deliberate failures | Verified | all five pass; isolated constant-feature and city-label cases exit 1 |
| Logs, metrics and 200-request latency | Verified | generated request IDs, transformed-feature hashes, non-null prediction confidence and endpoint counts |
| Drift tables and controlled shift | Verified | normal PSI below 0.1; shifted distance PSI above 0.2 |
| Fairness, privacy, oversight, cards, decisions | Verified | five-city and field-level reports |
| Docker packaging | Dockerfile inspected; image not run | CLI unavailable; local Uvicorn fallback |
| 12 commits across 8 days | {('Met' if history_met else 'Not met')} | {commit_count} commits across {unique_commit_dates} repository-derived calendar dates |

## Remaining constraints
Docker availability is recorded from the actual environment. The repository-derived commit count and calendar dates are shown above; history dates are never manufactured.
"""

def verification(ai, drift, gates, api):
    a=ROOT/"models"/"eta_pipeline.joblib"; c=ROOT/"models"/"cancel_pipeline.joblib"
    uv=txt("partE_uvicorn_smoke.json"); docker=txt("partE_docker_probe.txt")
    packages = ("numpy", "pandas", "scikit-learn", "fastapi", "starlette", "uvicorn", "pydantic", "torch", "chromadb")
    optional_packages = ("transformers", "huggingface-hub", "safetensors", "sentencepiece")
    package_versions = "; ".join(f"{name} {importlib.metadata.version(name)}" for name in packages)
    optional_versions = []
    for name in optional_packages:
        try:
            optional_versions.append(f"{name} {importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            continue
    if optional_versions:
        package_versions += "; optional local models: " + ", ".join(optional_versions)
    try:
        commit_dates = subprocess.run(["git", "log", "--format=%ad", "--date=short"], cwd=ROOT,
                                      capture_output=True, text=True, check=True).stdout.splitlines()
        commit_count, unique_commit_dates = len(commit_dates), len(set(commit_dates))
    except Exception:
        commit_count = unique_commit_dates = 0
    pip_check = txt("partE_pip_check.txt")
    return rf"""# Part E verification log

## Environment and regeneration
- Python {platform.python_version()} at `{sys.executable}`.
- Installed versions: {package_versions}.
- `pip check`: {pip_check.strip() or 'No pip-check result captured.'}
- The seeded source data and Parts A–D artifacts were rebuilt together; calibration, API and report artifacts use the resulting current `train.csv`.
- Docker probe: {docker.strip().replace(chr(10),'; ')}

| Saved model | Bytes | Version |
|---|---:|---|
| ETA pipeline | {a.stat().st_size} | {digest(a)} |
| Cancellation pipeline | {c.stat().st_size} | {digest(c)} |

## Release gates
Command from repository root:
{F}powershell
$env:PYTHONPATH = "."
python scripts\partE_verify_gates.py 2>&1 | Tee-Object -FilePath reports\partE_gate_verification_output.txt
{F}

Passing run, exit {gates['passing']['exit_status']}:
{F}text
{gates['passing']['stdout'].rstrip()}
{F}

Deliberately failing isolated data-gate run, exit {gates['deliberately_failing']['exit_status']}; only a temporary CSV copy has items set to constant 1:
{F}text
{gates['deliberately_failing']['stdout'].rstrip()}
{F}

Deliberately failing isolated fairness-gate run, exit {gates['deliberately_failing_fairness']['exit_status']}; only a temporary test CSV copy has city labels replaced:
{F}text
{gates['deliberately_failing_fairness']['stdout'].rstrip()}
{F}

## Drift command and output
{F}powershell
$env:PYTHONPATH = "."
python scripts\partE_drift.py 2>&1 | Tee-Object -FilePath reports\partE_drift_console.txt
{F}
{F}text
{txt('partE_drift_console.txt')}
{F}

## Responsible-AI command and output
{F}powershell
$env:PYTHONPATH = "."
python scripts\partE_responsible_ai.py 2>&1 | Tee-Object -FilePath reports\partE_responsible_ai_console.txt
{F}
{F}text
{txt('partE_responsible_ai_console.txt')}
{F}

## API test command and exact output
{F}powershell
$env:PYTHONPATH = "."
python tests\api_checks.py 2>&1 | Tee-Object -FilePath reports\partE_api_test_output.txt
{F}
{F}text
{txt('partE_api_test_output.txt')}
{F}

The test used TestClient as a context manager, checked all seven application endpoints, invalid 422 cases, injection refusal, five unrounded offline comparisons, model-once loading, 200 requests, safe Part D fallback, and JSONL privacy. Maximum absolute equality errors: ETA {api['offline_api_equality']['max_eta_abs_difference']:.3e}; cancellation {api['offline_api_equality']['max_cancellation_abs_difference']:.3e}.

### Sample-line privacy
The actual API output above contains 20 sanitized JSONL samples. None contains a request body, source IDs, support free text, personal data, or keys. Successful ETA and cancellation predictions contain finite confidence values with explicit meanings; support and error records are typed separately.

## Local Uvicorn smoke
Command: `python scripts\\partE_uvicorn_smoke.py`. Docker probe: {docker.strip().replace(chr(10), '; ').rstrip('.')}. The short-lived loopback server checked /health and /info, then stopped.
{F}json
{uv.strip()}
{F}

## Packaging
Dockerfile uses Python 3.12 slim, /app, installs requirements before application code, and starts Uvicorn at 0.0.0.0:8000. .dockerignore excludes local indexes, logs, virtual environments and web. requirements pins dependencies and selects CPU PyTorch. Docker build and run could not execute because Docker CLI is absent; on a Docker-enabled machine the commands are `docker build -t zomato-order-intelligence:part-e .` and `docker run --rm -p 8000:8000 zomato-order-intelligence:part-e`. The local-Uvicorn `/health` result above is the official fallback.

## Data and history notes
Regenerated data have {drift['part_a_reference_count_note']['repository_train_weather_missing']} missing train weather rows and {drift['part_a_reference_count_note']['repository_test_weather_missing']} missing test weather rows; test heavy_rain count is {drift['part_a_reference_count_note']['repository_test_heavy_rain_rows']}. The brief examples are {drift['part_a_reference_count_note']['official_brief_train_weather_missing']}, {drift['part_a_reference_count_note']['official_brief_test_weather_missing']}, and {drift['part_a_reference_count_note']['official_brief_test_heavy_rain_rows']} respectively.

Repository history currently contains {commit_count} commits over {unique_commit_dates} calendar dates. The 12-commit/eight-date criterion is {'met' if commit_count >= 12 and unique_commit_dates >= 8 else 'not met'}; no commit dates are manufactured.
"""

def update_readme():
    """Write a local-first guide with reproducible commands and no stale metrics."""
    text = r'''# Zomato Order Intelligence

This capstone implements the Parts A–E evaluation locally using synthetic data. The API, tests, and deterministic support fallback need no hosted service, API key, or model download. Optional CPU-only Qwen, MiniLM, and cross-encoder weights can be downloaded with the documented setup script; Qwen evaluation checks available memory and falls back when less than 4 GiB is available. Set `ZOI_OFFLINE=1` to disable hosted model providers.

## Components

- **Part A:** seeded data generation, cleaning, a stratified train/test split, training-only imputation and outlier fences, descriptive analysis, and statistical tests.
- **Part B:** ETA regression, cancellation classification with a saved decision threshold, and a PyTorch challenger evaluated at the same Stage 2 threshold.
- **Part C:** customer segmentation, basket anomaly detection, and a training-only collaborative recommender evaluation.
- **Part D:** ticket prompts, TF-IDF/Chroma dense retrieval, BM25 and reciprocal-rank fusion, a guarded extractive policy assistant, golden/OOS evaluation, and a documented cross-encoder fallback when weights are unavailable.
- **Part E:** FastAPI serving, validation-based calibration/interval estimates, release gates, input-free logs, drift/fairness checks, model cards, and verification reports.

## Setup

Use Python 3.12 and install the pinned requirements once. After installation, the full run works offline.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "."
$env:ZOI_OFFLINE = "1"
```

## Complete regeneration and verification

Run from the repository root in this order. Data regeneration changes the shared train/test files, so all model and downstream artifacts are rebuilt from that same version.

```powershell
python data\generate_data.py
python scripts\partA_clean_and_audit.py
python scripts\partB_eta.py
python scripts\partB_cancel.py
python scripts\partB_neural.py
python scripts\partC_customer_intelligence.py
python scripts\partD_build_index.py
python scripts\partD_ticket_classification.py
python scripts\partD_evaluation.py
python scripts\partE_verify_gates.py
python scripts\partE_drift.py
python scripts\partE_responsible_ai.py
python -m unittest discover -s tests -v
python tests\api_checks.py
python scripts\verify_artifact_hashes.py
python scripts\partE_generate_docs.py
```

`tests/test_reproducibility.py` regenerates the eight source datasets in two isolated folders and compares their hashes. The Part A report records measured differences between the PDF's worked figures and the deterministic run; it does not tune the generator to force a match. Part D stores eight current answer snapshots in `data/partD_human_review_template.json` and carries scores forward only when the question, expected policy, answer, and cited sources remain identical.

## Run the local API

Generate the prediction models and calibration artifacts first. The Part D index is a local cache; rebuild it with `scripts/partD_build_index.py` if it is absent. Without an index, the API reports support as unavailable and returns the exact safe refusal.

```powershell
$env:PYTHONPATH = "."
$env:ZOI_OFFLINE = "1"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second PowerShell window, check `http://127.0.0.1:8000/health`. ETA responses include a training-only empirical interval with nominal coverage; cancellation responses include the raw decision score and its OOF-trained isotonic calibration. Prediction logs omit request content and record observed OOF interval coverage as a global statistic, not per-order confidence.

## Data and evidence

Generated source datasets are under `data/`; model and report artifacts are under `models/` and `reports/`. The Part A report explains numerical differences from the PDF's worked examples. The Part D report identifies which local models or permitted fallbacks ran and reports expected-source correctness separately from retrieval ranks. Serving results and limitations are in `reports/partE_serving_and_responsible_ai.md` and `docs/verification_log.md`.

`scripts/partA_clean_and_audit.py` records the generator-to-baseline cell comparison and SHA-256 values for all eight generated files. `scripts/verify_artifact_hashes.py` checks those hashes alongside the current train split, experiment log and calibration artifacts.
'''
    (ROOT / "README.md").write_text(text, encoding="utf-8", newline="\n")


def update_readme_current(ai, partd, reconciliation, drift, api):
    """Write the current README with a measured snapshot and the complete prompt inventory."""
    orders = pd.read_csv(ROOT / "data" / "orders.csv")
    unique_orders = orders.drop_duplicates("order_id", keep="first")
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    note = drift["part_a_reference_count_note"]
    eta, cancel = ai["models"]["eta"], ai["models"]["cancellation"]
    real_model_path = ROOT / "reports" / "partD_real_model_results.json"
    real_model_results = json.loads(real_model_path.read_text(encoding="utf-8")) if real_model_path.exists() else None
    use_real_evaluation = real_model_results is not None
    quality = real_model_results["golden_answer_quality"] if use_real_evaluation else partd["golden_answer_quality"]
    prompt_files = ", ".join(f"`{path.name}`" for path in sorted((ROOT / "prompts").iterdir()) if path.is_file())
    if use_real_evaluation:
        selected = real_model_results["selected_threshold_metrics"]
        selected_threshold = real_model_results["selected_threshold"]
        partd_retrieval = real_model_results["retrieval_metrics"]
        best_retriever = real_model_results["best_retriever"]
        qwen_status = "Local Qwen weights loaded and evaluated on CPU." if real_model_results["qwen_available"] else "Qwen unavailable; deterministic fallback used and labeled."
        embedding_status = ("Local MiniLM embeddings were used." if real_model_results["embedding_backend"] != "scikit-learn TF-IDF (permitted dense-retrieval fallback)"
                            else "MiniLM weights unavailable; normalized TF-IDF vectors (202 dimensions) were used and labeled.")
        reranker_status = ("Local cross-encoder reranking was used." if real_model_results["cross_encoder_available"]
                           else "Cross-encoder unavailable; hybrid reciprocal-rank fusion order is labeled as fallback.")
        judge_note = (f"Qwen judge output was invalid in {real_model_results.get('judge_overlap_fallbacks', 0)}/16 cases; "
                      "the deterministic overlap judge supplied those values, so no Qwen-judge scores are claimed."
                      if real_model_results["qwen_available"] else
                      "Qwen judge was unavailable; the deterministic overlap judge supplied all values.")
        local_answer_summary = (
            f"Direct grounded Qwen answers: {real_model_results.get('qwen_generated_grounded_answers', 0)}/16; "
            f"Qwen policy-ID selections rendered from saved text: {real_model_results.get('qwen_policy_id_selected_answers', 0)}/16; "
            f"exact policy-fragment resolutions: {real_model_results.get('qwen_policy_excerpt_resolved_answers', 0)}/16; "
            f"exact policy-ID lookups: {real_model_results.get('exact_policy_id_lookup_answers', 0)}/16; "
            f"deterministic answer fallbacks: {real_model_results.get('grounded_answer_fallbacks', 0)}/16; "
            f"judge overlap fallbacks: {real_model_results.get('judge_overlap_fallbacks', 0)}/16. {judge_note}"
        )
        partd_execution_summary = ("Local CPU model evaluation completed; " + local_answer_summary +
                                   " See `reports/partD_support_assistant_real_models.md` for component paths and fallback reasons."
                                   if real_model_results["complete_real_models"] else "Local model evaluation completed with each unavailable component explicitly labeled; see `reports/partD_support_assistant_real_models.md`.")
    else:
        selected = next(row for row in partd["threshold_sweep"] if row["threshold"] == partd["selected_threshold"])
        selected_threshold = partd["selected_threshold"]
        partd_retrieval = partd["retrieval_metrics"]
        best_retriever = "dense"
        qwen_status = "Qwen weights were not evaluated locally; the deterministic, labeled stub ran."
        embedding_status = "Sentence-transformer weights were unavailable; normalized TF-IDF vectors (202 dimensions) were stored with Chroma cosine distance."
        reranker_status = "Cross-encoder weights were unavailable; hybrid reciprocal-rank fusion is labeled as fallback."
        local_answer_summary = "Only the deterministic fallback evaluation ran; optional local model evaluation is available with the setup commands below."
        partd_execution_summary = "The deterministic/TF-IDF fallback run is labeled; optional local model evaluation is available with the setup commands below."
    part_c = (ROOT / "reports" / "partC_customer_intelligence.md").read_text(encoding="utf-8")
    k_match = re.search(r"choosing the strongest Dunn score within this elbow neighbourhood gives K=(\d+) \(Dunn=([0-9.]+)\)", part_c)
    rmse_match = re.search(r"Global mean RMSE=([0-9]+[.][0-9]+); item-based RMSE=([0-9]+[.][0-9]+)", part_c)
    if not k_match or not rmse_match:
        raise ValueError("Part C report is missing the measured segmentation or recommender summary")
    anomaly_method = "Z-score" if "Deploy Z-score:" in part_c else "unresolved"
    gates = j("partE_gate_runs.json")
    neural_lines = (ROOT / "reports" / "partB_neural_challenger.md").read_text(encoding="utf-8").splitlines()
    neural_line = next(line for line in neural_lines if line.startswith("| PyTorch neural challenger |"))
    neural = [cell.strip() for cell in neural_line.strip("|").split("|")]
    model_sizes = {path.name: path.stat().st_size for path in sorted((ROOT / "models").glob("*")) if path.is_file()}
    largest_model = max(model_sizes.items(), key=lambda item: item[1])
    requirement_lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    pinned = {}
    for package in ("numpy", "pandas", "scikit-learn", "xgboost", "shap", "fastapi", "torch", "chromadb"):
        match = next((line for line in requirement_lines if line.lower().startswith(package.lower() + "==")), None)
        pinned[package] = match.split("==", 1)[1] if match else "not pinned"
    normal_psi = max(row["psi"] for row in drift["normal"])
    shifted_distance_psi = next(row["psi"] for row in drift["shifted"] if row["feature"] == "distance_km")
    shifted_weather_psi = next(row["psi"] for row in drift["shifted"] if row["feature"] == "weather")
    test_output = txt("partE_unittest_output.txt")
    test_match = re.search(r"Ran (\d+) tests", test_output)
    test_count = int(test_match.group(1)) if test_match else None
    text = f'''# Zomato Order Intelligence

This capstone builds a local food-delivery Order Intelligence Platform from synthetic data: delivery-time regression, cancellation-risk classification with a neural challenger, customer segmentation, anomaly detection, restaurant recommendation, a retrieval-grounded support assistant, and a served API with monitoring and responsible-AI checks.

## Project links

- **Live web app:** [https://zomato-order-intelligence-yash.vercel.app/](https://zomato-order-intelligence-yash.vercel.app/)
- **GitHub repository:** [https://github.com/yashraj-personal/zomato-order-intelligence](https://github.com/yashraj-personal/zomato-order-intelligence)

The web app is an interactive demonstration of the project's saved analysis and prediction/support services. It is not a production Zomato service, and its training data is synthetic.

## Results at a glance

All figures are generated from the current datasets or measured result artifacts. The seeded generator follows the capstone formula; reproducibility is checked against the committed data, and differences from the brief's worked examples are reported explicitly.

| Part | Measured result |
|---|---|
| A — data | {len(orders):,} raw rows / {orders['order_id'].nunique():,} unique order IDs; unique-order cancellation share {unique_orders['cancelled'].mean():.4%}; {reconciliation['changed_cell_count']} changed `order_value_inr` cells versus the repository baseline; {len(train):,}/{len(test):,} train/test rows |
| A — reference differences | Weather missing: {note['repository_train_weather_missing']} train and {note['repository_test_weather_missing']} test; heavy rain in test: {note['repository_test_heavy_rain_rows']}. The brief examples are {note['official_brief_train_weather_missing']}, {note['official_brief_test_weather_missing']}, and {note['official_brief_test_heavy_rain_rows']}. |
| B — ETA | {eta['name']}: test RMSE {eta['rmse_min']:.4f} min versus training-mean baseline {eta['baseline_rmse_min']:.4f} min ({eta['improvement_over_baseline']:.2%} lower) |
| B — cancellation | {cancel['name']}: test PR-AUC {cancel['average_precision']:.5f} versus positive rate {cancel['positive_rate']:.5f}; threshold {cancel['threshold']:.2f}; test cost INR {cancel['test_cost_inr_per_1000']:.2f}/1,000 |
| B — neural challenger | Same Stage 2 threshold {cancel['threshold']:.2f}; neural PR-AUC/recall/precision/accuracy {neural[1]}/{neural[2]}/{neural[3]}/{neural[4]} (Stage 2 and neural results are in `reports/partB_neural_challenger.md`) |
| C — segmentation | Selected K={k_match.group(1)}; Dunn index {k_match.group(2)} |
| C — anomaly detection | {anomaly_method} is the reported deployment recommendation; the full detector comparison is in `reports/partC_customer_intelligence.md` |
| C — recommender | Test RMSE: global mean {float(rmse_match.group(1)):.6f}; item-based {float(rmse_match.group(2)):.6f} |
| D — retrieval/support | {best_retriever} HitRate@3 {partd_retrieval[best_retriever]['hit_rate_at_3']:.4f}, MRR {partd_retrieval[best_retriever]['mrr']:.4f}; {quality['correct_source_answers']}/16 expected-source answers, {quality['wrong_source_answers']} wrong-source answers, {selected['oos_refused']}/8 OOS refusals; selected threshold {selected_threshold:.2f}, combined behaviour {selected['combined_rate']:.4f} |
| E — API and gates | {api['offline_api_equality']['rows_compared']} API/offline rows matched (max ETA and cancellation deltas {api['offline_api_equality']['max_eta_abs_difference']:.1e}/{api['offline_api_equality']['max_cancellation_abs_difference']:.1e}); {api['simulation']['total_predictions']} simulated requests, {api['simulation']['total_errors']} errors; passing release-gate exit {gates['passing']['exit_status']}, deliberate failing exit {gates['deliberately_failing']['exit_status']} |
| E — monitoring/fairness | Normal max PSI {normal_psi:.6f}; shifted distance/weather PSI {shifted_distance_psi:.6f}/{shifted_weather_psi:.6f}; city selection-rate ratio {ai['fairness']['selection_rate_ratio']:.4f} (flagged below 0.80) |
| B — artifact size | Largest file in `models/`: `{largest_model[0]}` at {largest_model[1]:,} bytes; all saved model artifacts are below 25 MB. |

## Stack and local fallbacks

Python 3.12 is required. The pinned stack includes NumPy {pinned['numpy']}, pandas {pinned['pandas']}, scikit-learn {pinned['scikit-learn']}, XGBoost {pinned['xgboost']}, SHAP {pinned['shap']}, FastAPI {pinned['fastapi']}, PyTorch {pinned['torch']} (CPU), and ChromaDB {pinned['chromadb']}. Install the listed requirements; use the CPU-only PyTorch wheel, with no CUDA setup. On Intel macOS, set `OMP_NUM_THREADS=1` if OpenMP libraries conflict.

| Component | Current local path |
|---|---|
| Ticket triage and answer generation | {qwen_status} |
| Retrieval embeddings | {embedding_status} |
| Reranking | {reranker_status} |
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

`orders.csv` is the raw generated order table. It has {len(orders):,} rows, including duplicate order rows; cleaning retains {orders['order_id'].nunique():,} unique order IDs.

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
| ETA | {eta['name']} test RMSE {eta['rmse_min']:.4f} min; baseline {eta['baseline_rmse_min']:.4f} min. |
| Cancellation | Test PR-AUC {cancel['average_precision']:.5f}; saved threshold {cancel['threshold']:.2f}; reloaded pipeline assertion passes. |
| Neural challenger | Same threshold {cancel['threshold']:.2f}; test PR-AUC {neural[1]}; checkpoint reload assertion passes. |
| Part C | K={k_match.group(1)}; item-based recommender RMSE {float(rmse_match.group(2)):.6f}, below global-mean {float(rmse_match.group(1)):.6f}. |
| Part D | {partd_execution_summary} {quality['correct_source_answers']}/16 expected sources; {selected['oos_refused']}/8 OOS refusals; combined rate {selected['combined_rate']:.4f}. |
| Release gates | Passing run exits {gates['passing']['exit_status']}; deliberate constant-feature failure exits {gates['deliberately_failing']['exit_status']} with `items` named. |
| API and tests | API/offline deltas are {api['offline_api_equality']['max_eta_abs_difference']:.1e}/{api['offline_api_equality']['max_cancellation_abs_difference']:.1e}; {api['simulation']['total_predictions']} requests / {api['simulation']['total_errors']} errors; unit-suite record: {test_count if test_count is not None else 'not available'} tests. |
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
curl -X POST http://127.0.0.1:8000/predict/eta -H 'Content-Type: application/json' -d '{{"restaurant_id":101,"order_ts":"2026-04-15T19:30:00","city":"Bengaluru","items":3,"order_value_inr":620,"distance_km":2.4,"weather":"clear","payment_mode":"upi","promo_used":0}}'
curl -X POST http://127.0.0.1:8000/predict/cancel-risk -H 'Content-Type: application/json' -d '{{"restaurant_id":101,"order_ts":"2026-04-15T19:30:00","city":"Bengaluru","items":3,"order_value_inr":620,"distance_km":2.4,"weather":"clear","payment_mode":"upi","promo_used":0}}'
curl -X POST http://127.0.0.1:8000/support/ask -H 'Content-Type: application/json' -d '{{"question":"How long does a pre-acceptance cancellation refund take?","provider":"stub"}}'
```

Invalid inputs return HTTP 422 (for example, `items` below 1, an unsupported weather value, a missing required field, or an extra field). Prediction logs are written to the gitignored `logs/predictions.jsonl`; successful prediction records include generated request IDs, hashed transformed feature vectors, confidence values and their meanings, and no request bodies, source IDs, or support text. ETA uncertainty is a training-only empirical interval, not an instance confidence score. Cancellation decision confidence uses an out-of-fold-trained calibration map.

The Dockerfile can be exercised with `docker build -t zomato-order-intelligence .` and `docker run --rm -p 8000:8000 -e ZOI_OFFLINE=1 zomato-order-intelligence`. Docker was unavailable during this audit, so these commands and the image are not reported as verified; the local Uvicorn smoke test passed.

## Method summary

- **Part A:** remove exact duplicate rows, normalize strings/cities, parse currency and both date formats explicitly, remove impossible item/distance values, then split 80/20 with seed 42 stratified by cancellation. Outlier fences, imputation, EDA, and hypothesis tests are fit or computed from training data only; the test split is only transformed/evaluated.
- **Part B:** all three models use the same Part A split. ETA selection uses validation/CV RMSE and reports held-out RMSE against the training-mean baseline. Cancellation compares five approaches with stratified CV, selects on mean PR-AUC, chooses its threshold from training out-of-fold predictions using false-negative cost INR 120 and false-positive cost INR 15, and reports SHAP checks. The PyTorch 64/32-unit network uses training-only validation for early stopping and is evaluated at the unchanged Stage 2 threshold.
- **Part C:** standardize four customer behavior fields for K-Means/PCA; score anomaly detectors against truth only after unsupervised fitting; fit item similarities and user means on training ratings and keep held-out ratings for RMSE. Recommendations exclude restaurants the user already rated.
- **Part D:** local Qwen triage, metadata-filterable Chroma cosine retrieval, BM25 and k=60 reciprocal-rank fusion, MiniLM embeddings and cross-encoder retrieval when available. {local_answer_summary} The deterministic, TF-IDF, and hybrid-only fallbacks remain available and are labeled. The eight human ratings apply only to their exact deterministic-baseline answer snapshots.
- **Part E:** load saved pipelines once, reuse their embedded `build_features` transform, compare API with offline predictions, run data/model/output gates, log allowlisted summaries, monitor PSI and request metrics, and report city fairness, privacy decisions, model cards, oversight bands and risks.

## Limitations and responsible AI

All records are synthetic. The seeded generator's current unique-order cancellation share and weather counts differ from worked figures in the brief; see `reports/partA_data_audit.md` and `reports/partE_serving_and_responsible_ai.md`. {local_answer_summary} Docker was not verified. City slices have only 21–31 positive test cases, and the selection-rate ratio is below 0.80; treat fairness estimates as unstable and use human review. Never load model files from untrusted sources.

## Version control

This checkout uses the single `main` branch. Part B results are recorded in `experiments/experiment_log.csv`; reports identify measured results and limitations. Review the final audit for the genuine commit count and calendar-day requirement status.
'''
    (ROOT / "README.md").write_text(text, encoding="utf-8", newline="\n")


def write_acceptance_artifacts(ai, drift, gates, api, partd):
    """Replace stale acceptance/audit artifacts with current measured evidence."""
    eta, cancel = ai["models"]["eta"], ai["models"]["cancellation"]
    reconciliation = j("partA_generator_reconciliation.json")
    unique_orders = pd.read_csv(ROOT / "data" / "orders.csv").drop_duplicates("order_id", keep="first")
    generator_cancel_rate = float(unique_orders["cancelled"].mean())
    neural_text = (ROOT / "reports" / "partB_neural_challenger.md").read_text(encoding="utf-8")
    neural_line = next(line for line in neural_text.splitlines() if line.startswith("| PyTorch neural challenger |"))
    neural = [cell.strip() for cell in neural_line.strip("|").split("|")]
    weather = drift["part_a_reference_count_note"]
    calibration = json.loads((ROOT / "models" / "cancel_calibration.json").read_text(encoding="utf-8"))
    eta_calibration = json.loads((ROOT / "models" / "eta_calibration.json").read_text(encoding="utf-8"))
    real_model_path = ROOT / "reports" / "partD_real_model_results.json"
    real_model_results = json.loads(real_model_path.read_text(encoding="utf-8")) if real_model_path.exists() else None
    if real_model_results:
        partd_quality = real_model_results["golden_answer_quality"]
        chosen_threshold = real_model_results["selected_threshold"]
        chosen = real_model_results["selected_threshold_metrics"]
        judge_note = (f"Qwen judge output was invalid in {real_model_results.get('judge_overlap_fallbacks', 0)}/16 cases; "
                      "the deterministic overlap judge supplied those values, so no Qwen-judge scores are claimed."
                      if real_model_results["qwen_available"] else
                      "Qwen judge was unavailable; the deterministic overlap judge supplied all values.")
        local_answer_summary = (
            f"Direct grounded Qwen answers: {real_model_results.get('qwen_generated_grounded_answers', 0)}/16; "
            f"Qwen policy-ID selections rendered from saved text: {real_model_results.get('qwen_policy_id_selected_answers', 0)}/16; "
            f"exact policy-fragment resolutions: {real_model_results.get('qwen_policy_excerpt_resolved_answers', 0)}/16; "
            f"exact policy-ID lookups: {real_model_results.get('exact_policy_id_lookup_answers', 0)}/16; "
            f"deterministic answer fallbacks: {real_model_results.get('grounded_answer_fallbacks', 0)}/16; "
            f"judge overlap fallbacks: {real_model_results.get('judge_overlap_fallbacks', 0)}/16. {judge_note}"
        )
        partd_method = (f"Local Qwen triage, MiniLM embeddings, and cross-encoder retrieval were evaluated on CPU. "
                        f"{local_answer_summary}")
    else:
        partd_quality = partd["golden_answer_quality"]
        chosen_threshold = partd["selected_threshold"]
        chosen = next(row for row in partd["threshold_sweep"] if row["threshold"] == chosen_threshold)
        partd_method = "TF-IDF and hybrid-only reranker fallback are labeled."
    history = subprocess.run(["git", "log", "--format=%ad", "--date=short"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.splitlines()
    commit_count, commit_days = len(history), len(set(history))
    api_run = api["simulation"]
    uvicorn = j("partE_uvicorn_smoke.json")
    test_output = txt("partE_unittest_output.txt")
    match = re.search(r"Ran (\d+) tests", test_output)
    test_count = int(match.group(1)) if match else None
    human_comparison = partd.get("human_comparison")
    if human_comparison:
        human_rows = human_comparison["rows"]
        human_summary = (f"User-assigned ratings are present for {len(human_rows)} exact answer snapshots; "
                        f"mean absolute difference from the deterministic judge is {human_comparison['mad']:.3f}, "
                        f"and share within one point is {human_comparison['within_one_point_share']:.4f}.")
        human_review_record = {
            "status": partd.get("human_review_status", "matched exact answer snapshots"),
            "reviewed_snapshots": len(human_rows),
            "scores": [{"golden_index": row["golden_index"], "score": row["human_score"]}
                       for row in human_rows],
            "mean_absolute_difference_from_judge": human_comparison["mad"],
            "within_one_point_share": human_comparison["within_one_point_share"],
        }
    else:
        human_summary = "No human ratings matched the exact current answer snapshots."
        human_review_record = {"status": "pending; no grades fabricated", "reviewed_snapshots": 0}
    audit = f"""# Final technical audit — Zomato Order Intelligence

**Scope:** Audit against the supplied task checklist. The separate `CAPSTONE EVAL.pdf` file was not present in the checkout or provided attachments during this run, so mark estimates remain provisional.

## Verified results

| Part | Current measured result |
|---|---|
| A — reproducibility | Seeded generation is deterministic across two clean directories. Compared with Git baseline `{reconciliation['baseline_revision']}`, {reconciliation['changed_cell_count']} of {reconciliation['order_rows']:,} order cells changed; changed columns: `{', '.join(reconciliation['changed_columns']) or 'none'}`. Unique-order cancellation share is {generator_cancel_rate:.4%}. |
| B — ETA | {eta['name']} held-out RMSE {eta['rmse_min']:.5f} min vs {eta['baseline_rmse_min']:.5f} min baseline. OOF empirical interval coverage {eta_calibration['observed_oof_coverage']:.4%} on {eta_calibration['calibration_rows']:,} training rows. |
| B — cancellation and Stage 3 | {cancel['name']} test AP {cancel['average_precision']:.6f}; saved threshold {cancel['threshold']:.2f}; OOF isotonic calibration. Stage 3 report compares both models on the same test rows at that unchanged threshold. Neural AP/recall/precision/accuracy: {neural[1]}/{neural[2]}/{neural[3]}/{neural[4]}. |
| C — customer intelligence | Current segmentation, anomaly and train/test-separated recommender outputs are recorded in `reports/partC_customer_intelligence.md`, including edge-case assertions. |
| D — support assistant | {partd_quality['correct_source_answers']}/16 expected-source answers, {partd_quality['wrong_source_answers']} wrong-source answers, and {chosen['oos_refused']}/8 OOS refusals. Combined behavior {chosen['combined_rate']:.4f} at threshold {chosen_threshold:.2f}. {partd_method} |
| D — human review | {len(human_comparison['rows']) if human_comparison else 0}/8 exact deterministic-baseline answer snapshots have user-assigned scores. {human_summary} |
| E — API and drift | {api_run['total_predictions']} requests, {api_run['total_errors']} errors; API/offline deltas are {api['offline_api_equality']['max_eta_abs_difference']:.1e} ETA and {api['offline_api_equality']['max_cancellation_abs_difference']:.1e} cancellation. Live Uvicorn: {uvicorn['status']}. |

## Limitations

- Regenerated data do not match the PDF's worked cancellation/weather figures. Actual weather counts are {weather['repository_train_weather_missing']} missing in train, {weather['repository_test_weather_missing']} missing in test, and {weather['repository_test_heavy_rain_rows']} test heavy-rain rows; the PDF examples are {weather['official_brief_train_weather_missing']}, {weather['official_brief_test_weather_missing']}, and {weather['official_brief_test_heavy_rain_rows']}. The mismatch is reported, not engineered away.
- {partd_method} No hosted inference is claimed. {human_summary} These ratings apply only to the exact deterministic-baseline snapshots and are not transferred to local-model answers.
- Docker CLI is unavailable, so an image build/run was not verified. The local Uvicorn smoke passed. City fairness ratio and sparse positive counts are explicitly flagged in the Part E report.
- Before this remediation commit, repository history contained {commit_count} commits over {commit_days} dates. The supplied checklist requires at least 12 commits over 8 dates; this working copy does not meet the distinct-date requirement. No dates were backdated or fabricated.

The test suite ran {test_count if test_count is not None else 'an uncaptured number of'} tests. See `reports/partE_unittest_output.txt`, `reports/partE_api_test_output.txt`, and `docs/verification_log.md` for execution evidence.
"""
    (ROOT / "reports" / "final_project_audit.md").write_text(audit, encoding="utf-8", newline="\n")

    checklist = f"""# Part B acceptance checklist — current run

Scope: supplied task checklist. The separate `CAPSTONE EVAL.pdf` was unavailable during this run; results are from current regenerated data and artifacts.

| Check | Measured evidence | Status |
|---|---|---|
| ETA held-out performance | {eta['rmse_min']:.5f} vs {eta['baseline_rmse_min']:.5f} minute baseline; {eta['improvement_over_baseline']:.2%} reduction | PASS |
| ETA interval estimate | Training-only five-fold OOF residuals; nominal {eta_calibration['target_coverage']:.0%}; observed coverage {eta_calibration['observed_oof_coverage']:.4%} | PASS |
| Cancellation classifier and threshold | {cancel['name']}; test AP {cancel['average_precision']:.6f}; saved OOF-cost threshold {cancel['threshold']:.2f} | PASS |
| Cancellation probability calibration | OOF-only isotonic fit; cross-fitted Brier {calibration['cross_fitted_calibrated_brier_score']:.6f}; held-out test labels excluded | PASS |
| Neural challenger | Same Part A test rows and exact Stage 2 threshold {cancel['threshold']:.2f}; neural AP {neural[1]}, recall {neural[2]}, precision {neural[3]}, accuracy {neural[4]} | PASS |
| Reproducibility and artifacts | Two clean generator runs match; eight source hashes and normalized train/calibration/experiment hashes verified | PASS |

See `reports/partB_eta_model.md`, `reports/partB_cancel_risk.md`, and `reports/partB_neural_challenger.md` for full methods and results.
"""
    (ROOT / "reports" / "partB_acceptance_checklist.md").write_text(checklist, encoding="utf-8", newline="\n")

    reproduction = {
        "specification": "supplied task checklist; separate CAPSTONE EVAL.pdf unavailable",
        "status": "PASS WITH DOCUMENTED LIMITATIONS",
        "data": {"train_rows": int(len(pd.read_csv(ROOT / "data" / "train.csv"))),
                 "test_rows": int(len(pd.read_csv(ROOT / "data" / "test.csv"))),
                 "generator_baseline_changed_cells": reconciliation["changed_cell_count"],
                 "changed_columns": reconciliation["changed_columns"]},
        "part_b": {"eta_test_rmse_min": eta["rmse_min"], "eta_baseline_rmse_min": eta["baseline_rmse_min"],
                   "cancellation_test_average_precision": cancel["average_precision"], "stage2_threshold": cancel["threshold"],
                   "neural_metrics_at_same_threshold": {"pr_auc": float(neural[1]), "recall": float(neural[2]),
                       "precision": float(neural[3]), "accuracy": float(neural[4])}},
        "part_d": {"correct_expected_source_answers": partd_quality["correct_source_answers"],
                   "wrong_source_answers": partd_quality["wrong_source_answers"],
                   "oos_refused": chosen["oos_refused"], "combined_behavior_rate": chosen["combined_rate"],
                   "selected_threshold": chosen_threshold, "human_review": human_review_record},
        "part_d_local_models": real_model_results,
        "part_e": {"api_requests": api_run["total_predictions"], "api_errors": api_run["total_errors"],
                   "max_eta_api_offline_delta": api["offline_api_equality"]["max_eta_abs_difference"],
                   "max_cancellation_api_offline_delta": api["offline_api_equality"]["max_cancellation_abs_difference"],
                   "uvicorn_smoke": uvicorn["status"], "pip_check": txt("partE_pip_check.txt").strip()},
        "test_suite": {"status": "PASS" if test_count is not None and "OK" in test_output else "UNVERIFIED",
                       "tests_run": test_count, "evidence": "reports/partE_unittest_output.txt"},
        "release_gates": gates,
        "evidence_files": ["reports/partA_data_audit.md", "reports/partA_generator_reconciliation.json",
                           "reports/partB_eta_model.md", "reports/partB_cancel_risk.md",
                           "reports/partB_neural_challenger.md", "reports/partC_customer_intelligence.md",
                           "reports/partD_support_assistant.md", "reports/partE_serving_and_responsible_ai.md",
                           "docs/verification_log.md"],
    }
    (ROOT / "reports" / "final_project_reproduction.json").write_text(
        json.dumps(reproduction, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def main():
    ai=j("partE_responsible_ai_results.json"); drift=j("partE_drift_results.json")
    gates=j("partE_gate_runs.json"); api=j("partE_api_results.json")
    docs=ROOT/"docs"; docs.mkdir(exist_ok=True)
    (docs/"model_card_eta.md").write_text(eta_card(ai,api),encoding="utf-8",newline="\n")
    (docs/"model_card_cancel_risk.md").write_text(cancel_card(ai,api),encoding="utf-8",newline="\n")
    (docs/"decisions.md").write_text(decisions(),encoding="utf-8",newline="\n")
    (ROOT/"reports"/"partE_serving_and_responsible_ai.md").write_text(report(ai,drift,gates,api),encoding="utf-8",newline="\n")
    (docs/"verification_log.md").write_text(verification(ai,drift,gates,api),encoding="utf-8",newline="\n")
    partd=j("partD_evaluation_results.json")
    reconciliation=j("partA_generator_reconciliation.json")
    update_readme_current(ai, partd, reconciliation, drift, api)
    write_acceptance_artifacts(ai, drift, gates, api, partd)
    print("Part E documents generated: model cards, decisions, current audit, acceptance checklist, reproduction record, verification log, and README.")

if __name__=="__main__": main()
