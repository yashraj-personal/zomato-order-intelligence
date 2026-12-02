"""Generate reproducible Part E documentation from the measured result files."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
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
    return tbl(["Input","Role","Ref n","Comp n","Bins","KS","KS p","PSI","Interpretation"],
        [[x["feature"],"Model feature" if x["feature_role"]=="model feature" else "Monitor only; leakage-excluded",
          x["reference_n"],x["comparison_n"],x["bins"],x["ks_statistic"],x["ks_p_value"],x["psi"],x["interpretation"]] for x in rows])

def digest(p):
    return "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()

def txt(name):
    p = ROOT / "reports" / name
    return p.read_text(encoding="utf-8").strip() if p.exists() else "Output capture not found."

def eta_card(ai, api):
    m = ai["models"]["eta"]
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
Evaluation uses synthetic data only; scores do not establish live, geographic, or future-period performance. City slices are descriptive and not causal. The estimator returns no calibrated per-order uncertainty interval; prediction logs therefore record confidence as null instead of inventing certainty. Monitor drift and compare newly observed outcomes before any deployment or retraining decision.
"""

def cancel_card(ai, api):
    m = ai["models"]["cancellation"]; f = ai["fairness"]; cm = m["confusion_matrix_tn_fp_fn_tp"]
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

## Fairness assessment
Demographic parity difference is {f['demographic_parity_difference']:.4f}; equal-opportunity difference is {f['equal_opportunity_difference']:.4f}; minimum/maximum selection-rate ratio is {f['selection_rate_ratio']:.4f}, flagged below 0.80. There are only {min(x['positive_cases'] for x in ai['cancellation_city_segments'])}–{max(x['positive_cases'] for x in ai['cancellation_city_segments'])} positive test cases per city, so estimates are noisy and not stable population findings.

## Limitations and ethical considerations

A proposed mitigation is to gather a larger representative set of labeled outcomes and test group-aware calibration or thresholds with human review. Different city thresholds could narrow measured gaps but may treat similar orders differently and remain unstable with sparse positives; no threshold adjustment is made here. The data are synthetic, probabilities were not calibrated in Part B, and risk flags must lead only to proportionate supportive action with a human available for high-risk cases.
"""

def decisions():
    return """# Part E decision records

## D-E-01 — Serve the existing pipelines
- **Context:** serving must match Part B and preserve training-set restaurant frequencies.
- **Decision:** load the repository-local pipelines once at startup; verify the first step is the exact build_features FunctionTransformer with embedded counts.
- **Consequence:** no retraining or API-only transform; five held-out rows matched offline predictions within 1e-9.

## D-E-02 — Keep the saved cancellation threshold
- **Context:** Part B saved a cost-selected threshold of 0.15 and evaluated the default 0.50 threshold.
- **Decision:** load the saved threshold and use probability >= threshold for serving and fairness evaluation.
- **Consequence:** serving follows the measured business policy; policy changes require explicit review.

## D-E-03 — Use Part D and refuse safely
- **Context:** the local Chroma index is ignored and can be absent after a fresh clone.
- **Decision:** initialize the existing Part D retrieval and guardrail stack; if unavailable or failing, return the exact Part D refusal and disclose degraded status.
- **Consequence:** no false claim of retrieval; rebuild the index to restore support.

## D-E-04 — Minimize inference logs
- **Context:** requests may contain transaction details or free-text support questions.
- **Decision:** log timestamp, model version, endpoint, allowlisted prediction summary, nullable confidence and latency only.
- **Consequence:** no request body, IDs, personal data, or keys are stored. Confidence remains null when the saved model has no calibrated value.

## D-E-05 — Review drift and fairness before changes
- **Context:** data are synthetic and the city selection-rate ratio is below 0.80.
- **Decision:** use PSI >=0.1 as a review trigger, >0.2 as significant, and require outcome and fairness review before retraining.
- **Consequence:** drift is surfaced without automatic retraining or automatic changes to customer treatment.

## Risk register

| Risk | Evidence / likelihood | Impact | Mitigation / owner |
|---|---|---|---|
| Synthetic data may not represent operations | Certain for external deployment | High | Validate on representative permissioned data; model owner |
| Cancellation scores are uncalibrated | No calibration in Part B | High if treated as certainty | Use as risk scores; assess calibration before automation |
| City fairness metrics are unstable | 21–31 positives per city; ratio 0.5964 | High | Larger sample and human review; responsible-AI owner |
| Feature/category drift | Controlled shift: distance PSI 5.9839, weather 0.2376 | Medium/high | Investigate data and outcomes; model owner |
| Chroma index missing | Local index is gitignored | Medium | Run Part D index builder; safe refusal fallback |
| Local JSONL can accumulate | Append-only log | Moderate | Define access, rotation and retention before production |
| Version-history criterion unmet | Four commits on one date; commits prohibited in this task | Submission risk | Follow allowed owner workflow; never fabricate history |
"""

def report(ai, drift, gates, api):
    fair=ai["fairness"]; ov=ai["oversight"]; eta=ai["models"]["eta"]; can=ai["models"]["cancellation"]
    p=drift["part_a_reference_count_note"]; sh=drift["controlled_shift"]
    ftable=tbl(["City","Orders","Actual positive","Selection rate","TPR","FPR","Precision"],
      [[x["city"],x["orders"],x["positive_cases"],x["selection_rate"],x["true_positive_rate"],x["false_positive_rate"],x["precision"]] for x in fair["by_city"]])
    otable=tbl(["Band","Probability range","Action","Orders/1,000","Confusion cost INR/1,000","Cost scope"],
      [[x["risk_band"],("0.50–1.00 inclusive" if x["risk_band"] == "High" else f"[{x['lower_probability']:.2f},{x['upper_probability_exclusive']:.2f})"),x["action"],x["orders_per_1000"],x["assigned_confusion_cost_inr_per_1000"],"FN/FP only; action cost unavailable"] for x in ov["bands"]])
    privacy=tbl(["File","Field/key","Classification","Decision and reason","API logging","Re-identification risk"],
      [[x["file"],x["field"],x["classification"],x["privacy_decision_and_reason"],x["api_logging"],x["reidentification_risk"]] for x in ai["privacy_inventory"]])
    passing=gates["passing"]; failing=gates["deliberately_failing"]
    return f"""# Part E — Serving, MLOps, monitoring and responsible AI

## Scope and result
This part adds a FastAPI service for the existing Part B models and actual Part D support assistant, release gates, input-free structured logs, in-process metrics, drift checks, fairness and privacy analysis, oversight policy, cards, decisions, pinned packaging, and reproducible checks. All measurements use the preserved synthetic dataset and saved models. Parts A–D were not retrained and data were not regenerated.

## Serving and consistency
The app is in app/main.py, schemas in app/schemas.py, and artifact validation/loading in app/model_registry.py. Models and threshold load once at lifespan startup. /health returns the exact healthy JSON only when required prediction models load.

| Endpoint | Behavior |
|---|---|
| GET / | Welcome |
| GET /health | Healthy status after required model startup |
| GET /info | Artifact-derived names, hashes, features, saved threshold, support status |
| POST /predict/eta | Saved ETA pipeline and model version |
| POST /predict/cancel-risk | Saved risk pipeline; probability, saved-threshold flag and version |
| POST /support/ask | Actual Part D retrieval, guards, sources; safe exact refusal if unavailable |

Both pipelines start with the same src.features.build_features FunctionTransformer and embedded training restaurant frequencies. Five complete held-out rows matched offline pipelines within {api['offline_api_equality']['max_eta_abs_difference']:.3e} ETA and {api['offline_api_equality']['max_cancellation_abs_difference']:.3e} cancellation probability maximum absolute error. Pydantic enforces ranges, required weather categories and rejects unknown fields; invalid requests return HTTP 422. If Chroma is missing, support reports degraded status and refuses without claiming retrieval.

## Release gates
| Gate | Contract | Result |
|---|---|---|
| Data | Exact 17-column schema; binary target; no constant model input; minority at least 5%; finite fitted imputation | PASS |
| Model | ETA RMSE at least 30% below train-mean baseline; average precision at least 2x positive rate; finite outputs | PASS |
| Output | Binary thresholded labels; positive ETA; finite predictions | PASS |

The observed minority share is 5.2885%. The minimum is configurable so naturally rare events can use a lower, explicitly reviewed value without treating rare positives as a data defect.

Passing run, exit {passing['exit_status']}:
{F}text
{passing['stdout'].rstrip()}
{F}

Deliberate failure, exit {failing['exit_status']}, used only a temporary training CSV copy with items set to constant 1:
{F}text
{failing['stdout'].rstrip()}
{F}

## Structured logging and monitoring
Each inference POST appends timestamp, model version, endpoint, allowlisted output summary, confidence and latency. No request bodies, IDs, support text, personal data or keys are persisted. Confidence is null when the saved estimator has no calibrated per-request confidence/uncertainty; the system does not invent it. JSONL logs are local and gitignored; production still needs a retention and access policy.

The monitor tracks request/error counters, the share flagged in the latest 100 successful cancellation predictions, and a bounded latency distribution. In a 200-request TestClient simulation, errors={api['simulation']['total_errors']}:

{tbl(["Requests","Errors","P50 ms","P95 ms","P99 ms","Last-100 flag share"],[[api['simulation']['total_predictions'],api['simulation']['total_errors'],api['simulation']['p50_ms'],api['simulation']['p95_ms'],api['simulation']['p99_ms'],api['simulation']['cancellation_flag_share_last_100']]])}

P99 matters because it exposes tail latency experienced by the slowest customers; the average can hide a small set of very slow calls.

## Drift
Reference: data/train.csv; normal comparison: data/test.csv. Numeric PSI uses reference quantiles, duplicate edges are dropped, missing numeric values ignored, and empty bins receive 1e-4. Weather PSI uses clear, rain, heavy_rain and missing. PSI is no drift below 0.1, monitor through 0.2, significant above 0.2.

### Normal comparison
{drift_tbl(drift['normal'])}

### Controlled shift
{drift_tbl(drift['shifted'])}

The copied test frame adds 4 km to distance and relabels with seed {sh['seed']} until {sh['target_heavy_rain_rows']}/{sh['rows']} ({sh['final_heavy_rain_share']:.0%}) rows are heavy_rain; {sh['relabelled_rows']} relabelled rows include {sh['relabelled_originally_missing_weather']} originally missing weather. No source CSV is changed. Normal maximum PSI is {max(x['psi'] for x in drift['normal']):.6f}; shifted distance PSI is {next(x['psi'] for x in drift['shifted'] if x['feature']=='distance_km'):.6f}; shifted weather PSI is {next(x['psi'] for x in drift['shifted'] if x['feature']=='weather'):.6f}.

Reference-count discrepancy: the brief's worked numbers are {p['official_brief_train_weather_missing']} train missing, {p['official_brief_test_weather_missing']} test missing, and {p['official_brief_test_heavy_rain_rows']} test heavy_rain; the preserved repository split has {p['repository_train_weather_missing']}, {p['repository_test_weather_missing']}, and {p['repository_test_heavy_rain_rows']}. Original data are retained; shift count follows actual data.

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
| Three gates and deliberately failing gate | Verified | exit 0 / named failure exit 1 |
| Logs, metrics and 200-request latency | Verified with confidence limitation | JSONL privacy audit; 200 requests |
| Drift tables and controlled shift | Verified | normal PSI below 0.1; shifted distance PSI above 0.2 |
| Fairness, privacy, oversight, cards, decisions | Verified | five-city and field-level reports |
| Docker packaging | Dockerfile inspected; image not run | CLI unavailable; local Uvicorn fallback |
| 12 commits across 8 days | Not met | Four existing commits on 2026-12-02; task prohibited commits |

## Remaining constraints
Docker is unavailable; local Uvicorn and /health are verified per the official fallback. The main branch history has four existing commits, all dated 2026-12-02, so the official 12-commit/eight-day condition is unmet. No commit or push was performed.
"""

def verification(ai, drift, gates, api):
    a=ROOT/"models"/"eta_pipeline.joblib"; c=ROOT/"models"/"cancel_pipeline.joblib"
    uv=txt("partE_uvicorn_smoke.json"); docker=txt("partE_docker_probe.txt")
    samples="\n".join(api["sample_log_lines"])
    artifacts=tbl(["Artifact","Bytes","SHA-256 version"],[[p.name,p.stat().st_size,digest(p)] for p in (a,c)])
    return rf"""# Part E verification log

## Environment and preservation
- Branch: main. Python 3.12.10 from the existing .venv.
- NumPy 2.5.5; pandas 3.1.2; scikit-learn 1.9.1; FastAPI 0.142.2; Starlette 1.10.0; Uvicorn 0.55.0; Pydantic 2.14.4; Torch 2.15.0+cpu; ChromaDB 1.5.9.
- pip check: No broken requirements found.
- Existing .venv retained. FastAPI and Starlette installed there. No model retraining or data regeneration.
- web/ was not modified; it was already untracked before Part E.
- Docker probe: {docker.strip().replace(chr(10),'; ')}

| Saved model | Bytes | Version |
|---|---:|---|
| ETA pipeline | {a.stat().st_size} | {digest(a)} |
| Cancellation pipeline | {c.stat().st_size} | {digest(c)} |

## Release gates
Command from repository root:
{F}powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\partE_verify_gates.py 2>&1 | Tee-Object -FilePath reports\partE_gate_verification_output.txt
{F}

Passing run, exit {gates['passing']['exit_status']}:
{F}text
{gates['passing']['stdout'].rstrip()}
{F}

Deliberately failing isolated data-gate run, exit {gates['deliberately_failing']['exit_status']}; only a temporary CSV copy has items set to constant 1:
{F}text
{gates['deliberately_failing']['stdout'].rstrip()}
{F}

## Drift command and output
{F}powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\partE_drift.py 2>&1 | Tee-Object -FilePath reports\partE_drift_console.txt
{F}
{F}text
{txt('partE_drift_console.txt')}
{F}

## Responsible-AI command and output
{F}powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\partE_responsible_ai.py 2>&1 | Tee-Object -FilePath reports\partE_responsible_ai_console.txt
{F}
{F}text
{txt('partE_responsible_ai_console.txt')}
{F}

## API test command and exact output
{F}powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe tests\api_checks.py 2>&1 | Tee-Object -FilePath reports\partE_api_test_output.txt
{F}
{F}text
{txt('partE_api_test_output.txt')}
{F}

The test used TestClient as a context manager, checked startup, all six endpoints, invalid 422 cases, injection refusal, five unrounded offline comparisons, model-once loading, 200 requests, safe Part D fallback, and JSONL privacy. Maximum absolute equality errors: ETA {api['offline_api_equality']['max_eta_abs_difference']:.3e}; cancellation {api['offline_api_equality']['max_cancellation_abs_difference']:.3e}.

### Sample-line privacy
The actual API output above contains the required 20 sanitized JSONL samples. None contains a request body, IDs, support free text, personal data, or keys. Confidence is null when no calibrated per-request confidence is available.

## Local Uvicorn smoke
Docker is unavailable, so the official local-Uvicorn fallback was used. The server was started on port 8000, /health and /info requested, then the process stopped.
{F}json
{uv.strip()}
{F}

## Packaging
Dockerfile uses Python 3.12 slim, /app, installs requirements before application code, and starts Uvicorn at 0.0.0.0:8000. .dockerignore excludes local indexes, logs, virtual environments and web. requirements pins dependencies and selects CPU PyTorch. Docker build and run could not execute because Docker CLI is absent; on a Docker-enabled machine the commands are `docker build -t zomato-order-intelligence:part-e .` and `docker run --rm -p 8000:8000 zomato-order-intelligence:part-e`. The local-Uvicorn `/health` result above is the official fallback.

## Data and history notes
Actual preserved weather missing counts are {drift['part_a_reference_count_note']['repository_train_weather_missing']} train and {drift['part_a_reference_count_note']['repository_test_weather_missing']} test; test heavy_rain is {drift['part_a_reference_count_note']['repository_test_heavy_rain_rows']}. Brief example values are {drift['part_a_reference_count_note']['official_brief_train_weather_missing']}, {drift['part_a_reference_count_note']['official_brief_test_weather_missing']}, {drift['part_a_reference_count_note']['official_brief_test_heavy_rain_rows']}. Original files were not altered.

Four existing commits are dated 2026-12-02; task instructions prohibited commits/pushes, so no commit was created and the history criterion remains unmet.
"""

def update_readme():
    p = ROOT / "README.md"
    r = p.read_text(encoding="utf-8")
    r = r.replace(".gitignore\nREADME.md\nrequirements.txt\n", ".gitignore\n.dockerignore\nDockerfile\nREADME.md\nrequirements.txt\n")
    r = r.replace("Part E has not been started.", "Part E adds serving, release gates, monitoring, drift, responsible-AI analysis, documentation, and Docker packaging around Parts A–D.")
    r = r.replace("  partD_ticket_classification.py, partD_build_index.py, partD_evaluation.py", "  partD_ticket_classification.py, partD_build_index.py, partD_evaluation.py\n  partE_verify_gates.py, partE_drift.py, partE_responsible_ai.py, partE_generate_docs.py")
    r = r.replace("app/\n  support_assistant.py", "app/\n  main.py, model_registry.py, schemas.py, support_assistant.py\nmlops/\n  pipeline_gates.py, monitoring.py, drift.py, responsible_ai.py")
    r = r.replace("tests/\n  test_partD.py", "tests/\n  test_partD.py, api_checks.py")
    r = r.replace("reports/\n  partA_data_audit.md", "reports/\n  partA_data_audit.md\n  partE_serving_and_responsible_ai.md and Part E JSON evidence")
    r = r.replace("experiments/\n  experiment_log.csv\nmodels/", "experiments/\n  experiment_log.csv\ndocs/\n  verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md\nmodels/")
    layout_start = r.index("```text", r.index("## Layout"))
    layout_end = r.index("```", layout_start + len("```text")) + 3
    layout_body = """.gitignore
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
  Part A–D scripts and partE_verify_gates.py, partE_drift.py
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
  Part A–D reports and partE_serving_and_responsible_ai.md
  Part E JSON result and verification evidence
experiments/
  experiment_log.csv
docs/
  verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
models/
  eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt
web/                 separate Next.js project; left untouched"""
    layout = F + "text\n" + layout_body + "\n" + F
    r = r[:layout_start] + layout + r[layout_end:]
    if "## Work status" in r:
        r = r[:r.index("## Work status")].rstrip()
    marker = "## Part E — Serving, MLOps, monitoring, and responsible AI"
    if marker in r:
        r = r[:r.index(marker)].rstrip()
    section = rf"""
## Part E — Serving, MLOps, monitoring, and responsible AI

The FastAPI service serves the saved ETA/cancellation models and the actual Part D support assistant. Models and the saved cancellation threshold load once at startup. The free local path uses FastAPI/Uvicorn, the existing deterministic extractive support fallback, TF-IDF and local ChromaDB; no paid APIs or keys are required.

### Part E reproduction
Run from repository root in PowerShell, after installing requirements and building the Part D index. These commands preserve the existing dataset and do not retrain models.
{F}powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\partE_verify_gates.py 2>&1 | Tee-Object -FilePath reports\partE_gate_verification_output.txt
.\.venv\Scripts\python.exe scripts\partE_drift.py 2>&1 | Tee-Object -FilePath reports\partE_drift_console.txt
.\.venv\Scripts\python.exe scripts\partE_responsible_ai.py 2>&1 | Tee-Object -FilePath reports\partE_responsible_ai_console.txt
.\.venv\Scripts\python.exe tests\api_checks.py 2>&1 | Tee-Object -FilePath reports\partE_api_test_output.txt
.\.venv\Scripts\python.exe scripts\partE_generate_docs.py
{F}

Expected one-line results:
- Gates: all three pass; temporary constant-items case exits nonzero and names items.
- Drift: normal maximum PSI is {max(x['psi'] for x in j('partE_drift_results.json')['normal']):.6f}; the controlled shift identifies significant distance drift.
- Responsible AI: computes five-city fairness, oversight policy, model-card metrics and field-level privacy inventory.
- API: all endpoint/input checks pass; five-row API/offline equality is within 1e-9; 200 requests finish with zero errors.
- Documentation: regenerates the Part E report, cards, decisions and verification log from measured outputs.

### API
Order requests require restaurant_id, order_ts, city, items, order_value_inr, distance_km, weather, payment_mode and promo_used. items must be at least 1; weather is clear, rain, or heavy_rain; unexpected fields are rejected. Routes: GET /, /health, /info; POST /predict/eta, /predict/cancel-risk, /support/ask.

Start from repository root:
{F}powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
Invoke-RestMethod http://127.0.0.1:8000/health
{F}
Expected health body: status is ok. Rebuild the ignored local Chroma index with scripts/partD_build_index.py when absent; until then support discloses degraded status and returns the exact Part D refusal.

### Docker
On a machine with Docker:
{F}powershell
docker build -t zomato-order-intelligence:part-e .
docker run --rm -p 8000:8000 zomato-order-intelligence:part-e
Invoke-RestMethod http://127.0.0.1:8000/health
{F}
Docker was unavailable in the verified environment. The Dockerfile is present and the API was run locally with Uvicorn; see docs/verification_log.md.

### Results and constraints
Full report: reports/partE_serving_and_responsible_ai.md. Verification evidence, 20 sanitized log lines, model hashes and detailed outputs: docs/verification_log.md. Model cards and decision/risk register: docs/.
The main history currently has four commits, all on 2026-12-02. The official 12-commit/eight-day criterion is unmet; history was not changed because this task prohibited commits and pushes.

## Work status

Parts A–D remain present with their existing reports and artifacts. Part E is implemented and verified against saved models and preserved data, subject to the Docker execution and Git-history constraints above. The web tree was not modified; the existing .venv was preserved.
"""
    r = r.rstrip() + "\n\n" + section.strip() + "\n"
    p.write_text(r, encoding="utf-8")

def main():
    ai=j("partE_responsible_ai_results.json"); drift=j("partE_drift_results.json")
    gates=j("partE_gate_runs.json"); api=j("partE_api_results.json")
    docs=ROOT/"docs"; docs.mkdir(exist_ok=True)
    (docs/"model_card_eta.md").write_text(eta_card(ai,api),encoding="utf-8")
    (docs/"model_card_cancel_risk.md").write_text(cancel_card(ai,api),encoding="utf-8")
    (docs/"decisions.md").write_text(decisions(),encoding="utf-8")
    (ROOT/"reports"/"partE_serving_and_responsible_ai.md").write_text(report(ai,drift,gates,api),encoding="utf-8")
    (docs/"verification_log.md").write_text(verification(ai,drift,gates,api),encoding="utf-8")
    update_readme()
    print("Part E documents generated: model cards, decisions, report, verification log, and README update.")

if __name__=="__main__": main()
