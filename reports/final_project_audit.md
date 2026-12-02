# Final Project Audit — Zomato Order Intelligence Platform

**Audit date:** 2 December 2026
**Authority:** `Zomato_Capstone_Problem_Statement.pdf` and its supplied Markdown transcription. The complete Part A–E acceptance criteria and task descriptions were reviewed. The user-provided audit prompt was treated as a checklist, not as a source that overrides the official brief.
**Repository:** `main` at `origin` (`yashraj-personal/zomato-order-intelligence`).
**Scope:** Read-only audit plus README/evidence/report updates; existing Parts A–D, `.venv`, and `web/` were preserved. No models or input datasets were manually altered to improve metrics.

## Overall finding

**CONDITIONALLY READY.** The complete 18-step A–E sequence passed in a temporary copy, all required saved models loaded, and the copy reproduced the raw and split datasets and four model artifacts byte-for-byte. The API/offline equality errors were exactly zero for five eligible test rows. The remaining material issues are: the official 12-commit/eight-day history rule is not met; the logged per-request `confidence` is null because these models do not emit a calibrated confidence; the clean-room copy reused the original virtual environment's installed packages; and some reference data counts/rates in the brief disagree with the outputs of the unchanged official generator. Docker was unavailable, but the brief explicitly accepts the verified Uvicorn alternative.

No result below predicts a capstone mark.

## Audit method and evidence

- Official Markdown generator source was compared with `data/generate_data.py`; the text matched exactly. Seed 2026, 12,400 raw order rows, 12,000 unique order IDs, and 400 exact duplicates were reproduced.
- A temporary source copy excluded `.git`, `.venv`, logs, Chroma, caches, temporary files and web build outputs. It included the source project and deliverables, then ran all five Parts. The existing project `.venv` supplied the Python packages; no isolated environment or fresh GitHub clone was created.
- All 18 recorded steps exited 0: generator, Part A audit, three Part B stages, Part C, Part D classifier, index build twice, Part D evaluation/tests, Part E gates/drift/fairness/API/docs, live Uvicorn health/info, and final docs regeneration. See `reports/final_project_reproduction.json` for exact commands, exit codes, durations and output. Local usernames and paths have been scrubbed from that evidence.
- The regenerated raw data, train/test/imputed data and all four saved model/threshold files have identical SHA-256 digests between the repository and temporary copy. Part A–D reports also match after removing the expected root-path difference.
- Static checks found the saved pipelines begin with `build_features`, the experiment log has 66 rows and one `FINAL` row, all four required model files load and are below 25 MB, dependency checks pass, no secret patterns or `.env` were found, and `.gitignore` excludes the local environment/log/index/build caches. `web/` remains untracked and unchanged.

## Status definitions

| Status | Meaning |
|---|---|
| PASS | Implemented and supported by direct execution or inspection evidence. |
| FAIL | An explicit requirement is not met. |
| PARTIAL | Implemented, but an explicit subrequirement, reference consistency, or isolation level is incomplete. |
| NOT RUN | Could not be executed or inspected. |
| NOT APPLICABLE | The official specification does not apply. |

### Acceptance matrix totals

The matrix contains **53 criteria**: **49 PASS**, **1 FAIL**, **3 PARTIAL**, **0 NOT RUN**, and **0 NOT APPLICABLE**.

## Part A — Data foundation and statistical audit

| ID | Requirement | Status | Verification command or evidence | Problem found | Correction |
|---|---|---|---|---|---|
| A1 | Official data generator, seed, raw schema, duplicate and record counts | PASS | Clean-room `data/generate_data.py`; byte-for-byte generator-source comparison | None in generator/source | Preserved generator and output |
| A2 | Brief reference cancellation rate and weather counts reconcile with actual generated output | PARTIAL | Generator output: cancellation rate 0.0528; drift output: train/test missing weather 200/39 and test heavy-rain 191 | Brief examples say 0.0653 and 193/46/184. The generator text matches the supplied official Markdown, but its run differs from the listed examples | Did not alter data; README and Part E report now disclose the discrepancy and report measured output |
| A3 | Four ordered cleaning steps, row/missing-value audit table, retained anomalies | PASS | `scripts/partA_clean_and_audit.py`; 12,400 → 12,000 → 12,000 → 12,000 → 11,960 rows; expected missing-value changes and 127/30 train/test outlier flags | None observed | No code correction needed |
| A4 | Cleaned-data assertions, date parsing, valid cities/types and no impossible values | PASS | Part A script prints “All Part A assertions passed”; clean-room run exit 0 | None observed | No code correction needed |
| A5 | Seed-42 stratified split and required raw/imputed train/test outputs | PASS | Part A run: train 9,568, test 2,392; all four files regenerated and hashes matched | None observed | No code correction needed |
| A6 | Training-only outlier fences and imputation; no test-statistic leakage | PASS | `src/cleaning.py`, Part A report and script; train/test imputed missing counts both zero | None observed | No code correction needed |
| A7 | Left joins, named indicators, no unmatched rows, Pandas/NumPy equality | PASS | Part A output: both unmatched counts 0; max absolute difference 4.97379915032e-14 (<1e-6) | None observed | No code correction needed |
| A8 | EDA, four data-quality dimensions, actual skew/correlation and business interpretation | PASS | `reports/partA_data_audit.md`, recreated in clean-room sequence | Values remain tied to the actual training split | No code correction needed |
| A9 | Required hypothesis tests, assumptions/normality selection, actual statistics, p-values, CI and error definitions | PASS | `reports/partA_data_audit.md` and executable output; Mann–Whitney, Kruskal–Wallis, chi-square and 95% CI recorded | None observed in reported values | No code correction needed |
| A10 | Part A report and data reproduce deterministically without changing the preserved generator | PASS | 18-step reproduction evidence and SHA-256 comparisons | None observed | No code correction needed |

## Part B — Predictive modelling

### Stage 1 — ETA regression

| ID | Requirement | Status | Verification command or evidence | Problem found | Correction |
|---|---|---|---|---|---|
| B1.1 | Business framing, train-mean baseline, RMSE success criterion and >=30% improvement | PASS | Clean-room `scripts/partB_eta.py`: baseline RMSE 12.5805, Lasso RMSE 5.7765, 54.08% improvement | None observed | No code correction needed |
| B1.2 | Feature builder, restaurant join/frequency encoding, time/cyclical, interaction and binned features | PASS | `src/features.py`; both saved pipelines load with `build_features` as first FunctionTransformer step and stored training frequency counts | None observed | No code correction needed |
| B1.3 | Training-only preprocessing, one-hot baseline handling, full-rank linear design matrix | PASS | ETA report and script output; rank 34 equals 34 columns including intercept | None observed | No code correction needed |
| B1.4 | Leakage register includes required excluded columns and `prep_time_min`/`rider_load` availability choices | PASS | `reports/partB_eta_model.md` and Part E serving feature list | None observed | No code correction needed |
| B1.5 | Linear/KNN/regularised/tree comparisons, CV grids, common validation split, RF OOB/permutation/impurity and XGBoost early stopping | PASS | `scripts/partB_eta.py` clean-room run and numeric tables in report | None observed | No code correction needed |
| B1.6 | Experiment tracking, 12+ runs, correct SHA-256 data version, one `FINAL` test-metric row | PASS | `experiments/experiment_log.csv`: 66 rows; exactly one `FINAL`; test metrics otherwise empty; every data version matches train CSV SHA-256 | None observed | No code correction needed |
| B1.7 | Residual, city, distance-band, missing-distance analysis; saved model under 25 MB, hash, load and predictions | PASS | ETA report; model 3,489 bytes; SHA-256 `3c6fedb726ed3863ac7190fdee001513fbed65366c14786bbaff936f4c8a242f`; load/prediction on five test rows verified | None observed | No code correction needed |

### Stage 2 — Cancellation risk

| ID | Requirement | Status | Verification command or evidence | Problem found | Correction |
|---|---|---|---|---|---|
| B2.1 | Rare-class counts, dummy/no-skill baselines and metric choice | PASS | Clean-room `scripts/partB_cancel.py`: train positives 506/9,568; test positives 127/2,392; report includes baselines and rationale | None observed | No code correction needed |
| B2.2 | Leakage demonstration and leak-free feature set | PASS | Cancellation report and leakage register; `refund_issued`/post-outcome features excluded after demonstration | None observed | No code correction needed |
| B2.3 | Default/weighted logistic metrics, five stratified approaches and training-fold-only resampling | PASS | Part B script/report; five-fold seeded comparison includes default/weighted LR, SMOTE pipeline, RF and XGBoost; manual metrics assertions pass | None observed | No code correction needed |
| B2.4 | Tree/pruning and hand-calculated Gini verification | PASS | Reported tree results/rules and root-Gini assertion; manual/library Gini both 0.100175665680 | None observed | No code correction needed |
| B2.5 | OOF cost sweep, threshold selection, test comparison at chosen threshold and 0.5 | PASS | Threshold saved as 0.15; selection uses training OOF only; cancellation report records INR/1,000 costs and metrics | None observed | No code correction needed |
| B2.6 | SHAP global ranking and additivity checks; saved pipeline/threshold load | PASS | Script assertion max additivity error 7.15e-07; pipeline 3,704 bytes; threshold 0.15; artifacts load and return valid probabilities | None observed | No code correction needed |

### Stage 3 — Neural challenger

| ID | Requirement | Status | Verification command or evidence | Problem found | Correction |
|---|---|---|---|---|---|
| B3.1 | Required 64/32 architecture, batch-normalisation order, He initialization and matching parameter counts | PASS | Clean-room `scripts/partB_neural.py`: formula and PyTorch counts both 4,481 | None observed | No code correction needed |
| B3.2 | Training/validation protocol, scheduler output, early stopping and test isolation | PASS | Neural report has epoch/LR table, best epoch and early-stop event; training script separates test evaluation | None observed | No code correction needed |
| B3.3 | Saved checkpoint reload and prediction consistency | PASS | Reload maximum logit difference 0; model file 24,565 bytes and successfully loaded | None observed | No code correction needed |
| B3.4 | Same-test comparison and justified recommendation against cancellation model | PASS | `reports/partB_neural_challenger.md` contains four-metric comparison and recommendation | None observed | No code correction needed |

## Part C — Segmentation, anomalies and recommendations

| ID | Requirement | Status | Verification command or evidence | Problem found | Correction |
|---|---|---|---|---|---|
| C1 | Standardised four customer features, K=2..7, 10 starts/seed 42, WCSS and definition-based Dunn selection | PASS | Clean-room `scripts/partC_customer_intelligence.py`; report records every K; selected K=3 | None observed | No code correction needed |
| C2 | Original-scale profiles, business names/actions, PCA ratios/95% count/centroids/limitations | PASS | Part C report regenerated and compared after root-path normalization | None observed | No code correction needed |
| C3 | Z-score, IQR and Isolation Forest on required five features scored against anomaly truth | PASS | Part C run: all three methods report counts, TP, precision, recall and F1 | None observed | No code correction needed |
| C4 | Isolation Forest sensitivity and limits/deployment comparison | PASS | 0.005/0.01/0.02 runs printed and included; report discusses skew/masking with Part A evidence | None observed | No code correction needed |
| C5 | Item recommender split, centering, similarity, cold-start/baseline and top-five recommendations | PASS | Part C report and edge-case assertions; item RMSE 1.005450 vs global baseline 1.175105; users 1–3 recommendations reported | None observed | No code correction needed |

## Part D — Support assistant

| ID | Requirement | Status | Verification command or evidence | Problem found | Correction |
|---|---|---|---|---|---|
| D1 | Six-category zero-/few-shot triage, disjoint examples, exactly 100 test tickets, invalid counts/metrics/confusion matrices | PASS | Clean-room classifier output and Part D report; both methods 0.88 accuracy, zero invalid outputs; text-disjoint assertion true | Deterministic stub is used and is disclosed | No correction needed; permitted fallback is documented |
| D2 | 18-document indexed strings, chunking evidence, cosine Chroma, embedding checks, filtering and persistence | PASS | Index build twice; 18 chunks/count after reload, cosine, TF-IDF fallback dimension 202, unit norms, max lengths 130/142, filtered query evidence | Uses permitted TF-IDF dense fallback rather than a downloaded embedding model | Clearly disclosed in README/report |
| D3 | Dense/BM25/hybrid/cross-encoder-or-allowed-fallback comparison, 16-row ranking, metrics and failures | PASS | `scripts/partD_evaluation.py` and `reports/partD_support_assistant.md`; RRF k=60, four retriever columns, computed Hit Rate@3/MRR, two failure analyses | Cross-encoder fallback preserves hybrid order | Clearly disclosed; official fallback is allowed |
| D4 | Eight OOS questions, six-threshold sweep, exact refusal and threshold choice | PASS | Part D results: 8 OOS, near/far-domain cases; six threshold rows; exact refusal; lowest-threshold tie rule applied | None observed | No code correction needed |
| D5 | Two-level injection, 20 test messages, harmful policy, output masking/link allow-list tests | PASS | Part D report: 20 prompts, false positive/miss analysis, 7 harmful-content cases, 8 output cases; API verifies injection refusal | Level 1 keyword check alone is imperfect, documented with combined semantic fallback | No correction needed |
| D6 | Five-dimension judge, 16 component rows, eight human comparisons | PASS | Part D report and regenerated evaluation; human comparison has eight answers and actual metrics | The deterministic overlap judge is disclosed | No correction needed; allowed fallback is used |

## Part E — Serving, MLOps and responsible AI

| ID | Requirement | Status | Verification command or evidence | Problem found | Correction |
|---|---|---|---|---|---|
| E1 | Six API routes, request/response contracts, startup loading, threshold and actual Part D integration | PASS | `tests/api_checks.py` plus live Uvicorn `/health` and `/info`; model names/versions, features, threshold and support status returned | None observed | No code correction needed |
| E2 | Pydantic validation, 422 rejection, five-row API/offline equality and injection refusal | PASS | Clean-room API test: five rows exact to 0.0 absolute error for both models; invalid requests 422; injection refused; all endpoints verified | None observed | No code correction needed |
| E3 | Pinned dependencies, ignore files, CPU PyTorch, Dockerfile order/port and Docker evidence or permitted fallback | PASS | requirements, `.gitignore`, `.dockerignore`, Dockerfile inspection; Docker CLI absent; live local Uvicorn health/info returned 200 and process stopped | Container image was not built because Docker is unavailable | Official fallback was run and documented |
| E4 | Three gates, successful run, deliberately failing nonzero run and reason | PASS | `scripts/partE_verify_gates.py`: pass exit 0; constant-items test exit 1 and names `items` | None observed | No code correction needed |
| E5 | Safe JSONL fields, 20 sample lines, counters/gauge/latency distribution, 200 requests and P50/P95/P99 | PARTIAL | API test and verification log; 200 requests, zero errors, 20 sanitized real samples, privacy schema check, metrics implemented | Required `confidence` key is present but is null because no calibrated per-request confidence exists | Kept null rather than inventing confidence; a calibrated confidence method and its validation are needed to close this criterion |
| E6 | Six numeric-feature KS/PSI with actual bin counts, categorical weather PSI, normal and shifted tables/retraining rule | PASS | Clean-room `scripts/partE_drift.py`: normal max PSI 0.004488; shifted distance PSI 5.983866; shifted weather PSI 0.237578 | Weather source counts differ from example values as recorded in A2 | Uses the unchanged generated data and reports actual counts |
| E7 | Five-city fairness, three measures, privacy inventory, model cards, decisions/risk register and oversight bands | PASS | Responsible-AI run: DPD 0.025114, equal-opportunity difference 0.132104, selection-rate ratio 0.596446 (flagged); privacy inventory 112 field rows/14 files; cards/records/bands present | Small city positive counts and flagged selection-rate ratio require human review | Risks/trade-offs and three-band oversight are documented |
| E8 | README describes project/layout/free choices and exact ordered reproduction/API usage; Git history 12 commits on 8 days | FAIL | README reviewed and updated; `git log`: four pre-existing commits on 2026-12-02; after this authorized audit commit, five commits on one day | The official history minimum is 12 meaningful commits over eight dates; one new commit cannot fulfill it | No fake/backdated history created; future genuine work must be committed across the remaining days in the official window |

## Cross-part, security and reproducibility checks

| ID | Requirement | Status | Verification command or evidence | Problem found | Correction |
|---|---|---|---|---|---|
| X1 | Part A → B/C; B/D → E; consistent files, signatures, schemas, root-relative commands and seeds | PASS | Full 18-step sequence; API uses saved Part B pipelines and actual Part D assistant; both pipelines embed same feature function | None observed | No code correction needed |
| X2 | Full temporary-copy A–E run, no hidden dependency on excluded generated caches/indexes | PASS | All 18 steps exited 0; Part D index successfully rebuilt twice; live Uvicorn smoke passed in copy | None observed in this copy | Preserve exact commands and outputs in reproduction JSON |
| X3 | Reproduction under a genuinely isolated dependency environment and genuine GitHub fresh clone | PARTIAL | Temporary source copy used; record states `uses_original_venv_packages=true` | Dependency installation/isolated venv and fresh clone were not run | Run `git clone` of the pushed commit into a separate directory and create/install a fresh Python 3.12 environment to close this check |
| X4 | No hard-coded secrets, `.env`, unsafe logs, unwanted files; ignore rules protect local state | PASS | Secret-pattern scan found no hits; no `.env`, notebooks or generated media in tracked project; ignore checks for `.venv`, logs, Chroma, `.env`, web caches passed | `web/` is intentionally untracked user work and excluded from this commit | Left `web/` untouched and unstaged |
| X5 | All required model files load, stay below 25 MB, hashes and versions agree | PASS | ETA 3,489 B; cancel 3,704 B; MLP 24,565 B; threshold JSON 396 B; hashes match reports; live API `/info` succeeded | None observed | No code correction needed |
| X6 | Report values are based on executable outputs, fallbacks and unrun checks disclosed | PASS | Part A–D reports reproduced identically after path normalization; Part E results/logs and model cards checked against code/evidence | Actual run latencies vary across independent 200-request simulations; each report retains its own captured run | README links the reproducibility record; did not overwrite measured values |
| X7 | Repository preservation: no loss of user work; existing `.venv` and `web/` preserved | PASS | Git diff contains no `web/` changes; `.venv` preserved; explicit staging excludes `web/` | None | No deletion or rebuild performed |

## Git history snapshot

Before this audit commit, `main` had four meaningful commits, all dated 2026-12-02:

| Commit | Date | Message |
|---|---|---|
| `a90f4fd` | 2026-12-02 | Complete Part A data foundation and audit |
| `2f9a375` | 2026-12-02 | Complete Part B modeling pipeline |
| `1c3669b` | 2026-12-02 | Complete Part C customer intelligence pipeline |
| `9677608` | 2026-12-02 | Complete Part D support assistant |
| Audit delivery commit | 2026-12-02 | Complete project audit and Part E delivery |

After the authorized commit, the verified history is five commits on one distinct calendar day. This is below the official minimum of 12 commits on at least 8 days. The audit work does not make up artificial history; continue with genuine project improvements and meaningful commits on remaining days through 20 December 2026.

## Final readiness

**CONDITIONALLY READY.** The reproducible implementation is functioning across Parts A–E and the documentation now exposes actual verification evidence. The outstanding work is to improve the audit closure by adding a validated confidence measure if the rubric requires a numeric one, verify a fresh clone with an isolated dependency environment, and satisfy the commit-history requirement through genuine work distributed across the allowed dates. Preserve the measured generator output and keep its disagreement with the brief visible for the evaluator.
