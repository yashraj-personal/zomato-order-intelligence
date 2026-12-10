# Part E decision records

## D-E-01 — Serve the existing pipelines
- **Context:** serving must match Part B and preserve training-set restaurant frequencies.
- **Decision:** load the repository-local pipelines once at startup; verify the first step is the exact build_features FunctionTransformer with embedded counts.
- **Consequence:** no retraining or API-only transform; five held-out rows matched offline predictions within 1e-9.

## D-E-02 — Keep the saved cancellation threshold
- **Context:** Part B selected threshold 0.15 from training-only out-of-fold predictions.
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
| Cancellation calibration may not transfer | Isotonic map trained on 9,568 synthetic OOF predictions | High if treated as certainty | Re-evaluate with representative future labels; model owner |
| City fairness metrics are unstable | Sparse city outcomes; selection-rate ratio 0.5964 | High | Larger sample and human review; responsible-AI owner |
| Feature/category drift | Controlled shift: distance PSI 5.9839, weather PSI 0.2376 | Medium/high | Investigate data and outcomes; model owner |
| Chroma index missing | Local index is gitignored | Medium | Run Part D index builder; safe refusal fallback |
| Local JSONL can accumulate | Append-only log | Moderate | Define access, rotation and retention before production |
| Version-history criterion not met | At commit `1a92440`, 59 commits across 6 calendar dates | Submission risk | Add genuine reviewable work over time; never fabricate dates |
