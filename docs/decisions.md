# Part E decision records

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
| Version-history criterion unmet | Five commits on one date after the authorized audit delivery; still below 12 commits across 8 days | Submission risk | Add meaningful commits for genuine work during the official date window; never fabricate history |
