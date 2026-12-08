# Part B acceptance checklist — current run

Scope: supplied task checklist. The separate `CAPSTONE EVAL.pdf` was unavailable during this run; results are from current regenerated data and artifacts.

| Check | Measured evidence | Status |
|---|---|---|
| ETA held-out performance | 5.77649 vs 12.58052 minute baseline; 54.08% reduction | PASS |
| ETA interval estimate | Training-only five-fold OOF residuals; nominal 90%; observed coverage 90.0188% | PASS |
| Cancellation classifier and threshold | LogisticRegression; test AP 0.205183; saved OOF-cost threshold 0.15 | PASS |
| Cancellation probability calibration | OOF-only isotonic fit; cross-fitted Brier 0.047557; held-out test labels excluded | PASS |
| Neural challenger | Same Part A test rows and exact Stage 2 threshold 0.15; neural AP 0.17727, recall 0.98425, precision 0.05768, accuracy 0.14548 | PASS |
| Reproducibility and artifacts | Two clean generator runs match; eight source hashes and normalized train/calibration/experiment hashes verified | PASS |

See `reports/partB_eta_model.md`, `reports/partB_cancel_risk.md`, and `reports/partB_neural_challenger.md` for full methods and results.
