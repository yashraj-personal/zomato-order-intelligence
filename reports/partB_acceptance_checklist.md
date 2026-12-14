# Part B acceptance checklist — current run

Scope: supplied `CAPSTONE EVAL.pdf`; results are from the current regenerated data and artifacts.

| Check | Measured evidence | Status |
|---|---|---|
| ETA held-out performance | 5.96616 vs 14.53428 minute baseline; 58.95% reduction | PASS |
| ETA interval estimate | Training-only five-fold OOF residuals; nominal 90%; observed coverage 90.0188% | PASS |
| Cancellation classifier and threshold | LogisticRegression; test AP 0.217354; saved OOF-cost threshold 0.11 | PASS |
| Cancellation probability calibration | OOF-only isotonic fit; cross-fitted Brier 0.055878; held-out test labels excluded | PASS |
| Neural challenger | Same Part A test rows and exact Stage 2 threshold 0.11; neural AP 0.18956, recall 0.95541, precision 0.07180, accuracy 0.18645 | PASS |
| Reproducibility and artifacts | Two clean generator runs match; eight source hashes and normalized train/calibration/experiment hashes verified | PASS |

See `reports/partB_eta_model.md`, `reports/partB_cancel_risk.md`, and `reports/partB_neural_challenger.md` for full methods and results.
