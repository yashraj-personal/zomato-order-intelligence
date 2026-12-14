# Final technical audit — Zomato Order Intelligence

**Scope:** Reviewed against the supplied `CAPSTONE EVAL.pdf`. The user's requested exclusions are omitted from this audit.

## Verified results

| Part | Current measured result |
|---|---|
| A — reproducibility | The required Gamma(2.2, 1.9) distance formula is present; generated source hashes are recorded, and the seeded run is checked across two isolated directories. Unique-order cancellation share is 6.5333%. |
| B — ETA | ElasticNet held-out RMSE 5.96616 min vs 14.53428 min baseline. OOF empirical interval coverage 90.0188% on 9,568 training rows. |
| B — cancellation and Stage 3 | LogisticRegression test AP 0.217354; saved threshold 0.11; OOF isotonic calibration. Stage 3 report compares both models on the same test rows at that unchanged threshold. Neural AP/recall/precision/accuracy: 0.18956/0.95541/0.07180/0.18645. |
| C — customer intelligence | Current segmentation, anomaly and train/test-separated recommender outputs are recorded in `reports/partC_customer_intelligence.md`, including edge-case assertions. |
| D — support assistant | 16/16 expected-source answers, 0 wrong-source answers, and 8/8 OOS refusals. Combined behavior 1.0000 at threshold 0.25. The current checkout uses the allowed deterministic stub, TF-IDF dense retrieval, and hybrid-only reranker fallback; the current fallback evaluation reports 16/16 expected-source answers and 8/8 OOS refusals. The report records this run; optional local-model weights are not included. |
| D — human review | 8/8 exact deterministic-baseline answer snapshots have user-assigned scores. User-assigned ratings are present for 8 exact answer snapshots; mean absolute difference from the deterministic judge is 0.000, and share within one point is 1.0000. |
| E — API and drift | 200 requests, 0 errors; API/offline deltas are 0.0e+00 ETA and 0.0e+00 cancellation. Live Uvicorn: PASS. |

## Limitations

- Weather sample counts are 195 missing in train, 44 missing in test, and 181 test heavy-rain rows; the brief's worked counts are 193, 46, and 184. The formula and seed are preserved; generated counts are reported without adjustment.
- The current checkout uses the allowed deterministic stub, TF-IDF dense retrieval, and hybrid-only reranker fallback; the current fallback evaluation reports 16/16 expected-source answers and 8/8 OOS refusals. The report records this run; optional local-model weights are not included. No hosted inference is claimed. User-assigned ratings are present for 8 exact answer snapshots; mean absolute difference from the deterministic judge is 0.000, and share within one point is 1.0000. These ratings apply only to the exact deterministic-baseline snapshots and are not transferred to local-model answers.
- Docker CLI is unavailable, so an image build/run was not verified. The local Uvicorn smoke passed. City fairness ratio and sparse positive counts are explicitly flagged in the Part E report.
The test suite ran 38 tests. See `reports/partE_unittest_output.txt`, `reports/partE_api_test_output.txt`, and `docs/verification_log.md` for execution evidence.
