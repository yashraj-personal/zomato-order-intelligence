# Final technical audit — Zomato Order Intelligence

**Grading authority:** `CAPSTONE EVAL.pdf`. The pasted task text informed implementation constraints but did not replace the PDF rubric.

## Verified results

| Part | Current measured result |
|---|---|
| A — reproducibility | Seeded generation is deterministic across two clean directories. Compared with Git baseline `58d175f39e8a01c9dc5cee9717958afc0f8bb42a`, 22 order cells differ across 12,400 rows; every difference is in `order_value_inr`. Unique-order cancellation share is 5.2833%. The generator is unchanged. |
| B — ETA | Lasso held-out RMSE 5.77649 min vs 12.58052 min baseline. OOF empirical interval coverage 90.0188% on 9,568 training rows. |
| B — cancellation and Stage 3 | LogisticRegression test AP 0.205183; saved threshold 0.15; OOF isotonic calibration. Stage 3 report compares both models on the same test rows at that unchanged threshold. Neural AP/recall/precision/accuracy: 0.17727/0.98425/0.05768/0.14548. |
| C — customer intelligence | Current segmentation, anomaly and train/test-separated recommender outputs are recorded in `reports/partC_customer_intelligence.md`, including edge-case assertions. |
| D — support assistant | 16/16 expected-source answers, 0 wrong-source answers, and 8/8 OOS refusals. Combined behavior 1.0000 at threshold 0.25. TF-IDF and hybrid-only reranker fallback are labeled. |
| D — human review | 8/8 exact answer snapshots have user-assigned scores. User-assigned ratings are present for 8 exact answer snapshots; mean absolute difference from the deterministic judge is 0.000, and share within one point is 1.0000. |
| E — API and drift | 200 requests, 0 errors; API/offline deltas are 0.0e+00 ETA and 0.0e+00 cancellation. Live Uvicorn: PASS. |

## Limitations

- Regenerated data do not match the PDF's worked cancellation/weather figures. Actual weather counts are 200 missing in train, 39 missing in test, and 191 test heavy-rain rows; the PDF examples are 193, 46, and 184. The mismatch is reported, not engineered away.
- Qwen and cross-encoder weights are unavailable locally. Deterministic and TF-IDF fallbacks work offline; no hosted inference is claimed. User-assigned ratings are present for 8 exact answer snapshots; mean absolute difference from the deterministic judge is 0.000, and share within one point is 1.0000.
- Docker CLI is unavailable, so an image build/run was not verified. The local Uvicorn smoke passed. City fairness ratio and sparse positive counts are explicitly flagged in the Part E report.
- Repository history contains 18 commits over 4 dates; history was not changed for grading.

The test suite ran 24 tests. See `reports/partE_unittest_output.txt`, `reports/partE_api_test_output.txt`, and `docs/verification_log.md` for execution evidence.
