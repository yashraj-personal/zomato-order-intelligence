# Final technical audit — Zomato Order Intelligence

**Grading authority:** `CAPSTONE EVAL.pdf`. The pasted task text informed implementation constraints but did not replace the PDF rubric.

## Verified results

| Part | Current measured result |
|---|---|
| A — reproducibility | Seeded generation is deterministic across two clean directories. Compared with Git baseline `42828469e12cf7eb3766674ec7b374911931fca2`, 0 of 12,400 order cells changed; changed columns: `none`. Unique-order cancellation share is 5.2833%. |
| B — ETA | Lasso held-out RMSE 5.77649 min vs 12.58052 min baseline. OOF empirical interval coverage 90.0188% on 9,568 training rows. |
| B — cancellation and Stage 3 | LogisticRegression test AP 0.205183; saved threshold 0.15; OOF isotonic calibration. Stage 3 report compares both models on the same test rows at that unchanged threshold. Neural AP/recall/precision/accuracy: 0.17727/0.98425/0.05768/0.14548. |
| C — customer intelligence | Current segmentation, anomaly and train/test-separated recommender outputs are recorded in `reports/partC_customer_intelligence.md`, including edge-case assertions. |
| D — support assistant | 16/16 expected-source answers, 0 wrong-source answers, and 8/8 OOS refusals. Combined behavior 1.0000 at threshold 0.25. The fallback evaluation report now regenerates without optional PyTorch/model weights and clearly points to the canonical human-review results. |
| D — human review | 8/8 exact answer snapshots have user-assigned scores; mean absolute difference from the deterministic judge is 0.000, and share within one point is 1.0000. |
| E — API and drift | 200 requests, 0 errors; API/offline deltas are 0.0e+00 ETA and 0.0e+00 cancellation. Live Uvicorn: PASS. |
| Optional web UI | 34 frontend tests; lint, typecheck, production build, and dependency audit passed. Live ETA, cancellation, support, insights, settings, theme, and responsive navigation were checked. |

## Limitations

- Regenerated data do not match the PDF's worked cancellation/weather figures. Actual weather counts are 200 missing in train, 39 missing in test, and 191 test heavy-rain rows; the PDF examples are 193, 46, and 184. The mismatch is reported, not engineered away.
- Qwen and cross-encoder weights are unavailable locally. Deterministic and TF-IDF fallbacks work offline; no hosted inference is claimed. Hosted Gemini and Cloudflare routes are configured but remain unverified; the live support UI returned a correctly grounded deterministic fallback in 16.18 seconds.
- Docker CLI is unavailable, so an image build/run was not verified. The local Uvicorn smoke passed. City fairness ratio and sparse positive counts are explicitly flagged in the Part E report.
- Commit-date criterion is excluded from the accompanying mark estimate.

The latest test suite ran 27 tests. See `reports/partE_unittest_output.txt`, `reports/partE_api_test_output.txt`, and `docs/verification_log.md` for execution evidence.
