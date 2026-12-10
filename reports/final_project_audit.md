# Final technical audit — Zomato Order Intelligence

**Scope:** Audit against the supplied 100-point capstone brief and repository state at commit `1a92440`.

## Verified results

| Part | Current measured result |
|---|---|
| A — reproducibility | Seeded generation is deterministic across two clean directories. Compared with Git baseline `42828469e12cf7eb3766674ec7b374911931fca2`, 0 of 12,400 order cells changed; changed columns: `none`. Unique-order cancellation share is 5.2833%. |
| B — ETA | Lasso held-out RMSE 5.77649 min vs 12.58052 min baseline. OOF empirical interval coverage 90.0188% on 9,568 training rows. |
| B — cancellation and Stage 3 | LogisticRegression test AP 0.205183; saved threshold 0.15; OOF isotonic calibration. Stage 3 report compares both models on the same test rows at that unchanged threshold. Neural AP/recall/precision/accuracy: 0.17727/0.98425/0.05768/0.14548. |
| C — customer intelligence | Current segmentation, anomaly and train/test-separated recommender outputs are recorded in `reports/partC_customer_intelligence.md`, including edge-case assertions. |
| D — support assistant | 16/16 expected-source answers, 0 wrong-source answers, and 8/8 OOS refusals. Combined behavior 1.0000 at threshold 0.45. Local Qwen triage, MiniLM embeddings, and cross-encoder retrieval were evaluated on CPU. Direct grounded Qwen answers: 1/16; Qwen policy-ID selections rendered from saved text: 13/16; exact policy-fragment resolutions: 1/16; exact policy-ID lookups: 1/16; deterministic answer fallbacks: 0/16; judge overlap fallbacks: 16/16. Qwen judge output was invalid in 16/16 cases; the deterministic overlap judge supplied those values, so no Qwen-judge scores are claimed. |
| D — human review | 8/8 exact deterministic-baseline answer snapshots have user-assigned scores. User-assigned ratings are present for 8 exact answer snapshots; mean absolute difference from the deterministic judge is 0.000, and share within one point is 1.0000. |
| E — API and drift | 200 requests, 0 errors; API/offline deltas are 0.0e+00 ETA and 0.0e+00 cancellation. Live Uvicorn: PASS. |

## Limitations

- Regenerated data do not match the PDF's worked cancellation/weather figures. Actual weather counts are 200 missing in train, 39 missing in test, and 191 test heavy-rain rows; the PDF examples are 193, 46, and 184. The mismatch is reported, not engineered away.
- Local Qwen triage, MiniLM embeddings, and cross-encoder retrieval were evaluated on CPU. Direct grounded Qwen answers: 1/16; Qwen policy-ID selections rendered from saved text: 13/16; exact policy-fragment resolutions: 1/16; exact policy-ID lookups: 1/16; deterministic answer fallbacks: 0/16; judge overlap fallbacks: 16/16. Qwen judge output was invalid in 16/16 cases; the deterministic overlap judge supplied those values, so no Qwen-judge scores are claimed. No hosted inference is claimed. User-assigned ratings are present for 8 exact answer snapshots; mean absolute difference from the deterministic judge is 0.000, and share within one point is 1.0000. These ratings apply only to the exact deterministic-baseline snapshots and are not transferred to local-model answers.
- Docker CLI is unavailable locally, but the `docker` GitHub Actions job passed on commit `71f7ba2`, building and smoke-testing health, model info and ETA. The local Uvicorn smoke also passed. City fairness ratio and sparse positive counts are explicitly flagged in the Part E report.
- At commit `1a92440`, repository history contained 59 commits over 6 dates. The supplied checklist requires at least 12 commits over 8 dates; the distinct-date criterion is not met. No dates were backdated or fabricated.
- The brief prohibits deployed-site links inside the repository and disallows image assets. The README deployment link and 15 tracked WebP files were removed in the follow-up Zomato-theme cleanup; install icons are generated as ignored build output.

The test suite ran 36 tests. See `reports/partE_unittest_output.txt`, `reports/partE_api_test_output.txt`, and `docs/verification_log.md` for execution evidence.
