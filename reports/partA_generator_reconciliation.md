# Generator-to-dataset reconciliation

The generator source contains the required distance formula `rng.gamma(2.2, 1.9, N)` with the specified clipping and rounding. It produced 12,400 raw order rows and 12,000 unique IDs.

Generated `orders.csv` SHA-256: `c56bdc1bb5c7bfb83766184598c08e41b4799b5497c4ffdce55bbe743e9ccd65`.

SHA-256 hashes for all eight seeded source outputs are recorded in this JSON manifest. The reproducibility test compares two isolated runs; this report does not compare against the pre-correction repository data, which used a different distance scale.
