# Generator-to-dataset reconciliation

Compared the deterministic output with Git revision `58d175f39e8a01c9dc5cee9717958afc0f8bb42a`. Row-order ID/schema equality: **passed**. Changed cells: **22** in **order_value_inr**.

Committed SHA-256: `069af2df0b5f934809f6b5e9eb67d23909afd65c7663bf2ad7cb018bb01c125d`; regenerated SHA-256: `5cd956c875272b4ef8eb0b81f99d47de9dbc5a73c2eeb6bcec09cfc4a4eb276e`.

The generator's pricing and cancellation semantics were preserved. Differences are observed generator-versus-committed-data values, not expected values written into code.

## Changed cells

| Order ID | Column | Committed value | Regenerated value |
|---:|---|---:|---:|
| 107108 | order_value_inr | 181.0 | 207.0 |
| 107232 | order_value_inr | 422.0 | 468.0 |
| 101178 | order_value_inr | 388.0 | 414.0 |
| 103221 | order_value_inr | 299.0 | 300.0 |
| 104757 | order_value_inr | 174.0 | 180.0 |
| 107002 | order_value_inr | 117.0 | 138.0 |
| 110826 | order_value_inr | 137.0 | 180.0 |
| 105548 | order_value_inr | 305.0 | 360.0 |
| 111417 | order_value_inr | 462.0 | 468.0 |
| 104021 | order_value_inr | 127.0 | 138.0 |
| 105848 | order_value_inr | INR 108 | INR 180 |
| 105632 | order_value_inr | 330.0 | 345.0 |
| 108750 | order_value_inr | 349.0 | 360.0 |
| 101294 | order_value_inr | 83.0 | 276.0 |
| 101294 | order_value_inr | 83.0 | 276.0 |
| 110331 | order_value_inr | INR 191 | INR 276 |
| 100574 | order_value_inr | 216.0 | 300.0 |
| 103556 | order_value_inr | 69.0 | 138.0 |
| 104344 | order_value_inr | 242.0 | 276.0 |
| 106460 | order_value_inr | 347.0 | 390.0 |
| 105036 | order_value_inr | INR 306 | INR 312 |
| 109982 | order_value_inr | 208.0 | 300.0 |
