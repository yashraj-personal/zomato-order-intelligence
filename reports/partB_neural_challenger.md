# Part B Stage 3 — PyTorch neural-network challenger

## Shared data and preprocessing

This challenger uses the same Part A `train.csv` and `test.csv` as Stage 2. Its normalized train-data SHA-256 is `33f94c4b9bd22bd726788a57f283ff6baec9cce451cf9388671a9c4448b234a9`. It loads the fitted Stage 2 pipeline and uses that exact saved feature engineering and preprocessing for the same observations. The internal validation holdout is 20% of Part A training rows, stratified by `cancelled`, with `random_state=42`: fit rows 7,654, validation rows 1,914. The test set is not used for early stopping, scheduling, or checkpoint selection. The CPU device is `cpu`; NumPy seed, PyTorch seed, and DataLoader seed are all 42.

## Architecture and parameter count

Architecture: Linear(33, 64) → BatchNorm1d(64) → ReLU → Linear(64, 32) → BatchNorm1d(32) → ReLU → Linear(32, 1). Batch normalization precedes ReLU in both hidden blocks; the output layer has no activation or batch normalization. All Linear weights use Kaiming/He initialization and biases are zeroed.

Linear formula count: `(input_features × 64 + 64) + (64 × 32 + 32) + (32 × 1 + 1)` = 4289. BatchNorm trainable scale/shift count: `(64 × 2) + (32 × 2)` = 192. Total formula count = **4481**; `sum(p.numel() for p in model.parameters())` = **4481**. Equality assertion passed.

## Training and early stopping

Loss is `BCEWithLogitsLoss` with training-fold positive-class weight `negative / positive = 17.898765`; optimizer is Adam with initial learning rate 0.001. A `DataLoader` uses mini-batches of 256, shuffling enabled, and 0 workers for Windows compatibility. Each batch executes zero-grad, forward, loss, backward, optimizer step in that order. Validation runs under `torch.no_grad()`. Cosine annealing changes the learning rate each epoch; early stopping monitors validation PR-AUC with patience 8 and a maximum of 60 epochs.

Early stopping triggered at epoch 16 after 8 stale epochs; best validation PR-AUC was at epoch 8.

| epoch | training_loss | validation_pr_auc | learning_rate |
| --- | --- | --- | --- |
| 1.0000000 | 1.3434009 | 0.1057845 | 0.0009993 |
| 2.0000000 | 1.2225907 | 0.1291085 | 0.0009973 |
| 3.0000000 | 1.1787815 | 0.1354875 | 0.0009939 |
| 4.0000000 | 1.1481931 | 0.1515630 | 0.0009892 |
| 5.0000000 | 1.1236266 | 0.1568413 | 0.0009831 |
| 6.0000000 | 1.1021593 | 0.1645103 | 0.0009758 |
| 7.0000000 | 1.0826344 | 0.1661837 | 0.0009671 |
| 8.0000000 | 1.0657843 | 0.1733081 | 0.0009572 |
| 9.0000000 | 1.0532612 | 0.1661638 | 0.0009460 |
| 10.0000000 | 1.0335224 | 0.1687607 | 0.0009337 |
| 11.0000000 | 1.0223645 | 0.1681721 | 0.0009201 |
| 12.0000000 | 1.0112400 | 0.1694236 | 0.0009055 |
| 13.0000000 | 0.9898951 | 0.1660195 | 0.0008897 |
| 14.0000000 | 0.9785329 | 0.1655063 | 0.0008729 |
| 15.0000000 | 0.9657813 | 0.1642340 | 0.0008550 |
| 16.0000000 | 0.9486038 | 0.1629797 | 0.0008362 |

## Checkpoint verification

The best state dictionary was saved to `models/cancel_mlp.pt`, loaded into a freshly constructed model, and evaluated in `eval()` mode. The maximum absolute difference between the original best-model and reloaded validation logits is 0; the required <=1e-6 assertion passed. The checkpoint is 24,565 bytes (0.023 MiB), SHA-256 `8d3af4078655c360cc6b7338d375ec62dbe452abab3b33a443447c5874b1686c`, below 25 MB.

## Held-out comparison at the shared Stage 2 threshold

The Stage 2 threshold is 0.15, selected from its training-only out-of-fold predictions, and is applied unchanged to both models. Both models were evaluated on the same Part A test orders. The neural model's validation split is used only for early stopping; no neural-specific threshold is selected.

| model | pr_auc | recall | precision | accuracy | cost_inr_per_1000 | confusion_matrix |
| --- | --- | --- | --- | --- | --- | --- |
| Selected Stage 2 classifier | 0.20518 | 0.27559 | 0.27344 | 0.92266 | 5198.57860 | [[2172, 93], [92, 35]] |
| PyTorch neural challenger | 0.17727 | 0.98425 | 0.05768 | 0.14548 | 12905.51839 | [[223, 2042], [2, 125]] |

### Serving recommendation (under 150 words)

Serve the Stage 2 classifier. At the same 0.15 threshold, test PR-AUC is 0.2052 for Stage 2 and 0.1773 for the neural model; cost is INR 5198.58 versus INR 12905.52 per 1,000. Stage 2 accuracy is 0.9227 versus 0.1455; the logistic model is easier to explain to operations, while the neural network adds complexity without a better joint ranking-and-cost result under the shared rule. Keep human review for flagged orders.

Word count: 70.

Run after Stage 2 from the repository root with `PYTHONPATH=.` and `python scripts/partB_neural.py`.
