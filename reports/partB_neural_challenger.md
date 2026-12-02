# Part B Stage 3 — PyTorch neural-network challenger

## Shared data and preprocessing

This challenger reads the original Part A `train.csv` and `test.csv` files without regenerating them. It loads the fitted Stage 2 pipeline and uses that exact saved feature engineering and preprocessing for the same observations. The internal validation holdout is 20% of Part A training rows, stratified by `cancelled`, with `random_state=42`: fit rows 7,654, validation rows 1,914. The test set is not used for early stopping, scheduling, or checkpoint selection. The CPU device is `cpu`; NumPy seed, PyTorch seed, and DataLoader seed are all 42.

## Architecture and parameter count

Architecture: Linear(33, 64) → BatchNorm1d(64) → ReLU → Linear(64, 32) → BatchNorm1d(32) → ReLU → Linear(32, 1). Batch normalization precedes ReLU in both hidden blocks; the output layer has no activation or batch normalization. All Linear weights use Kaiming/He initialization and biases are zeroed.

Linear formula count: `(input_features × 64 + 64) + (64 × 32 + 32) + (32 × 1 + 1)` = 4289. BatchNorm trainable scale/shift count: `(64 × 2) + (32 × 2)` = 192. Total formula count = **4481**; `sum(p.numel() for p in model.parameters())` = **4481**. Equality assertion passed.

## Training and early stopping

Loss is `BCEWithLogitsLoss` with training-fold positive-class weight `negative / positive = 17.898765`; optimizer is Adam with initial learning rate 0.001. A `DataLoader` uses mini-batches of 256, shuffling enabled, and 0 workers for Windows compatibility. Each batch executes zero-grad, forward, loss, backward, optimizer step in that order. Validation runs under `torch.no_grad()`. Cosine annealing changes the learning rate each epoch; early stopping monitors validation PR-AUC with patience 8 and a maximum of 60 epochs.

Early stopping triggered at epoch 16 after 8 stale epochs; best validation PR-AUC was at epoch 8.

| epoch | training_loss | validation_pr_auc | learning_rate |
| --- | --- | --- | --- |
| 1.0000000 | 1.3434536 | 0.1058565 | 0.0009993 |
| 2.0000000 | 1.2226315 | 0.1290485 | 0.0009973 |
| 3.0000000 | 1.1788310 | 0.1356419 | 0.0009939 |
| 4.0000000 | 1.1482575 | 0.1518018 | 0.0009892 |
| 5.0000000 | 1.1235809 | 0.1568683 | 0.0009831 |
| 6.0000000 | 1.1022779 | 0.1643733 | 0.0009758 |
| 7.0000000 | 1.0826335 | 0.1659046 | 0.0009671 |
| 8.0000000 | 1.0657669 | 0.1751956 | 0.0009572 |
| 9.0000000 | 1.0535677 | 0.1666421 | 0.0009460 |
| 10.0000000 | 1.0334820 | 0.1701041 | 0.0009337 |
| 11.0000000 | 1.0227372 | 0.1685461 | 0.0009201 |
| 12.0000000 | 1.0116177 | 0.1686435 | 0.0009055 |
| 13.0000000 | 0.9904767 | 0.1671415 | 0.0008897 |
| 14.0000000 | 0.9788566 | 0.1666983 | 0.0008729 |
| 15.0000000 | 0.9660059 | 0.1650587 | 0.0008550 |
| 16.0000000 | 0.9487579 | 0.1638844 | 0.0008362 |

## Checkpoint verification

The best state dictionary was saved to `models/cancel_mlp.pt`, loaded into a freshly constructed model, and evaluated in `eval()` mode. The maximum absolute difference between the original best-model and reloaded validation logits is 0; the required <=1e-6 assertion passed. The checkpoint is 24,565 bytes (0.023 MiB), SHA-256 `3095426d85eae6b717d5684257ff91ece62d0689294d5daa86ff1ca9092c551d`, below 25 MB.

## Held-out comparison at the fixed Stage 2 threshold

The Stage 2 cost threshold is 0.15, selected from Stage 2 training-only out-of-fold predictions and loaded unchanged from `models/cancel_threshold.json`. Both models were evaluated on the same Part A test orders. Threshold was not tuned on test data.

| model | pr_auc | recall | precision | accuracy | cost_inr_per_1000 | confusion_matrix |
| --- | --- | --- | --- | --- | --- | --- |
| Selected Stage 2 classifier | 0.20524 | 0.27559 | 0.27344 | 0.92266 | 5198.57860 | [[2172, 93], [92, 35]] |
| PyTorch neural challenger | 0.17757 | 0.98425 | 0.05779 | 0.14716 | 12880.43478 | [[227, 2038], [2, 125]] |

### Serving recommendation (under 150 words)

Serve the Stage 2 classifier: test PR-AUC is 0.2052 versus 0.1776 for the neural model and fixed-threshold cost is INR 5198.58 versus INR 12880.43 per 1,000. Stage 2 accuracy is 0.9227 versus 0.1472; the logistic model is easier to explain to operations, while the neural network adds complexity without a better joint ranking-and-cost result. Keep human review for flagged orders.

Word count: 60.

Run after Stage 2 from the repository root with `PYTHONPATH=.` and `python scripts/partB_neural.py`.
