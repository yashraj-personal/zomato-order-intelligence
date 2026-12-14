# Part B Stage 3 — PyTorch neural-network challenger

## Shared data and preprocessing

This challenger uses the same Part A `train.csv` and `test.csv` as Stage 2. Its normalized train-data SHA-256 is `ebbc1ddbf30ad7146b8e58ab6359b2017069f3567eb72f250cb3062ad5c0e272`. It loads the fitted Stage 2 pipeline and uses that exact saved feature engineering and preprocessing for the same observations. The internal validation holdout is 20% of Part A training rows, stratified by `cancelled`, with `random_state=42`: fit rows 7,654, validation rows 1,914. The test set is not used for early stopping, scheduling, or checkpoint selection. The CPU device is `cpu`; NumPy seed, PyTorch seed, and DataLoader seed are all 42.

## Architecture and parameter count

Architecture: Linear(33, 64) → BatchNorm1d(64) → ReLU → Linear(64, 32) → BatchNorm1d(32) → ReLU → Linear(32, 1). Batch normalization precedes ReLU in both hidden blocks; the output layer has no activation or batch normalization. All Linear weights use Kaiming/He initialization and biases are zeroed.

Linear formula count: `(input_features × 64 + 64) + (64 × 32 + 32) + (32 × 1 + 1)` = 4289. BatchNorm trainable scale/shift count: `(64 × 2) + (32 × 2)` = 192. Total formula count = **4481**; `sum(p.numel() for p in model.parameters())` = **4481**. Equality assertion passed.

## Training and early stopping

Loss is `BCEWithLogitsLoss` with training-fold positive-class weight `negative / positive = 14.277445`; optimizer is Adam with initial learning rate 0.001. A `DataLoader` uses mini-batches of 256, shuffling enabled, and 0 workers for Windows compatibility. Each batch executes zero-grad, forward, loss, backward, optimizer step in that order. Validation runs under `torch.no_grad()`. Cosine annealing changes the learning rate each epoch; early stopping monitors validation PR-AUC with patience 8 and a maximum of 60 epochs.

Early stopping triggered at epoch 18 after 8 stale epochs; best validation PR-AUC was at epoch 10.

| epoch | training_loss | validation_pr_auc | learning_rate |
| --- | --- | --- | --- |
| 1.0000000 | 1.3058552 | 0.1385822 | 0.0009993 |
| 2.0000000 | 1.1701654 | 0.1682806 | 0.0009973 |
| 3.0000000 | 1.1147376 | 0.1833537 | 0.0009939 |
| 4.0000000 | 1.0813175 | 0.1854281 | 0.0009892 |
| 5.0000000 | 1.0550430 | 0.1957428 | 0.0009831 |
| 6.0000000 | 1.0304431 | 0.1973899 | 0.0009758 |
| 7.0000000 | 1.0118955 | 0.2005709 | 0.0009671 |
| 8.0000000 | 0.9896964 | 0.2059259 | 0.0009572 |
| 9.0000000 | 0.9743838 | 0.2046108 | 0.0009460 |
| 10.0000000 | 0.9558568 | 0.2068013 | 0.0009337 |
| 11.0000000 | 0.9483410 | 0.2000828 | 0.0009201 |
| 12.0000000 | 0.9302930 | 0.2010296 | 0.0009055 |
| 13.0000000 | 0.9155252 | 0.2037381 | 0.0008897 |
| 14.0000000 | 0.9039601 | 0.2031744 | 0.0008729 |
| 15.0000000 | 0.8909758 | 0.2027160 | 0.0008550 |
| 16.0000000 | 0.8820806 | 0.2035599 | 0.0008362 |
| 17.0000000 | 0.8701862 | 0.2047112 | 0.0008165 |
| 18.0000000 | 0.8632570 | 0.2027237 | 0.0007960 |

## Checkpoint verification

The best state dictionary was saved to `models/cancel_mlp.pt`, loaded into a freshly constructed model, and evaluated in `eval()` mode. The maximum absolute difference between the original best-model and reloaded validation logits is 0; the required <=1e-6 assertion passed. The checkpoint is 24,565 bytes (0.023 MiB), SHA-256 `0becf4e01ec55134c84566325ed05215d4a6c85d843b8cfccede3a4aaef42893`, below 25 MB.

## Held-out comparison at the shared Stage 2 threshold

The Stage 2 threshold is 0.11, selected from its training-only out-of-fold predictions, and is applied unchanged to both models. Both models were evaluated on the same Part A test orders. The neural model's validation split is used only for early stopping; no neural-specific threshold is selected.

| model | pr_auc | recall | precision | accuracy | cost_inr_per_1000 | confusion_matrix |
| --- | --- | --- | --- | --- | --- | --- |
| Selected Stage 2 classifier | 0.21735 | 0.43949 | 0.18351 | 0.83487 | 6339.88294 | [[1928, 307], [88, 69]] |
| PyTorch neural challenger | 0.18956 | 0.95541 | 0.07180 | 0.18645 | 12510.45151 | [[296, 1939], [7, 150]] |

### Serving recommendation (under 150 words)

Serve the Stage 2 classifier. At the same 0.11 threshold, test PR-AUC is 0.2174 for Stage 2 and 0.1896 for the neural model; cost is INR 6339.88 versus INR 12510.45 per 1,000. Stage 2 accuracy is 0.8349 versus 0.1865; the logistic model is easier to explain to operations, while the neural network adds complexity without a better joint ranking-and-cost result under the shared rule. Keep human review for flagged orders.

Word count: 70.

Run after Stage 2 from the repository root with `PYTHONPATH=.` and `python scripts/partB_neural.py`.
