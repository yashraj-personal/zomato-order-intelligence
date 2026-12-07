"""Train and evaluate the Part B Stage 3 PyTorch challenger."""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.partb_common import ROOT, read_part_a, sha256_file, transform_features


SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8
MODEL_PIPELINE_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
CHECKPOINT_PATH = Path(os.getenv("ZOI_NEURAL_CHECKPOINT_PATH", str(ROOT / "models" / "cancel_mlp.pt")))
REPORT_PATH = Path(os.getenv("ZOI_NEURAL_REPORT_PATH", str(ROOT / "reports" / "partB_neural_challenger.md")))


class CancelMLP(nn.Module):
    """Two hidden layers; BatchNorm precedes ReLU in each hidden block."""

    def __init__(self, input_features: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def dense_float32(matrix) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def cost_at_threshold(y_true, probability, threshold: float) -> dict:
    truth = np.asarray(y_true, dtype=int)
    pred = (np.asarray(probability, dtype=float) >= threshold).astype(int)
    tn = int(np.sum((truth == 0) & (pred == 0)))
    fp = int(np.sum((truth == 0) & (pred == 1)))
    fn = int(np.sum((truth == 1) & (pred == 0)))
    tp = int(np.sum((truth == 1) & (pred == 1)))
    cost = ((120.0 * fn + 15.0 * fp) / len(truth)) * 1000.0
    return {
        "pr_auc": float(average_precision_score(truth, probability)),
        "recall": float(recall_score(truth, pred, zero_division=0)),
        "precision": float(precision_score(truth, pred, zero_division=0)),
        "accuracy": float(accuracy_score(truth, pred)),
        "cost_inr_per_1000": float(cost),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "confusion_matrix": f"[[{tn}, {fp}], [{fn}, {tp}]]",
    }


def md_table(frame: pd.DataFrame, float_format: str = ".5f") -> str:
    values = frame.copy()
    for col in values.select_dtypes(include=["number"]).columns:
        values[col] = values[col].map(lambda x: "" if pd.isna(x) else format(float(x), float_format))
    cols = [str(c) for c in values.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    lines.extend("| " + " | ".join(str(v) for v in row) + " |" for row in values.itertuples(index=False, name=None))
    return "\n".join(lines)


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    device = torch.device("cpu")
    assert device.type == "cpu"

    train, test = read_part_a()
    y = train["cancelled"].to_numpy(dtype=np.float32)
    y_test = test["cancelled"].to_numpy(dtype=np.int64)
    stage2_pipeline = joblib.load(MODEL_PIPELINE_PATH)
    assert stage2_pipeline.steps[0][0] == "feature_builder"
    x_train = dense_float32(transform_features(stage2_pipeline, train))
    x_test = dense_float32(transform_features(stage2_pipeline, test))
    assert x_train.shape[0] == len(train) and x_test.shape[0] == len(test)
    input_features = int(x_train.shape[1])

    # Required stratified 80/20 holdout within Part A training data.
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train, y, test_size=0.2, random_state=SEED, stratify=y,
    )
    positives = float((y_fit == 1).sum())
    negatives = float((y_fit == 0).sum())
    positive_weight = negatives / positives
    model = CancelMLP(input_features).to(device)

    linear_parameters = (input_features * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
    batch_norm_parameters = (64 * 2) + (32 * 2)
    formula_count = linear_parameters + batch_norm_parameters
    torch_count = sum(parameter.numel() for parameter in model.parameters())
    assert formula_count == torch_count
    assert isinstance(model.network[0], nn.Linear)
    assert isinstance(model.network[1], nn.BatchNorm1d) and isinstance(model.network[2], nn.ReLU)
    assert isinstance(model.network[3], nn.Linear)
    assert isinstance(model.network[4], nn.BatchNorm1d) and isinstance(model.network[5], nn.ReLU)
    assert isinstance(model.network[6], nn.Linear) and len(model.network) == 7
    assert all(torch.isfinite(layer.weight).all() for layer in model.modules() if isinstance(layer, nn.Linear))
    print(f"Network parameters: formula={formula_count}; torch={torch_count}; input_features={input_features}", flush=True)

    train_dataset = TensorDataset(
        torch.from_numpy(x_fit), torch.from_numpy(y_fit.astype(np.float32)),
    )
    loader_generator = torch.Generator(device="cpu").manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=loader_generator,
        num_workers=0, drop_last=False,
    )
    val_features = torch.from_numpy(x_val).to(device)
    val_labels = y_val.astype(np.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-5)

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    epoch_rows = []
    best_ap = -np.inf
    best_epoch = 0
    stale_epochs = 0
    early_stop_epoch = MAX_EPOCHS

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        weighted_loss_sum = 0.0
        observed = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            weighted_loss_sum += float(loss.detach().cpu()) * len(batch_y)
            observed += len(batch_y)

        model.eval()
        with torch.no_grad():
            validation_logits = model(val_features)
            validation_prob = torch.sigmoid(validation_logits).cpu().numpy()
        validation_ap = float(average_precision_score(y_val, validation_prob))
        train_loss = weighted_loss_sum / observed
        scheduler.step()
        learning_rate = float(optimizer.param_groups[0]["lr"])
        epoch_rows.append({
            "epoch": epoch,
            "training_loss": train_loss,
            "validation_pr_auc": validation_ap,
            "learning_rate": learning_rate,
        })
        print(f"Epoch {epoch:02d}/{MAX_EPOCHS}: loss={train_loss:.5f} val_pr_auc={validation_ap:.5f} lr={learning_rate:.8f}", flush=True)

        if validation_ap > best_ap + 1e-8:
            best_ap = validation_ap
            best_epoch = epoch
            stale_epochs = 0
            torch.save(model.state_dict(), CHECKPOINT_PATH)
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                early_stop_epoch = epoch
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}; patience={PATIENCE}.", flush=True)
                break

    # Load the best epoch into a new instance and compare deterministic logits.
    saved_state = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(saved_state)
    model.eval()
    fresh_model = CancelMLP(input_features).to(device)
    fresh_model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True))
    fresh_model.eval()
    with torch.no_grad():
        best_logits = model(val_features).cpu().numpy()
        fresh_logits = fresh_model(val_features).cpu().numpy()
    max_logit_difference = float(np.max(np.abs(best_logits - fresh_logits)))
    assert max_logit_difference <= 1e-6
    validation_prob = torch.sigmoid(torch.from_numpy(best_logits)).numpy()

    with THRESHOLD_PATH.open("r", encoding="utf-8") as stream:
        threshold_info = json.load(stream)
    threshold = float(threshold_info["threshold"])
    assert 0.05 <= threshold <= 0.95
    neural_threshold_rows = [
        {"threshold": float(candidate), **cost_at_threshold(y_val, validation_prob, float(candidate))}
        for candidate in np.round(np.arange(0.05, 0.951, 0.01), 2)
    ]
    neural_threshold_row = min(
        neural_threshold_rows,
        key=lambda row: (row["cost_inr_per_1000"], row["threshold"]),
    )
    neural_threshold = float(neural_threshold_row["threshold"])
    assert neural_threshold_row["cost_inr_per_1000"] == min(row["cost_inr_per_1000"] for row in neural_threshold_rows)
    with torch.no_grad():
        neural_test_logits = model(torch.from_numpy(x_test).to(device)).cpu().numpy()
        neural_test_probability = torch.sigmoid(torch.from_numpy(neural_test_logits)).numpy()
    neural_metrics = cost_at_threshold(y_test, neural_test_probability, neural_threshold)

    stage2_probability = np.asarray(stage2_pipeline.predict_proba(test)[:, 1], dtype=float)
    stage2_metrics = cost_at_threshold(y_test, stage2_probability, threshold)
    comparison = pd.DataFrame([
        {"model": "Selected Stage 2 classifier", "threshold": threshold, **stage2_metrics},
        {"model": "PyTorch neural challenger", "threshold": neural_threshold, **neural_metrics},
    ])[["model", "pr_auc", "recall", "precision", "accuracy", "cost_inr_per_1000", "confusion_matrix"]]

    if (neural_metrics["pr_auc"] > stage2_metrics["pr_auc"] and
            neural_metrics["cost_inr_per_1000"] <= stage2_metrics["cost_inr_per_1000"]):
        recommendation = (
            f"Serve the neural challenger: its test PR-AUC is {neural_metrics['pr_auc']:.4f} versus "
            f"{stage2_metrics['pr_auc']:.4f} for Stage 2 and its model-specific cost is INR "
            f"{neural_metrics['cost_inr_per_1000']:.2f} versus INR {stage2_metrics['cost_inr_per_1000']:.2f} per 1,000. "
            "It improves ranking and operating cost on this held-out comparison, while giving up the logistic model's direct coefficient interpretation; retain human oversight."
        )
    else:
        recommendation = (
            f"Serve the Stage 2 classifier: test PR-AUC is {stage2_metrics['pr_auc']:.4f} versus "
            f"{neural_metrics['pr_auc']:.4f} for the neural model and model-specific cost is INR "
            f"{stage2_metrics['cost_inr_per_1000']:.2f} versus INR {neural_metrics['cost_inr_per_1000']:.2f} per 1,000. "
            f"Stage 2 accuracy is {stage2_metrics['accuracy']:.4f} versus {neural_metrics['accuracy']:.4f}; "
            "the logistic model is easier to explain to operations, while the neural network adds complexity without a better joint ranking-and-cost result. Keep human review for flagged orders."
        )
    recommendation_words = len(recommendation.split())
    assert recommendation_words <= 150

    model_bytes = CHECKPOINT_PATH.stat().st_size
    model_hash = sha256_file(CHECKPOINT_PATH)
    assert model_bytes < 25 * 1024 * 1024
    epoch_table = pd.DataFrame(epoch_rows)
    assert len(epoch_table) <= MAX_EPOCHS and best_epoch >= 1
    assert all(0.0 <= row["validation_pr_auc"] <= 1.0 for row in epoch_rows)
    early_text = (f"Early stopping triggered at epoch {early_stop_epoch} after {PATIENCE} stale epochs; "
                  f"best validation PR-AUC was at epoch {best_epoch}.") if early_stop_epoch < MAX_EPOCHS else (
                  f"The 60-epoch cap was reached; the best validation PR-AUC was at epoch {best_epoch}."
    )
    report = f"""# Part B Stage 3 — PyTorch neural-network challenger

## Shared data and preprocessing

This challenger reads the original Part A `train.csv` and `test.csv` files without regenerating them. It loads the fitted Stage 2 pipeline and uses that exact saved feature engineering and preprocessing for the same observations. The internal validation holdout is 20% of Part A training rows, stratified by `cancelled`, with `random_state=42`: fit rows {len(y_fit):,}, validation rows {len(y_val):,}. The test set is not used for early stopping, scheduling, or checkpoint selection. The CPU device is `{device}`; NumPy seed, PyTorch seed, and DataLoader seed are all 42.

## Architecture and parameter count

Architecture: Linear({input_features}, 64) → BatchNorm1d(64) → ReLU → Linear(64, 32) → BatchNorm1d(32) → ReLU → Linear(32, 1). Batch normalization precedes ReLU in both hidden blocks; the output layer has no activation or batch normalization. All Linear weights use Kaiming/He initialization and biases are zeroed.

Linear formula count: `(input_features × 64 + 64) + (64 × 32 + 32) + (32 × 1 + 1)` = {linear_parameters}. BatchNorm trainable scale/shift count: `(64 × 2) + (32 × 2)` = {batch_norm_parameters}. Total formula count = **{formula_count}**; `sum(p.numel() for p in model.parameters())` = **{torch_count}**. Equality assertion passed.

## Training and early stopping

Loss is `BCEWithLogitsLoss` with training-fold positive-class weight `negative / positive = {positive_weight:.6f}`; optimizer is Adam with initial learning rate 0.001. A `DataLoader` uses mini-batches of 256, shuffling enabled, and 0 workers for Windows compatibility. Each batch executes zero-grad, forward, loss, backward, optimizer step in that order. Validation runs under `torch.no_grad()`. Cosine annealing changes the learning rate each epoch; early stopping monitors validation PR-AUC with patience {PATIENCE} and a maximum of {MAX_EPOCHS} epochs.

{early_text}

{md_table(epoch_table, '.7f')}

## Checkpoint verification

The best state dictionary was saved to `{CHECKPOINT_PATH.name}`, loaded into a freshly constructed model, and evaluated in `eval()` mode. The maximum absolute difference between the original best-model and reloaded validation logits is {max_logit_difference:.12g}; the required <=1e-6 assertion passed. The checkpoint is {model_bytes:,} bytes ({model_bytes/1024/1024:.3f} MiB), SHA-256 `{model_hash}`, below 25 MB.

## Held-out comparison at model-specific thresholds

The Stage 2 threshold is {threshold:.2f}, selected from its training-only out-of-fold predictions. The neural threshold is {neural_threshold:.2f}, selected from the neural model's validation predictions by minimizing the same false-negative/false-positive cost; ties choose the lower threshold. Both models were evaluated on the same Part A test orders. Neither threshold was tuned on test data.

{md_table(comparison, '.5f')}

### Serving recommendation (under 150 words)

{recommendation}

Word count: {recommendation_words}.

Run after Stage 2 from the repository root with `PYTHONPATH=.` and `python scripts/partB_neural.py`.
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8", newline="\n")
    print(f"Checkpoint reload max-logit-diff={max_logit_difference:.3g}; size={model_bytes} bytes; wrote {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    with warnings.catch_warnings(record=False):
        warnings.simplefilter("default")
        main()
