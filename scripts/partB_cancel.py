"""Train, evaluate, and save the Part B Stage 2 cancellation-risk system."""

from __future__ import annotations

import json
import hashlib
import warnings

import imblearn
import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import build_features
from src.calibration import fit_oof_isotonic_calibration
from src.partb_common import (
    ETA_EXCLUDED,
    ROOT,
    frequency_counts,
    make_pipeline,
    make_preprocessor,
    read_part_a,
    sha256_file,
    sha256_lf_text_file,
    lf_text_bytes,
    transform_features,
)


TARGET = "cancelled"
SEED = 42
MAX_THREADS = 2
FN_COST = 120.0
FP_COST = 15.0
REPORT_PATH = ROOT / "reports" / "partB_cancel_risk.md"
MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
CALIBRATION_PATH = ROOT / "models" / "cancel_calibration.json"


def build_candidate(name: str, counts: dict, pos_weight: float):
    if name == "Logistic Regression (default)":
        return make_pipeline(LogisticRegression(), counts, linear=True)
    if name == "Logistic Regression (class weighted)":
        return make_pipeline(LogisticRegression(class_weight="balanced"), counts, linear=True)
    if name == "Logistic Regression + SMOTE":
        return ImbPipeline([
            ("feature_builder", FunctionTransformer(build_features, kw_args={"freq_counts": counts}, validate=False)),
            ("preprocess", make_preprocessor(linear=True)),
            ("smote", SMOTE(random_state=SEED)),
            ("model", LogisticRegression()),
        ])
    if name == "Random Forest (class weighted)":
        return make_pipeline(
            RandomForestClassifier(
                n_estimators=250, max_depth=14, min_samples_leaf=8,
                max_features=0.8, class_weight="balanced_subsample",
                n_jobs=MAX_THREADS, random_state=SEED,
            ), counts, linear=False,
        )
    if name == "XGBoost (scale_pos_weight)":
        return make_pipeline(
            XGBClassifier(
                objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                n_estimators=300, learning_rate=0.04, max_depth=3,
                min_child_weight=5, subsample=0.9, colsample_bytree=0.9,
                reg_lambda=2.0, scale_pos_weight=pos_weight,
                n_jobs=MAX_THREADS, random_state=SEED, verbosity=0,
            ), counts, linear=False,
        )
    raise ValueError(f"Unknown cancellation candidate: {name}")


def metrics_at_threshold(y_true, probabilities, threshold: float) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    pred = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision = float(precision_score(y_true, pred, zero_division=0))
    recall = float(recall_score(y_true, pred, zero_division=0))
    f1 = float(f1_score(y_true, pred, zero_division=0))
    manual_precision = tp / (tp + fp) if tp + fp else 0.0
    manual_recall = tp / (tp + fn) if tp + fn else 0.0
    manual_f1 = (2 * manual_precision * manual_recall / (manual_precision + manual_recall)
                 if manual_precision + manual_recall else 0.0)
    assert np.isclose(precision, manual_precision, atol=1e-12)
    assert np.isclose(recall, manual_recall, atol=1e-12)
    assert np.isclose(f1, manual_f1, atol=1e-12)
    cost_1000 = ((FN_COST * fn + FP_COST * fp) / len(y_true)) * 1000.0
    return {
        "threshold": float(threshold), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "precision": precision, "recall": recall, "f1": f1,
        "manual_precision": manual_precision, "manual_recall": manual_recall,
        "manual_f1": manual_f1, "cost_inr_per_1000": float(cost_1000),
    }


def md_table(frame: pd.DataFrame, float_format: str = ".4f") -> str:
    if frame.empty:
        return "(No rows.)"
    values = frame.copy()
    for col in values.select_dtypes(include=["number"]).columns:
        values[col] = values[col].map(lambda x: "" if pd.isna(x) else format(float(x), float_format))
    cols = [str(c) for c in values.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in values.itertuples(index=False, name=None)]
    return "\n".join(lines)


def report_metrics(name: str, y_true, probabilities, threshold: float) -> dict:
    metrics = metrics_at_threshold(y_true, probabilities, threshold)
    metrics["model"] = name
    metrics["pr_auc"] = float(average_precision_score(y_true, probabilities))
    metrics["confusion_matrix"] = f"[[{metrics['tn']}, {metrics['fp']}], [{metrics['fn']}, {metrics['tp']}]]"
    return metrics


def main() -> None:
    np.random.seed(SEED)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    train, test = read_part_a()
    data_hash = sha256_lf_text_file(ROOT / "data" / "train.csv")
    y = train[TARGET].astype(int)
    y_test = test[TARGET].astype(int)
    assert set(y.unique()) == {0, 1} and set(y_test.unique()) == {0, 1}
    counts = frequency_counts(train)
    negatives, positives = int((y == 0).sum()), int((y == 1).sum())
    test_negatives, test_positives = int((y_test == 0).sum()), int((y_test == 1).sum())
    pos_weight = negatives / positives
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(train, y))
    assert len(folds) == 5
    print(f"Cancellation target: train 0={negatives} 1={positives}; test 0={test_negatives} 1={test_positives}; scale_pos_weight={pos_weight:.6f}", flush=True)

    # Imbalance baseline and deliberately leaky diagnostic (reporting only).
    dummy = DummyClassifier(strategy="most_frequent").fit(train, y)
    dummy_accuracy = float(accuracy_score(y_test, dummy.predict(test)))
    no_skill = np.full(len(y_test), float(y_test.mean()))
    no_skill_pr_auc = float(average_precision_score(y_test, no_skill))
    assert np.isclose(no_skill_pr_auc, float(y_test.mean()), atol=1e-12)
    leaky_columns = ["refund_issued", "delivery_time_min"]
    leaky_pre = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())]), leaky_columns)
    ], remainder="drop")
    leaky_pipeline = Pipeline([("preprocess", leaky_pre), ("model", LogisticRegression())])
    leaky_pipeline.fit(train[leaky_columns], y)
    leaky_probability = leaky_pipeline.predict_proba(test[leaky_columns])[:, 1]
    leaky_auc = float(roc_auc_score(y_test, leaky_probability))

    # Five required approaches, same stratified fold indices for each.
    names = [
        "Logistic Regression (default)",
        "Logistic Regression (class weighted)",
        "Logistic Regression + SMOTE",
        "Random Forest (class weighted)",
        "XGBoost (scale_pos_weight)",
    ]
    scoring = {
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
    }
    cv_rows = []
    for name in names:
        scores = cross_validate(
            build_candidate(name, counts, pos_weight), train, y,
            cv=folds, scoring=scoring, n_jobs=1,
            return_train_score=False, error_score="raise",
        )
        cv_rows.append({
            "approach": name,
            "mean_precision": float(np.mean(scores["test_precision"])),
            "mean_recall": float(np.mean(scores["test_recall"])),
            "mean_f1": float(np.mean(scores["test_f1"])),
            "mean_pr_auc": float(np.mean(scores["test_pr_auc"])),
            "mean_roc_auc": float(np.mean(scores["test_roc_auc"])),
            "std_pr_auc": float(np.std(scores["test_pr_auc"], ddof=1)),
        })
        print(f"Completed 5-fold CV: {name}; PR-AUC={cv_rows[-1]['mean_pr_auc']:.5f}", flush=True)
    comparison = pd.DataFrame(cv_rows).sort_values("mean_pr_auc", ascending=False).reset_index(drop=True)
    selected_name = str(comparison.iloc[0]["approach"])
    first_mean, second_mean = float(comparison.iloc[0]["mean_pr_auc"]), float(comparison.iloc[1]["mean_pr_auc"])
    leading_std = float(comparison.iloc[0]["std_pr_auc"])
    near_tie = (first_mean - second_mean) < leading_std
    print(f"Selected by mean 5-fold PR-AUC: {selected_name}; near_tie={near_tie}", flush=True)

    # Logistic comparison at 0.5. The metric helper asserts hand calculations
    # from confusion-matrix counts against the library metrics.
    logistic_results = []
    logistic_models = {}
    for name in names[:2]:
        pipe = build_candidate(name, counts, pos_weight).fit(train, y)
        logistic_models[name] = pipe
        prob = pipe.predict_proba(test)[:, 1]
        logistic_results.append(report_metrics(name, y_test, prob, 0.5))
    for result in logistic_results:
        print(
            f"Manual confusion-matrix metrics PASS: {result['model']} "
            f"precision={result['manual_precision']:.6f} recall={result['manual_recall']:.6f} "
            f"f1={result['manual_f1']:.6f}",
            flush=True,
        )
    default_prob = logistic_models[names[0]].predict_proba(test.head(5))[:, 1]
    default_pred = (default_prob >= 0.5).astype(int)
    five_orders = pd.DataFrame({
        "order_id": test.head(5)["order_id"].astype(str).tolist(),
        "predicted_class_at_0.5": default_pred,
        "predicted_probability": default_prob,
    })

    # Full and explicitly pruned trees; held-out PR-AUC is descriptive only.
    full_tree = make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED), counts, linear=False)
    full_tree.fit(train, y)
    full_train_pr = float(average_precision_score(y, full_tree.predict_proba(train)[:, 1]))
    full_test_pr = float(average_precision_score(y_test, full_tree.predict_proba(test)[:, 1]))
    tree_model = full_tree.named_steps["model"]
    class_counts = np.bincount(y.to_numpy(), minlength=2).astype(float)
    class_probabilities = class_counts / class_counts.sum()
    manual_gini = float(1.0 - np.square(class_probabilities).sum())
    root_gini = float(tree_model.tree_.impurity[0])
    assert abs(manual_gini - root_gini) <= 1e-9
    print(f"Manual root Gini={manual_gini:.12f}; library root Gini={root_gini:.12f}; assertion PASS", flush=True)
    pruned = make_pipeline(
        DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=40, random_state=SEED),
        counts, linear=False,
    ).fit(train, y)
    pruned_train_pr = float(average_precision_score(y, pruned.predict_proba(train)[:, 1]))
    pruned_test_pr = float(average_precision_score(y_test, pruned.predict_proba(test)[:, 1]))
    pruned_names = pruned.named_steps["preprocess"].get_feature_names_out()
    pruned_tree = pruned.named_steps["model"]
    rules = export_text(pruned_tree, feature_names=list(pruned_names), max_depth=4)
    leaf_probabilities = []

    def collect_leaf_probabilities(node: int) -> None:
        if pruned_tree.tree_.children_left[node] == pruned_tree.tree_.children_right[node]:
            counts = np.asarray(pruned_tree.tree_.value[node]).reshape(-1)
            probabilities = counts / counts.sum()
            leaf_probabilities.append((float(probabilities[0]), float(probabilities[1])))
            return
        collect_leaf_probabilities(int(pruned_tree.tree_.children_left[node]))
        collect_leaf_probabilities(int(pruned_tree.tree_.children_right[node]))

    collect_leaf_probabilities(0)
    leaf_index = 0
    rule_lines = []
    for rule_line in rules.splitlines():
        if "|--- class:" in rule_line:
            probability_zero, probability_one = leaf_probabilities[leaf_index]
            rule_line += f" (class probabilities: 0={probability_zero:.4f}, 1={probability_one:.4f})"
            leaf_index += 1
        rule_lines.append(rule_line)
    assert leaf_index == len(leaf_probabilities)
    rules = "\n".join(rule_lines)

    # Training-only out-of-fold cost threshold sweep, then a single full-train fit.
    oof_probability = cross_val_predict(
        build_candidate(selected_name, counts, pos_weight), train, y,
        cv=folds, method="predict_proba", n_jobs=1,
    )[:, 1]
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    cost_rows = [metrics_at_threshold(y, oof_probability, float(t)) for t in thresholds]
    cost_table = pd.DataFrame(cost_rows)
    chosen_cost = cost_table.loc[cost_table["cost_inr_per_1000"].idxmin()]
    chosen_threshold = float(chosen_cost["threshold"])
    calibration = fit_oof_isotonic_calibration(y, oof_probability, folds=5, seed=SEED)
    calibration["train_data_sha256"] = data_hash
    calibration["selected_model"] = selected_name
    calibration["decision_threshold"] = chosen_threshold
    CALIBRATION_PATH.write_text(json.dumps(calibration, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        "OOF isotonic calibration: "
        f"Brier raw={calibration['raw_brier_score']:.6f}, cross-fitted={calibration['cross_fitted_calibrated_brier_score']:.6f}; "
        f"ECE raw={calibration['raw_expected_calibration_error']:.6f}, "
        f"cross-fitted={calibration['cross_fitted_calibrated_expected_calibration_error']:.6f}.", flush=True,
    )
    THRESHOLD_PATH.write_text(json.dumps({
        "threshold": chosen_threshold,
        "selected_model": selected_name,
        "selection_method": "minimum expected business cost on 5-fold out-of-fold training probabilities",
        "training_oof_cost_inr_per_1000": float(chosen_cost["cost_inr_per_1000"]),
        "false_negative_cost_inr": FN_COST,
        "false_positive_cost_inr": FP_COST,
        "threshold_grid": [0.05, 0.95, 0.01],
        "random_state": SEED,
        "train_data_sha256": data_hash,
    }, indent=2) + "\n", encoding="utf-8")

    final_pipeline = build_candidate(selected_name, counts, pos_weight).fit(train, y)
    final_test_probability = final_pipeline.predict_proba(test)[:, 1]
    cost_test = report_metrics(selected_name, y_test, final_test_probability, chosen_threshold)
    default_test = report_metrics(selected_name, y_test, final_test_probability, 0.5)
    threshold_report = pd.DataFrame([
        {"decision_rule": f"cost-optimized {chosen_threshold:.2f}", **cost_test},
        {"decision_rule": "default 0.50", **default_test},
    ])[["decision_rule", "threshold", "cost_inr_per_1000", "recall", "precision",
        "tn", "fp", "fn", "tp", "confusion_matrix", "pr_auc"]]
    print(f"Threshold selection complete: {chosen_threshold:.2f}; test cost={cost_test['cost_inr_per_1000']:.2f} INR/1000", flush=True)

    # SHAP TreeExplainer uses XGBoost raw margins; if XGBoost did not win CV,
    # this fit exists only to satisfy the required explanation audit.
    xgb_name = "XGBoost (scale_pos_weight)"
    shap_pipeline = final_pipeline if selected_name == xgb_name else build_candidate(xgb_name, counts, pos_weight).fit(train, y)
    shap_model = shap_pipeline.named_steps["model"]
    x_test_shap = transform_features(shap_pipeline, test)
    if hasattr(x_test_shap, "toarray"):
        x_test_shap = x_test_shap.toarray()
    x_test_shap = np.asarray(x_test_shap, dtype=np.float32)
    shap_names = list(shap_pipeline.named_steps["preprocess"].get_feature_names_out())
    explainer = shap.TreeExplainer(shap_model)
    shap_values = explainer.shap_values(x_test_shap, check_additivity=False)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, -1]
    expected = np.asarray(explainer.expected_value).reshape(-1)
    base_value = float(expected[-1])
    raw_margin = np.asarray(shap_model.predict(x_test_shap, output_margin=True), dtype=float).reshape(-1)
    additivity_errors = np.abs(base_value + shap_values.sum(axis=1) - raw_margin)
    shap_probability = shap_model.predict_proba(x_test_shap)[:, 1]
    order = np.argsort(shap_probability)
    local_indices = [int(order[-1]), int(order[len(order) // 2]), int(order[0])]
    local_labels = ["highest predicted risk", "median predicted risk", "lowest predicted risk"]
    global_shap = pd.DataFrame({
        "feature": shap_names,
        "mean_absolute_shap": np.mean(np.abs(shap_values), axis=0),
    }).sort_values("mean_absolute_shap", ascending=False).head(5)
    global_shap.insert(0, "rank", range(1, len(global_shap) + 1))
    local_rows = []
    local_sentences = []
    for label, row_idx in zip(local_labels, local_indices):
        error = float(additivity_errors[row_idx])
        assert error <= 1e-4, f"SHAP raw-margin additivity failed for {label}: {error}"
        top_features = np.argsort(np.abs(shap_values[row_idx]))[::-1][:3]
        terms = []
        for feature_idx in top_features:
            contribution = float(shap_values[row_idx, feature_idx])
            direction = "raises" if contribution > 0 else "lowers" if contribution < 0 else "does not change"
            local_rows.append({
                "risk_band": label,
                "order_id": str(test.iloc[row_idx]["order_id"]),
                "predicted_risk": float(shap_probability[row_idx]),
                "base_log_odds": base_value,
                "feature": shap_names[feature_idx],
                "contribution_log_odds": contribution,
                "direction": direction,
                "raw_margin": float(raw_margin[row_idx]),
                "additivity_abs_error": error,
            })
            terms.append(f"{shap_names[feature_idx]} {contribution:+.4f} log-odds")
        local_sentences.append(
            f"For the {label} order {test.iloc[row_idx]['order_id']}, the XGBoost score is most influenced by "
            f"{'; '.join(terms)}; these are predictive associations for prioritizing review, not causal explanations."
        )
    local_table = pd.DataFrame(local_rows)
    assert len(local_rows) == 9 and max(row["additivity_abs_error"] for row in local_rows) <= 1e-4
    local_sentence_text = "\n".join(local_sentences)

    # Final cancellation pipeline and deterministic reload check.
    joblib.dump(final_pipeline, MODEL_PATH, compress=3)
    model_bytes = MODEL_PATH.stat().st_size
    model_hash = sha256_file(MODEL_PATH)
    threshold_content = lf_text_bytes(THRESHOLD_PATH)
    threshold_bytes = len(threshold_content)
    threshold_hash = hashlib.sha256(threshold_content).hexdigest()
    assert model_bytes < 25 * 1024 * 1024
    reloaded = joblib.load(MODEL_PATH)
    assert reloaded.steps[0][0] == "feature_builder"
    five_loaded_prob = np.asarray(reloaded.predict_proba(test.head(5))[:, 1], dtype=float)
    assert five_loaded_prob.shape == (5,) and np.isfinite(five_loaded_prob).all()
    reloaded_test_probability = np.asarray(reloaded.predict_proba(test)[:, 1], dtype=float)
    reloaded_test_pr_auc = float(average_precision_score(y_test, reloaded_test_probability))
    reload_pr_auc_difference = abs(reloaded_test_pr_auc - cost_test["pr_auc"])
    assert reload_pr_auc_difference < 1e-12, (
        f"Reloaded cancellation PR-AUC {reloaded_test_pr_auc:.12g} differs from report "
        f"{cost_test['pr_auc']:.12g} by {reload_pr_auc_difference:.3g}"
    )
    assert 0.05 <= chosen_threshold <= 0.95
    print(f"Saved/reloaded {selected_name}; full-test PR-AUC={reloaded_test_pr_auc:.8f} (report difference={reload_pr_auc_difference:.3g}); size={model_bytes} bytes; SHAP local max abs error={max(row['additivity_abs_error'] for row in local_rows):.3g}", flush=True)

    leakage_rows = [{"orders.csv column": col, "decision and reason": reason}
                    for col, reason in ETA_EXCLUDED.items()]
    leakage_rows.extend([
        {"orders.csv column": "delivery_time_min", "decision and reason": "Unavailable realized duration at order placement; used only in the deliberately leaky diagnostic."},
        {"orders.csv column": "cancelled", "decision and reason": "Stage 2 target; never an input."},
        {"orders.csv column": "refund_issued", "decision and reason": "Post-outcome; used only in the deliberately leaky diagnostic."},
    ])
    leakage_table = pd.DataFrame(leakage_rows).drop_duplicates(subset=["orders.csv column"], keep="last")
    logistic_table = pd.DataFrame(logistic_results)[[
        "model", "confusion_matrix", "precision", "recall", "f1",
        "manual_precision", "manual_recall", "manual_f1", "pr_auc"
    ]]
    tree_table = pd.DataFrame([
        {"tree": "unrestricted", "train_pr_auc": full_train_pr, "test_pr_auc": full_test_pr,
         "train_minus_test_gap": full_train_pr - full_test_pr, "max_depth": "unrestricted", "min_samples_leaf": 1},
        {"tree": "pruned", "train_pr_auc": pruned_train_pr, "test_pr_auc": pruned_test_pr,
         "train_minus_test_gap": pruned_train_pr - pruned_test_pr, "max_depth": 4, "min_samples_leaf": 40},
    ])

    gap_reduction = (full_train_pr - full_test_pr) - (pruned_train_pr - pruned_test_pr)
    report = f"""# Part B Stage 2 — Cancellation-risk classification

## Framing and imbalance

The positive class is `cancelled = 1`. The preserved Part A split has training counts of {negatives:,} not-cancelled and {positives:,} cancelled orders; test counts are {test_negatives:,} and {test_positives:,}. A `DummyClassifier(strategy='most_frequent')` that never flags a cancellation has test accuracy {dummy_accuracy:.5f}. The no-skill precision-recall AUC equals the positive rate; measured test prevalence and AP are {float(y_test.mean()):.6f} and {no_skill_pr_auc:.6f}. Accuracy is misleading because the majority class dominates and an always-negative model can appear strong while missing every cancellation. ROC-AUC averages ranking performance over false-positive rates that can obscure the low-positive-class precision burden; precision-recall AUC focuses on the positive class and the precision/recall trade-off operations must manage.

The same leak-free features and training-only preprocessing from Stage 1 are used. Five stratified folds (`shuffle=True`, `random_state=42`) were materialized once and reused for all five candidate approaches. Cross-validation model choice uses mean average precision (PR-AUC), not test performance. Numeric values are imputed/scaled and categorical values imputed/one-hot encoded inside each pipeline. Logistic regression uses `drop='first'`; tree estimators retain full one-hot encoding.

### Leakage audit

The deliberately leaky diagnostic Logistic Regression used `refund_issued` and `delivery_time_min` and achieved test ROC-AUC {leaky_auc:.6f}. These post-order outcomes are unavailable when cancellation risk is predicted at order time. The leaky result was not used for selection or valid predictions.

{md_table(leakage_table, 's')}

### Five-approach stratified cross-validation

SMOTE is an `imblearn.pipeline.Pipeline` step after fold-fitted preprocessing. Thus SMOTE runs only on each training fold; validation folds and test rows are never oversampled. XGBoost uses `scale_pos_weight = negatives / positives = {pos_weight:.6f}` from training labels.

{md_table(comparison, '.5f')}

Selected by mean five-fold PR-AUC: **{selected_name}** ({first_mean:.5f}). The runner-up mean is {second_mean:.5f}; the difference is {first_mean-second_mean:.5f}. The selected model's fold standard deviation is {leading_std:.5f}; {'the top two means are a near-tie under the one-standard-deviation rule, but the higher mean remains selected.' if near_tie else 'the top two means differ by at least one selected-model fold standard deviation.'}

### Logistic Regression at the default 0.50 threshold

Precision, recall, and F1 were independently recalculated from confusion-matrix counts and asserted equal to the library values in code.

{md_table(logistic_table, '.5f')}

For five test orders, the predicted class is the thresholded action while the probability is estimated cancellation risk; they are distinct outputs.

{md_table(five_orders, '.5f')}

### Decision tree and pruning

The unrestricted Gini tree's root impurity is {root_gini:.12f}; the hand calculation `1 - sum(p_class**2)` is {manual_gini:.12f}. The absolute difference is {abs(root_gini-manual_gini):.3g}; the <=1e-9 assertion passed.

{md_table(tree_table, '.5f')}

The pruned tree uses `max_depth=4`, `min_samples_leaf=40`. Its text rules (maximum displayed depth 4) are:

    {rules.rstrip().replace(chr(10), chr(10) + '    ')}

The train-to-test PR-AUC gap changes from {full_train_pr-full_test_pr:.5f} (unrestricted) to {pruned_train_pr-pruned_test_pr:.5f} (pruned), a reduction of {gap_reduction:.5f}. This narrower gap indicates less memorization of training rows, though the tree's held-out PR-AUC also changes from {full_test_pr:.5f} to {pruned_test_pr:.5f}; these descriptive tree metrics did not affect model selection.

### Business-cost threshold

False negatives cost INR {FN_COST:.0f}; false positives cost INR {FP_COST:.0f}. The required threshold grid contains {len(thresholds)} values from {thresholds[0]:.2f} to {thresholds[-1]:.2f} by 0.01. Costs were computed from out-of-fold probabilities on training rows only; selected threshold is {chosen_threshold:.2f}, with training OOF cost INR {float(chosen_cost['cost_inr_per_1000']):.2f} per 1,000. It is saved in `models/cancel_threshold.json`.

{md_table(threshold_report, '.5f')}

At the optimized threshold, test operating cost is INR {cost_test['cost_inr_per_1000']:.2f} per 1,000 orders. The threshold was fixed before test evaluation.

### Validation-based probability calibration

The saved serving confidence map is isotonic regression fit only to five-fold out-of-fold probabilities from the training split. Calibration diagnostics are cross-fitted over those out-of-fold scores, so each diagnostic row is calibrated by a map that did not see its label. Raw Brier score is {calibration['raw_brier_score']:.6f}; cross-fitted calibrated Brier score is {calibration['cross_fitted_calibrated_brier_score']:.6f}. Raw expected calibration error is {calibration['raw_expected_calibration_error']:.6f}; cross-fitted calibrated expected calibration error is {calibration['cross_fitted_calibrated_expected_calibration_error']:.6f}. The serialized map and its train-file hash are in `models/cancel_calibration.json`; the test set is not used to fit or select it.

### SHAP tree explanations

Global and local explanations use XGBoost `TreeExplainer` raw log-odds. {'The selected Stage 2 XGBoost pipeline is explained.' if selected_name == xgb_name else 'XGBoost was fitted on training data only for explanation and is not the selected serving model.'} For the three selected test orders, base value plus all contributions was asserted against `predict(output_margin=True)` within 1e-4; maximum local absolute error is {max(row['additivity_abs_error'] for row in local_rows):.8g}.

#### Global top five mean absolute SHAP values
{md_table(global_shap, '.6f')}

#### Three test orders and their top three signed contributions
{md_table(local_table, '.6f')}

{local_sentence_text}

### Saved model and threshold

`models/cancel_pipeline.joblib` contains `build_features` as its first `FunctionTransformer` with the training restaurant-frequency map embedded, the fitted preprocessing, and the selected classifier. Size: {model_bytes:,} bytes ({model_bytes/1024/1024:.3f} MiB); SHA-256 `{model_hash}`. It is below 25 MB; its reloaded full-test PR-AUC is {reloaded_test_pr_auc:.8f}, matching the reported value within {reload_pr_auc_difference:.3g}. Five test probabilities: `{five_loaded_prob.round(6).tolist()}`. The threshold JSON is {threshold_bytes} bytes; SHA-256 `{threshold_hash}`. The calibration map is saved separately with the normalized train-data hash. **Never load a model file from an untrusted source.**

Reproduce after Stage 1 from the repository root with `PYTHONPATH=.` and `python scripts/partB_cancel.py`.
"""
    REPORT_PATH.write_text(report, encoding="utf-8", newline="\n")
    print(f"Wrote {REPORT_PATH.relative_to(ROOT)}; Stage 2 assertions passed.", flush=True)


if __name__ == "__main__":
    with warnings.catch_warnings(record=False):
        warnings.simplefilter("default")
        main()
