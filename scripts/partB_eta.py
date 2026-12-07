"""Train, audit, and save the Part B Stage 1 delivery-time model."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import build_features
from src.calibration import oof_absolute_error_interval_summary
from src.partb_common import (
    CATEGORICAL_FEATURES,
    ETA_EXCLUDED,
    NUMERIC_FEATURES,
    ROOT,
    frequency_counts,
    make_pipeline,
    make_preprocessor,
    read_part_a,
    rmse,
    sha256_file,
    sha256_lf_text_file,
    transform_features,
)


TARGET = "delivery_time_min"
LOG_COLUMNS = [
    "run_id", "model", "data_version", "params_json", "cv_rmse_mean",
    "cv_rmse_std", "val_rmse", "test_rmse", "test_mae", "test_r2", "notes",
]
SEED = 42
MAX_THREADS = 2


def estimator_for(model_name: str, params: dict) -> tuple[object, bool]:
    """Create the declared estimator for a selected configuration."""
    params = dict(params)
    if model_name == "Linear Regression":
        return LinearRegression(), True
    if model_name == "KNN Regressor":
        return KNeighborsRegressor(n_jobs=1, **params), True
    if model_name == "Ridge":
        return Ridge(**params), True
    if model_name == "Lasso":
        return Lasso(max_iter=20_000, **params), True
    if model_name == "ElasticNet":
        return ElasticNet(max_iter=20_000, **params), True
    if model_name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=250,
            max_depth=14,
            min_samples_leaf=10,
            max_features=0.8,
            bootstrap=True,
            oob_score=True,
            n_jobs=MAX_THREADS,
            random_state=SEED,
            **params,
        ), False
    if model_name in {"XGBoost", "XGBoost early stopping"}:
        fixed = {
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "n_jobs": MAX_THREADS,
            "random_state": SEED,
            "verbosity": 0,
        }
        fixed.update(params)
        return XGBRegressor(**fixed), False
    raise ValueError(f"Unknown regression model: {model_name}")


def cv_row(run_id: str, model: str, data_hash: str, params: dict,
           cv_mean: float | None, cv_std: float | None, val_score: float,
           notes: str) -> dict:
    return {
        "run_id": run_id,
        "model": model,
        "data_version": data_hash,
        "params_json": json.dumps(params, sort_keys=True, separators=(",", ":")),
        "cv_rmse_mean": cv_mean,
        "cv_rmse_std": cv_std,
        "val_rmse": val_score,
        "test_rmse": "",
        "test_mae": "",
        "test_r2": "",
        "notes": notes,
    }


def score_cv_results(search, prefix: str, model_label: str, data_hash: str,
                     fit_x: pd.DataFrame, fit_y: pd.Series,
                     val_x: pd.DataFrame, val_y: pd.Series,
                     counts: dict, linear: bool, log_rows: list[dict]) -> list[dict]:
    """Evaluate every searched configuration on the shared ETA validation split."""
    rows = []
    cv_results = search.cv_results_
    for idx, params in enumerate(cv_results["params"]):
        model_params = {key.replace("model__", ""): value for key, value in params.items()}
        estimator, use_linear = estimator_for(model_label, model_params)
        pipe = make_pipeline(estimator, counts, linear=use_linear)
        pipe.fit(fit_x, fit_y)
        val_rmse = rmse(val_y, pipe.predict(val_x))
        row = cv_row(
            f"{prefix}_{idx + 1:02d}", model_label, data_hash, params,
            -float(cv_results["mean_test_score"][idx]),
            float(cv_results["std_test_score"][idx]),
            val_rmse,
            "Candidate from the recorded cross-validation search; fitted on ETA fit rows and scored on the one ETA validation split.",
        )
        log_rows.append(row)
        rows.append({"params": params, "cv_rmse": -float(cv_results["mean_test_score"][idx]),
                     "cv_std": float(cv_results["std_test_score"][idx]), "val_rmse": val_rmse,
                     "run_id": row["run_id"]})
    return rows


def markdown_table(frame: pd.DataFrame, float_format: str = ".4f") -> str:
    if frame.empty:
        return "(No rows.)"
    copy = frame.copy()
    for col in copy.select_dtypes(include=["number"]).columns:
        copy[col] = copy[col].map(lambda x: "" if pd.isna(x) else format(float(x), float_format))
    headers = [str(c) for c in copy.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(str(v) for v in row) + " |" for row in copy.itertuples(index=False, name=None))
    return "\n".join(lines)


def main() -> None:
    np.random.seed(SEED)
    data_dir = ROOT / "data"
    report_path = ROOT / "reports" / "partB_eta_model.md"
    model_dir = ROOT / "models"
    experiment_path = ROOT / "experiments" / "experiment_log.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    experiment_path.parent.mkdir(parents=True, exist_ok=True)

    train, test = read_part_a()
    assert len(train) == 9_568 and len(test) == 2_392, "Unexpected Part A split sizes"
    assert (ROOT / "data" / "train_imputed.csv").exists()
    y = train[TARGET].astype(float)
    y_test = test[TARGET].astype(float)
    counts = frequency_counts(train)
    data_hash = sha256_lf_text_file(data_dir / "train.csv")
    print(f"Part A inputs: train={len(train)} test={len(test)} data_version={data_hash}", flush=True)

    # This exact split is shared by validation reporting, Random Forest
    # comparison, XGBoost early stopping, and the FINAL experiment row.
    fit_x, val_x, fit_y, val_y = train_test_split(
        train, y, test_size=0.2, random_state=SEED
    )
    assert len(fit_x) + len(val_x) == len(train)
    split_cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    log_rows: list[dict] = []
    candidates: list[dict] = []

    # Linear regression and coefficient audit use the leak-free linear pipeline.
    linear = LinearRegression()
    linear_pipe = make_pipeline(linear, counts, linear=True)
    linear_cv = cross_val_score(
        linear_pipe, fit_x, fit_y, cv=split_cv, scoring="neg_root_mean_squared_error", n_jobs=1
    )
    linear_pipe.fit(fit_x, fit_y)
    linear_val = rmse(val_y, linear_pipe.predict(val_x))
    log_rows.append(cv_row("LINEAR", "Linear Regression", data_hash, {},
                           -float(linear_cv.mean()), float(linear_cv.std()), linear_val,
                           "Five-fold CV on ETA fit rows; validation scored on the shared split."))
    candidates.append({"name": "Linear Regression", "params": {}, "linear": True,
                       "val_rmse": linear_val, "cv_mean": -float(linear_cv.mean()),
                       "cv_std": float(linear_cv.std()), "run_id": "LINEAR"})

    # KNN: cache each fold's transformed matrices and evaluate every required odd k.
    # The fold-specific imputer/scaler/encoder only see that fold's training data.
    knn_values = list(range(3, 32, 2))
    knn_fold_scores = {k: [] for k in knn_values}
    knn_validation_scores = {}
    knn_cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (tr_idx, cv_idx) in enumerate(knn_cv.split(train), start=1):
        fold_train = train.iloc[tr_idx]
        fold_valid = train.iloc[cv_idx]
        preprocessor = make_preprocessor(linear=True)
        x_fold = preprocessor.fit_transform(build_features(fold_train, counts))
        x_valid = preprocessor.transform(build_features(fold_valid, counts))
        y_fold = y.iloc[tr_idx].to_numpy(dtype=float)
        y_valid_fold = y.iloc[cv_idx].to_numpy(dtype=float)
        for k in knn_values:
            model = KNeighborsRegressor(n_neighbors=k, n_jobs=1)
            model.fit(x_fold, y_fold)
            knn_fold_scores[k].append(rmse(y_valid_fold, model.predict(x_valid)))
        print(f"KNN CV fold {fold}/5 complete", flush=True)

    knn_rows = []
    for k in knn_values:
        cv_mean = float(np.mean(knn_fold_scores[k]))
        cv_std = float(np.std(knn_fold_scores[k], ddof=1))
        model = KNeighborsRegressor(n_neighbors=k, n_jobs=1)
        pipe = make_pipeline(model, counts, linear=True)
        pipe.fit(fit_x, fit_y)
        val_score = rmse(val_y, pipe.predict(val_x))
        run_id = f"KNN_K{k:02d}"
        log_rows.append(cv_row(run_id, "KNN Regressor", data_hash, {"n_neighbors": k},
                               cv_mean, cv_std, val_score,
                               "Five-fold shuffled CV on the complete Part A training split; one shared ETA validation score."))
        knn_rows.append({"k": k, "mean_cv_rmse": cv_mean, "std_cv_rmse": cv_std})
        knn_validation_scores[k] = {"val_rmse": val_score, "cv_mean": cv_mean,
                                    "cv_std": cv_std, "run_id": run_id}
    knn_table = pd.DataFrame(knn_rows)
    best_k = int(knn_table.loc[knn_table["mean_cv_rmse"].idxmin(), "k"])
    best_knn = knn_validation_scores[best_k]
    candidates.append({"name": "KNN Regressor", "params": {"n_neighbors": best_k},
                       "linear": True, **best_knn})
    print(f"KNN 5-fold CV complete; best k={best_k}", flush=True)

    # Ridge, Lasso, and ElasticNet each use an exhaustive logarithmic alpha grid.
    regularizers = [
        ("Ridge", Ridge(), np.logspace(-3, 4, 9), {}),
        ("Lasso", Lasso(max_iter=20_000), np.logspace(-4, 1, 9), {}),
        ("ElasticNet", ElasticNet(max_iter=20_000, l1_ratio=0.5), np.logspace(-4, 1, 9), {}),
    ]
    regularization_tables: dict[str, pd.DataFrame] = {}
    for model_name, estimator, alphas, fixed in regularizers:
        pipe = make_pipeline(estimator, counts, linear=True)
        search = GridSearchCV(
            pipe,
            {"model__alpha": [float(a) for a in alphas]},
            scoring="neg_root_mean_squared_error",
            cv=KFold(n_splits=5, shuffle=True, random_state=SEED),
            n_jobs=1,
            refit=False,
            return_train_score=False,
        )
        search.fit(fit_x, fit_y)
        grid_rows = score_cv_results(
            search, model_name.upper(), model_name, data_hash,
            fit_x, fit_y, val_x, val_y, counts, True, log_rows,
        )
        best_idx = int(np.argmin([r["cv_rmse"] for r in grid_rows]))
        best = grid_rows[best_idx]
        regularization_tables[model_name] = pd.DataFrame(
            [{"alpha": r["params"]["model__alpha"], "mean_cv_rmse": r["cv_rmse"],
              "std_cv_rmse": r["cv_std"], "eta_validation_rmse": r["val_rmse"]} for r in grid_rows]
        )
        candidates.append({"name": model_name, "params": {"alpha": best["params"]["model__alpha"], **fixed},
                           "linear": True, "val_rmse": best["val_rmse"],
                           "cv_mean": best["cv_rmse"], "cv_std": best["cv_std"],
                           "run_id": best["run_id"]})
        print(f"{model_name} alpha grid complete; selected alpha={best['params']['model__alpha']:.6g}", flush=True)

    # Fit the linear model on the complete training split for coefficients and rank.
    linear_full = make_pipeline(LinearRegression(), counts, linear=True)
    linear_full.fit(train, y)
    linear_pre = linear_full.named_steps["preprocess"]
    design = transform_features(linear_full, train)
    design_dense = design.toarray() if hasattr(design, "toarray") else np.asarray(design)
    design_rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(design_dense)), design_dense])))
    expected_rank = int(design_dense.shape[1] + 1)
    assert design_rank == expected_rank, f"Linear design is rank-deficient ({design_rank} != {expected_rank})"
    print(f"Linear design matrix rank={design_rank}; columns plus intercept={expected_rank}", flush=True)

    feature_names = list(linear_pre.get_feature_names_out())
    coefficients = linear_full.named_steps["model"].coef_.ravel()
    top_coef_idx = np.argsort(np.abs(coefficients))[::-1][:3]
    encoder = linear_pre.named_transformers_["categorical"].named_steps["onehot"]
    baseline_by_column = {}
    for column, categories, drop_index in zip(CATEGORICAL_FEATURES, encoder.categories_, encoder.drop_idx_):
        if drop_index is not None:
            baseline_by_column[column] = str(categories[int(drop_index)])
    coefficient_rows = []
    for idx in top_coef_idx:
        name = feature_names[idx]
        meaning = "Per one standardized unit; coefficient is in delivery-time minutes."
        for column in CATEGORICAL_FEATURES:
            prefix = f"categorical__{column}_"
            if name.startswith(prefix):
                category = name[len(prefix):]
                meaning = f"{category} versus the {baseline_by_column[column]} baseline; difference in minutes."
                break
        coefficient_rows.append({"feature": name, "coefficient_min": float(coefficients[idx]), "interpretation": meaning})

    # Random Forest uses the same ETA fit/validation split. Test R2 is omitted;
    # the task permits it as a reporting figure but does not require it.
    rf_pipe = make_pipeline(RandomForestRegressor(
        n_estimators=250, max_depth=14, min_samples_leaf=10, max_features=0.8,
        bootstrap=True, oob_score=True, n_jobs=MAX_THREADS, random_state=SEED,
    ), counts, linear=False)
    rf_pipe.fit(fit_x, fit_y)
    rf_val = rmse(val_y, rf_pipe.predict(val_x))
    rf_model = rf_pipe.named_steps["model"]
    rf_oob_r2 = float(rf_model.oob_score_)
    rf_val_r2 = float(r2_score(val_y, rf_pipe.predict(val_x)))
    rf_feature_names = list(rf_pipe.named_steps["preprocess"].get_feature_names_out())
    rf_impurity = pd.DataFrame({"feature": rf_feature_names, "importance": rf_model.feature_importances_})
    rf_impurity = rf_impurity.sort_values("importance", ascending=False).head(5)
    rf_X_val = transform_features(rf_pipe, val_x)
    perm = permutation_importance(
        rf_model, rf_X_val, val_y, scoring="neg_root_mean_squared_error",
        n_repeats=5, random_state=SEED, n_jobs=1,
    )
    rf_permutation = pd.DataFrame({"feature": rf_feature_names,
                                   "importance": perm.importances_mean,
                                   "std": perm.importances_std})
    rf_permutation = rf_permutation.sort_values("importance", ascending=False).head(5)
    rf_cv = cross_val_score(
        rf_pipe, fit_x, fit_y,
        cv=KFold(n_splits=3, shuffle=True, random_state=SEED),
        scoring="neg_root_mean_squared_error", n_jobs=1,
    )
    log_rows.append(cv_row("RANDOM_FOREST", "Random Forest", data_hash,
                           {"n_estimators": 250, "max_depth": 14, "min_samples_leaf": 10,
                            "max_features": 0.8, "oob_score": True},
                           -float(rf_cv.mean()), float(rf_cv.std()), rf_val,
                           "Three-fold CV on ETA fit rows; OOB and shared ETA validation reported."))
    candidates.append({"name": "Random Forest", "params": {"n_estimators": 250, "max_depth": 14,
                        "min_samples_leaf": 10, "max_features": 0.8}, "linear": False,
                        "val_rmse": rf_val, "cv_mean": -float(rf_cv.mean()),
                        "cv_std": float(rf_cv.std()), "run_id": "RANDOM_FOREST"})
    print(f"Random Forest fit complete; OOB R2={rf_oob_r2:.4f}, validation R2={rf_val_r2:.4f}", flush=True)

    # Required dedicated early-stopping fit, on exactly the same ETA validation split.
    from sklearn.preprocessing import FunctionTransformer
    early_feature_step = FunctionTransformer(build_features, kw_args={"freq_counts": counts}, validate=False)
    early_preprocessor = make_preprocessor(linear=False)
    early_fit = early_feature_step.transform(fit_x)
    early_val = early_feature_step.transform(val_x)
    early_X_fit = early_preprocessor.fit_transform(early_fit)
    early_X_val = early_preprocessor.transform(early_val)
    early_model = XGBRegressor(
        objective="reg:squarederror", tree_method="hist", n_estimators=1200,
        learning_rate=0.04, max_depth=4, min_child_weight=5, subsample=0.9,
        colsample_bytree=0.9, reg_lambda=2.0, n_jobs=MAX_THREADS,
        random_state=SEED, eval_metric="rmse", early_stopping_rounds=50, verbosity=0,
    )
    early_model.fit(early_X_fit, fit_y, eval_set=[(early_X_val, val_y)], verbose=False)
    early_best_iteration = int(early_model.best_iteration)
    early_val_rmse = rmse(val_y, early_model.predict(early_X_val))
    early_pipe = make_pipeline(early_model, counts, linear=False)
    early_pipe.steps[1] = ("preprocess", early_preprocessor)
    log_rows.append(cv_row("XGB_EARLY_STOP", "XGBoost early stopping", data_hash,
                           {"n_estimators": 1200, "best_iteration": early_best_iteration,
                            "learning_rate": 0.04, "max_depth": 4, "min_child_weight": 5,
                            "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 2.0},
                           None, None, early_val_rmse,
                           "Dedicated shared-split early-stopping fit; early_stopping_rounds is not used in CV."))
    candidates.append({"name": "XGBoost early stopping", "params": {
                            "n_estimators": early_best_iteration + 1, "learning_rate": 0.04,
                            "max_depth": 4, "min_child_weight": 5, "subsample": 0.9,
                            "colsample_bytree": 0.9, "reg_lambda": 2.0},
                        "linear": False, "val_rmse": early_val_rmse,
                        "cv_mean": None, "cv_std": None, "run_id": "XGB_EARLY_STOP"})
    print(f"XGBoost early stopping complete; best_iteration={early_best_iteration}", flush=True)

    # Required exhaustive grid search (Ridge above) and at-least-20 randomized
    # configurations (XGBoost here); the CV estimator has no early stopping.
    xgb_distributions = {
        "model__n_estimators": [120, 180, 240, 300, 360],
        "model__max_depth": [2, 3, 4],
        "model__learning_rate": [0.03, 0.05, 0.08],
        "model__subsample": [0.75, 0.9, 1.0],
        "model__colsample_bytree": [0.75, 0.9, 1.0],
        "model__min_child_weight": [2, 5, 10],
        "model__reg_lambda": [0.5, 2.0, 5.0],
    }
    random_pipe = make_pipeline(
        XGBRegressor(objective="reg:squarederror", tree_method="hist", n_jobs=MAX_THREADS,
                     random_state=SEED, verbosity=0), counts, linear=False,
    )
    random_search = RandomizedSearchCV(
        random_pipe, xgb_distributions, n_iter=20, scoring="neg_root_mean_squared_error",
        cv=KFold(n_splits=3, shuffle=True, random_state=SEED),
        random_state=SEED, n_jobs=1, refit=False, return_train_score=False,
    )
    random_search.fit(fit_x, fit_y)
    random_rows = score_cv_results(
        random_search, "XGB_RANDOM", "XGBoost", data_hash,
        fit_x, fit_y, val_x, val_y, counts, False, log_rows,
    )
    random_best_idx = int(np.argmin([r["cv_rmse"] for r in random_rows]))
    random_best = random_rows[random_best_idx]
    random_best_params = {key.replace("model__", ""): value
                          for key, value in random_best["params"].items()}
    candidates.append({"name": "XGBoost randomized-search winner", "params": random_best_params,
                       "linear": False, "val_rmse": random_best["val_rmse"],
                       "cv_mean": random_best["cv_rmse"], "cv_std": random_best["cv_std"],
                       "run_id": random_best["run_id"]})
    print(f"XGBoost randomized search complete; configurations={len(random_rows)}", flush=True)

    candidate_table = pd.DataFrame([
        {"model": c["name"], "run_id": c["run_id"], "cv_rmse_mean": c["cv_mean"],
         "eta_validation_rmse": c["val_rmse"], "params": json.dumps(c["params"], sort_keys=True)}
        for c in candidates
    ]).sort_values("eta_validation_rmse", ascending=True)
    selected = candidate_table.iloc[0]
    selected_candidate = next(c for c in candidates if c["run_id"] == selected["run_id"])
    final_name = str(selected_candidate["name"])
    final_params = dict(selected_candidate["params"])
    estimator_name = "XGBoost" if final_name == "XGBoost randomized-search winner" else final_name
    final_estimator, final_linear = estimator_for(estimator_name, final_params)
    final_pipe = make_pipeline(final_estimator, counts, linear=final_linear)
    final_pipe.fit(train, y)
    final_test_predictions = np.asarray(final_pipe.predict(test), dtype=float)
    final_test_rmse = rmse(y_test, final_test_predictions)
    final_test_mae = float(mean_absolute_error(y_test, final_test_predictions))
    final_test_r2 = float(r2_score(y_test, final_test_predictions))
    baseline_mean = float(y.mean())
    baseline_test_rmse = rmse(y_test, np.full(len(test), baseline_mean))
    improvement = 100.0 * (baseline_test_rmse - final_test_rmse) / baseline_test_rmse
    final_val_rmse = float(selected_candidate["val_rmse"])

    # Only the FINAL row receives test metrics; baseline and RF figures stay in
    # the report, as specified by the brief.
    log_rows.append({
        "run_id": "FINAL", "model": final_name, "data_version": data_hash,
        "params_json": json.dumps(final_params, sort_keys=True, separators=(",", ":")),
        "cv_rmse_mean": selected_candidate["cv_mean"],
        "cv_rmse_std": selected_candidate["cv_std"], "val_rmse": final_val_rmse,
        "test_rmse": final_test_rmse, "test_mae": final_test_mae, "test_r2": final_test_r2,
        "notes": "Selected using the shared ETA validation split; val_rmse is from the 80% fit before final refit on all Part A training rows.",
    })
    log_frame = pd.DataFrame(log_rows, columns=LOG_COLUMNS)
    assert len(log_frame) >= 12
    assert log_frame["data_version"].nunique() == 1 and log_frame["data_version"].iloc[0] == data_hash
    ordinary = log_frame[log_frame["run_id"] != "FINAL"]
    for metric in ["test_rmse", "test_mae", "test_r2"]:
        assert ordinary[metric].map(
            lambda value: value is None or value == "" or pd.isna(value)
        ).all(), f"Non-FINAL test metric found in {metric}"
    assert (log_frame["run_id"] == "FINAL").sum() == 1
    log_frame.to_csv(experiment_path, index=False)

    # Residual analysis on held-out test orders; distance cut points come from
    # training distances only, and missing distances remain their own segment.
    residual = y_test.to_numpy(dtype=float) - final_test_predictions
    test_eval = test.copy()
    test_eval["residual"] = residual
    city_rows = []
    for city, group in test_eval.groupby("city", sort=False):
        city_rows.append({"city": city, "orders": len(group), "rmse_min": rmse(group[TARGET], group[TARGET] - group["residual"]),
                          "residual_sd_min": float(group["residual"].std(ddof=1))})
    city_errors = pd.DataFrame(city_rows).sort_values("rmse_min", ascending=False)
    distance_train = train["distance_km"].dropna().astype(float)
    distance_q1, distance_q2 = [float(x) for x in distance_train.quantile([1/3, 2/3]).tolist()]
    test_eval["distance_segment"] = pd.cut(
        test_eval["distance_km"],
        bins=[-np.inf, distance_q1, distance_q2, np.inf],
        labels=["short", "medium", "long"],
        include_lowest=True,
    ).astype("string")
    distance_rows = []
    for label in ["short", "medium", "long"]:
        group = test_eval.loc[test_eval["distance_segment"] == label]
        distance_rows.append({"segment": label, "orders": len(group),
                              "rmse_min": rmse(group[TARGET], group[TARGET] - group["residual"]),
                              "residual_sd_min": float(group["residual"].std(ddof=1))})
    missing_distance = test_eval.loc[test_eval["distance_km"].isna()]
    missing_distance_row = {"segment": "distance missing", "orders": len(missing_distance),
                            "rmse_min": rmse(missing_distance[TARGET], missing_distance[TARGET] - missing_distance["residual"]),
                            "residual_sd_min": float(missing_distance["residual"].std(ddof=1))}
    distance_rows.append(missing_distance_row)
    distance_errors = pd.DataFrame(distance_rows)
    assert int(distance_errors["orders"].sum()) == len(test)
    short_sd = float(distance_errors.loc[distance_errors.segment == "short", "residual_sd_min"].iloc[0])
    medium_sd = float(distance_errors.loc[distance_errors.segment == "medium", "residual_sd_min"].iloc[0])
    long_sd = float(distance_errors.loc[distance_errors.segment == "long", "residual_sd_min"].iloc[0])
    if short_sd <= medium_sd <= long_sd:
        distance_spread_text = "Residual spread widens monotonically from short to medium to long distance."
    elif long_sd > short_sd:
        distance_spread_text = "Residual spread is larger for long than short distance but is not monotonic across all three bands."
    else:
        distance_spread_text = "Residual spread does not increase from short to long distance in these bands."

    # Lasso's exact zero coefficients are reported from its CV-selected alpha.
    lasso_choice = next(c for c in candidates if c["name"] == "Lasso")
    lasso_pipe = make_pipeline(Lasso(alpha=lasso_choice["params"]["alpha"], max_iter=20_000), counts, linear=True)
    lasso_pipe.fit(fit_x, fit_y)
    lasso_names = lasso_pipe.named_steps["preprocess"].get_feature_names_out()
    lasso_coef = lasso_pipe.named_steps["model"].coef_.ravel()
    zero_features = [str(name) for name, coef in zip(lasso_names, lasso_coef) if coef == 0.0]
    selected_regularizers = {
        name: next(candidate for candidate in candidates if candidate["name"] == name)
        for name in ["Ridge", "Lasso", "ElasticNet"]
    }

    artifact_path = model_dir / "eta_pipeline.joblib"
    joblib.dump(final_pipe, artifact_path, compress=3)
    artifact_size = artifact_path.stat().st_size
    artifact_hash = sha256_file(artifact_path)
    assert artifact_size < 25 * 1024 * 1024
    loaded_pipe = joblib.load(artifact_path)
    reloaded_test_predictions = np.asarray(loaded_pipe.predict(test), dtype=float)
    reloaded_test_rmse = rmse(y_test, reloaded_test_predictions)
    reload_rmse_difference = abs(reloaded_test_rmse - final_test_rmse)
    assert reload_rmse_difference < 1e-6, (
        f"Reloaded ETA test RMSE {reloaded_test_rmse:.12g} differs from FINAL metric "
        f"{final_test_rmse:.12g} by {reload_rmse_difference:.3g}"
    )
    five_predictions = np.asarray(loaded_pipe.predict(test.head(5)), dtype=float)
    assert five_predictions.shape == (5,) and np.isfinite(five_predictions).all()

    # Estimate ETA uncertainty from training-only, fold-held-out residuals.
    # Restaurant-frequency features are recomputed inside each calibration fold.
    calibration_errors = np.empty(len(train), dtype=float)
    for fold_train_idx, fold_validation_idx in split_cv.split(train, y):
        fold_train = train.iloc[fold_train_idx]
        fold_validation = train.iloc[fold_validation_idx]
        fold_pipe = clone(final_pipe)
        fold_pipe.set_params(feature_builder__kw_args={"freq_counts": frequency_counts(fold_train)})
        fold_pipe.fit(fold_train, y.iloc[fold_train_idx])
        calibration_errors[fold_validation_idx] = np.abs(
            y.iloc[fold_validation_idx].to_numpy(dtype=float)
            - np.asarray(fold_pipe.predict(fold_validation), dtype=float)
        )
    eta_calibration = oof_absolute_error_interval_summary(calibration_errors, coverage=0.90)
    eta_calibration["train_data_sha256"] = data_hash
    (model_dir / "eta_calibration.json").write_text(
        json.dumps(eta_calibration, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"ETA nominal 90% OOF empirical interval: +/-{eta_calibration['interval_half_width_minutes']:.4f} minutes; "
        f"observed OOF coverage={eta_calibration['observed_oof_coverage']:.4f} across {len(calibration_errors)} rows.",
        flush=True,
    )
    print(f"Selected {final_name}; test RMSE={final_test_rmse:.4f}, baseline={baseline_test_rmse:.4f}, improvement={improvement:.2f}%", flush=True)
    print(f"Saved/reloaded ETA pipeline; test RMSE={reloaded_test_rmse:.8f} (FINAL difference={reload_rmse_difference:.3g}); bytes={artifact_size} sha256={artifact_hash}; five predictions={five_predictions.round(3).tolist()}", flush=True)

    rank_text = f"{design_rank} = {expected_rank}"
    coefficient_table = pd.DataFrame(coefficient_rows)
    rf_impurity_report = rf_impurity.rename(columns={"importance": "mean_decrease_impurity"})
    rf_impurity_report.insert(0, "rank", range(1, len(rf_impurity_report) + 1))
    rf_perm_report = rf_permutation.rename(columns={"importance": "permutation_rmse_increase"})
    rf_perm_report.insert(0, "rank", range(1, len(rf_perm_report) + 1))

    leakage_table = pd.DataFrame(
        [{"orders.csv column": key, "feature decision and reason": value} for key, value in ETA_EXCLUDED.items()]
        + [{"orders.csv column": col, "feature decision and reason": "Kept as a prediction-time feature (with standard training-fitted preprocessing)."}
           for col in ["city", "items", "order_value_inr", "distance_km", "weather", "payment_mode", "promo_used"]]
    )
    report = f"""# Part B Stage 1 — Delivery-time regression

## Framing and data protocol

The business goal is to show a customer a delivery-time estimate they can trust. This is a regression task with `delivery_time_min` as the target and RMSE in minutes as the success metric. The model baseline predicts the Part A training mean ({baseline_mean:.4f} minutes) for every order; its test RMSE is {baseline_test_rmse:.4f} minutes. The required final-model improvement threshold is 30%; the selected model's measured improvement is {improvement:.2f}% (**{'met' if improvement >= 30.0 else 'not met'}**). Test results were computed after selection and did not influence tuning or model choice.

The source is the existing Part A split (`train.csv`: {len(train):,}; `test.csv`: {len(test):,}); no source data were regenerated. The fixed ETA validation split is `train_test_split(train, test_size=0.2, random_state=42)`: fit rows {len(fit_x):,}, validation rows {len(val_x):,}. It is reused for every validation RMSE, the Random Forest comparison, XGBoost early stopping, and the selected configuration's `FINAL` log row. Restaurant frequencies are `{len(counts)}` training-order counts computed once from all of `train.csv`; they use no target and are embedded as the first `FunctionTransformer` step in each saved pipeline. Imputation, scaling and category vocabulary are fit on model-training rows only.

### Leakage register

{markdown_table(leakage_table, 's')}

### Feature design and linear rank check

`src/features.py:build_features(df, freq_counts)` joins `restaurants.csv` by `restaurant_id`, creates `hour`, the inclusive 19–21 peak flag, `hour_sin`, `hour_cos`, the training-only restaurant-frequency encoding (unseen IDs map to 0), `distance_x_rain`, `items_x_distance`, `distance_band`, and `item_count_band`. Feature engineering preserves row order, length, and index. The model uses numeric median imputation plus standard scaling and categorical most-frequent imputation plus one-hot encoding (`handle_unknown="ignore"`). Linear-family models use `drop="first"`; tree models retain full one-hot encoding.

The fitted linear design matrix has shape {design_dense.shape}; with an intercept, the matrix rank is {rank_text}. The required full-column-rank assertion passed.

### Linear regression coefficients

Numeric coefficients are minutes per one standardized feature unit; a one-hot coefficient is the difference in minutes from its named baseline.

{markdown_table(coefficient_table, '.5f')}

### KNN 5-fold cross-validation

Every odd `k` from 3 through 31 was evaluated on the Part A training split using shuffled 5-fold CV (`random_state=42`). The chosen `k` by mean CV RMSE is {best_k}; validation results are also recorded in `experiments/experiment_log.csv`.

{markdown_table(knn_table, '.5f')}

### Regularisation grids

Ridge, Lasso, and ElasticNet were each evaluated by exhaustive 5-fold CV over the listed logarithmic alpha grid on the ETA fit rows. ElasticNet uses `l1_ratio=0.5`. Selected penalties by CV: Ridge alpha {selected_regularizers['Ridge']['params']['alpha']:.6g} (mean CV RMSE {selected_regularizers['Ridge']['cv_mean']:.5f}); Lasso alpha {selected_regularizers['Lasso']['params']['alpha']:.6g} (mean CV RMSE {selected_regularizers['Lasso']['cv_mean']:.5f}); ElasticNet alpha {selected_regularizers['ElasticNet']['params']['alpha']:.6g} (mean CV RMSE {selected_regularizers['ElasticNet']['cv_mean']:.5f}).

#### Ridge
{markdown_table(regularization_tables['Ridge'], '.5f')}

#### Lasso
{markdown_table(regularization_tables['Lasso'], '.5f')}

#### ElasticNet
{markdown_table(regularization_tables['ElasticNet'], '.5f')}

At the selected Lasso alpha ({lasso_choice['params']['alpha']:.6g}), {len(zero_features)} coefficients are exactly zero: {', '.join(f'`{name}`' for name in zero_features) if zero_features else 'none'}. L1 regularisation can set coefficients exactly to zero through its absolute-value penalty; Ridge's squared penalty shrinks coefficients continuously but generally does not make them exactly zero.

### Random Forest and XGBoost

The Random Forest was fit on the 80% ETA fit partition with bootstrap/OOB scoring. OOB R² was {rf_oob_r2:.5f}; shared validation R² was {rf_val_r2:.5f}, with validation RMSE {rf_val:.4f} minutes. Its test R² is omitted because it is optional and the test set is reserved for final reporting. Impurity importance favors features that provide many/high-cardinality split opportunities; permutation importance measures held-out error increase when a feature is shuffled, so correlated features and split bias can make the rankings differ.

#### Random Forest impurity-based top five
{markdown_table(rf_impurity_report, '.6f')}

#### Random Forest permutation-importance top five (validation rows)
{markdown_table(rf_perm_report, '.6f')}

A dedicated XGBoost regressor used early stopping on the same ETA validation split. It selected best iteration {early_best_iteration} (0-based) and validation RMSE {early_val_rmse:.4f} minutes. `early_stopping_rounds` was not set on any cross-validated estimator.

### Tuning and experiment tracking

An exhaustive Ridge grid search evaluated {len(regularization_tables['Ridge'])} alpha values. An XGBoost `RandomizedSearchCV` evaluated exactly {len(random_rows)} sampled configurations with a fixed seed and 3-fold shuffled CV; its CV estimator did not enable early stopping. The experiment log contains {len(log_frame)} actual evaluations. SHA-256 `data_version` is `{data_hash}` in every row; every non-`FINAL` row has empty test metrics, and exactly one `FINAL` row records the selected model's test RMSE, MAE, and R². `FINAL.val_rmse` ({final_val_rmse:.4f}) is from the selected configuration trained on the ETA fit rows before refitting on all training rows.

Selected by the shared validation split: **{final_name}**, parameters `{json.dumps(final_params, sort_keys=True)}`. Validation RMSE: {final_val_rmse:.4f} minutes. Final test RMSE: {final_test_rmse:.4f} minutes; MAE: {final_test_mae:.4f}; R²: {final_test_r2:.5f}.

### Held-out residual and segment analysis

Residual is actual minus predicted. Test residual mean: {float(np.mean(residual)):.4f} minutes; sample standard deviation: {float(np.std(residual, ddof=1)):.4f} minutes. RMSE is a typical absolute ETA error magnitude; here it is approximately **{final_test_rmse:.1f} minutes** on held-out orders.

#### RMSE by city
{markdown_table(city_errors, '.4f')}

#### RMSE by distance segment

The two distance cut points are training-set non-missing tertiles: {distance_q1:.4f} km and {distance_q2:.4f} km. Missing distances form their own row and are not discarded.

{markdown_table(distance_errors, '.4f')}

{distance_spread_text} The residual standard deviations are short {short_sd:.4f}, medium {medium_sd:.4f}, and long {long_sd:.4f} minutes. The observed segment with the largest RMSE is **{max(
    [(str(row.city), float(row.rmse_min)) for row in city_errors.itertuples()] +
    [(str(row.segment), float(row.rmse_min)) for row in distance_errors.itertuples()], key=lambda pair: pair[1]
)[0]}**. ETA presentation should communicate the measured minute-scale uncertainty and give wider ranges to the least reliable segment rather than promise minute-level precision.

### Validation-based prediction interval

The nominal 90% interval uses the empirical quantile of absolute residuals from five-fold out-of-fold predictions on `train.csv`; each fold recomputes its restaurant-frequency map from that fold's training rows. The half-width is {eta_calibration['interval_half_width_minutes']:.4f} minutes, with {eta_calibration['observed_oof_coverage']:.4%} observed coverage on the same out-of-fold rows ({eta_calibration['calibration_rows']:,} rows). This cross-validation estimate is not a formal split-conformal guarantee and the held-out test set is not used to fit it.

### Saved artifact and reproducibility

Saved and reloaded `models/eta_pipeline.joblib` ({artifact_size:,} bytes, {artifact_size/1024/1024:.3f} MiB; SHA-256 `{artifact_hash}`). Its full-test RMSE is {reloaded_test_rmse:.8f}, within {reload_rmse_difference:.3g} of the FINAL row. It also predicted five rows of `data/test.csv`: `{five_predictions.round(3).tolist()}`. The artifact is below 25 MB. **Never load a model file from an untrusted source.**

Run from the repository root with `PYTHONPATH=.` and `python scripts/partB_eta.py` after installing the pinned `requirements.txt` packages.
"""
    report_path.write_text(report, encoding="utf-8", newline="\n")
    print(f"Wrote {report_path.relative_to(ROOT)} and {experiment_path.relative_to(ROOT)}; ETA Stage 1 complete.", flush=True)


if __name__ == "__main__":
    with warnings.catch_warnings(record=False):
        warnings.simplefilter("default")
        main()
