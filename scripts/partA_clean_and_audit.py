"""Run the complete Part A cleaning, audit, split, and statistical analysis."""

from __future__ import annotations

import os
import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from src.cleaning import clean_orders, flag_outliers, impute_train_test
from src.partA_reporting import (
    CITY_ORDER, WEATHER_ORDER, build_report, hypothesis_tests,
    missing_cells, quality_counts, summarize_generated_data,
)

ROOT = Path(__file__).resolve().parents[1]
START = pd.Timestamp("2026-01-01 00:00")
END = pd.Timestamp("2026-04-30 23:59")


def write_csv(frame: pd.DataFrame, path: str | Path) -> None:
    """Write split CSVs with stable UTF-8/LF bytes on every operating system."""
    with open(path, "w", encoding="utf-8", newline="") as output:
        frame.to_csv(output, index=False, lineterminator="\n")


def reconcile_generated_orders() -> dict | None:
    """Compare current generated rows to the Git baseline and save cell-level evidence."""
    ref = os.getenv("ZOI_RECONCILIATION_BASE_REF", "HEAD")
    try:
        revision = subprocess.run(["git", "rev-parse", ref], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        baseline_bytes = subprocess.run(["git", "show", f"{ref}:data/orders.csv"], cwd=ROOT, capture_output=True, check=True).stdout
    except Exception:
        return None
    current_path = ROOT / "data" / "orders.csv"
    generated_names = (
        "orders.csv", "restaurants.csv", "customers.csv", "anomaly_truth.csv",
        "interactions.csv", "tickets.csv", "help_center.json", "golden_set.json",
    )
    # `orders.csv` deliberately contains duplicate order rows. Keep row order and
    # duplicate IDs intact; indexing by order_id makes pandas `.at` return a
    # Series for duplicates and breaks a faithful cell-by-cell comparison.
    baseline = pd.read_csv(io.BytesIO(baseline_bytes), dtype=str, keep_default_na=False)
    current = pd.read_csv(current_path, dtype=str, keep_default_na=False)
    if len(baseline) != len(current) or list(baseline.columns) != list(current.columns):
        raise AssertionError("Committed and regenerated order rows/schema differ; inspect data before proceeding")
    if not baseline["order_id"].equals(current["order_id"]):
        raise AssertionError("Committed and regenerated order IDs or row order differ; inspect data before proceeding")
    differences = []
    by_column = {}
    for column in baseline.columns:
        changed = baseline[column].ne(current[column])
        by_column[column] = int(changed.sum())
        for row_position in np.flatnonzero(changed.to_numpy()):
            differences.append({"row_position": int(row_position),
                                "order_id": baseline.iloc[row_position]["order_id"],
                                "column": column,
                                "committed_value": baseline.iloc[row_position][column],
                                "regenerated_value": current.iloc[row_position][column]})
    payload = {
        "baseline_revision": revision,
        "baseline_orders_sha256": hashlib.sha256(baseline_bytes).hexdigest(),
        "regenerated_orders_sha256": hashlib.sha256(current_path.read_bytes()).hexdigest(),
        "byte_identical": baseline_bytes == current_path.read_bytes(),
        "order_rows": len(current),
        "changed_cell_count": len(differences),
        "cell_values_identical": not differences,
        "changed_columns": [column for column, count in by_column.items() if count],
        "changed_cell_counts_by_column": {column: count for column, count in by_column.items() if count},
        "generated_source_file_sha256": {
            name: hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest()
            for name in generated_names
        },
        "differences": differences,
    }
    report_dir = ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "partA_generator_reconciliation.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    table = ["| Order ID | Column | Committed value | Regenerated value |", "|---:|---|---:|---:|"]
    table.extend(f"| {row['order_id']} | {row['column']} | {row['committed_value']} | {row['regenerated_value']} |" for row in differences)
    markdown = ["# Generator-to-dataset reconciliation", "",
        f"Compared the deterministic output with Git revision `{revision}`. Row-order ID/schema equality: **passed**. Cell values identical: **{payload['cell_values_identical']}**; bytes identical: **{payload['byte_identical']}**. Changed cells: **{len(differences)}** in **{', '.join(payload['changed_columns']) or 'none'}**.",
        "", f"Committed SHA-256: `{payload['baseline_orders_sha256']}`; regenerated SHA-256: `{payload['regenerated_orders_sha256']}`.",
        "", "Cell comparisons use parsed data values; byte hashes verify exact file reproducibility, including line endings.", ""]
    if differences:
        markdown.extend(["## Changed cells", "", *table, ""])
    else:
        markdown.extend(["## Changed cells", "", "No cell differences were observed.", ""])
    (report_dir / "partA_generator_reconciliation.md").write_text("\n".join(markdown), encoding="utf-8", newline="\n")
    return payload


def stratified_split(
    frame: pd.DataFrame, target: str = "cancelled", test_fraction: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make a deterministic, approximately proportional stratified split."""
    labels = frame[target].to_numpy()
    classes, class_counts = np.unique(labels, return_counts=True)
    assert set(classes.tolist()) == {0, 1}, "cancelled must contain both binary classes"
    n_test = int(round(len(frame) * test_fraction))
    exact = class_counts * (n_test / len(frame))
    class_test_counts = np.floor(exact).astype(int)
    remainder = n_test - int(class_test_counts.sum())
    rng = np.random.RandomState(random_state)
    if remainder:
        tie_break = rng.random_sample(len(classes))
        order = np.lexsort((tie_break, -(exact - class_test_counts)))
        class_test_counts[order[:remainder]] += 1
    test_ids: list[int] = []
    for label, count in zip(classes, class_test_counts):
        members = np.flatnonzero(labels == label)
        test_ids.extend(int(index) for index in rng.choice(members, size=int(count), replace=False))
    test_ids = np.asarray(test_ids, dtype=int)
    rng.shuffle(test_ids)
    test_mask = np.zeros(len(frame), dtype=bool)
    test_mask[test_ids] = True
    train_ids = np.flatnonzero(~test_mask)
    rng.shuffle(train_ids)
    return frame.iloc[train_ids].reset_index(drop=True), frame.iloc[test_ids].reset_index(drop=True)


def main() -> None:
    os.chdir(ROOT)
    data_dir = ROOT / "data"
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    dataset_rows, generated = summarize_generated_data(data_dir)
    print("Generated dataset dimensions and columns:")
    for name, dimensions, columns in dataset_rows:
        print(f"  {name}: {dimensions}; {columns}")

    # Keep literal NA as text until cleaning step 2 while recognizing blank cells.
    raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    cleaned = clean_orders(raw)
    cleaning_log = list(cleaned.attrs["cleaning_log"])

    assert not cleaned.duplicated().any(), "Duplicate rows remain after cleaning"
    assert set(cleaned["city"].dropna().unique()) == set(CITY_ORDER), "Unexpected city values"
    assert cleaned["items"].ge(1).all(), "Items must be at least one"
    assert cleaned["distance_km"].dropna().gt(0).all(), "Observed distances must be positive"
    assert cleaned["order_ts"].notna().all(), "Unparsed timestamps remain"
    assert cleaned["order_ts"].between(START, END, inclusive="both").all(), "Timestamp outside allowed window"
    assert pd.api.types.is_numeric_dtype(cleaned["order_value_inr"]), "Order values must be numeric"
    print(f"Cleaning row count: raw={len(raw):,}; cleaned={len(cleaned):,}.")
    for entry in cleaning_log:
        print(f"  {entry['stage']}: rows={entry['rows']:,}; missing_cells={entry['missing_cells']:,}.")

    # Split before any training statistics, outlier fences, or imputation.
    train, test = stratified_split(cleaned, random_state=42)
    assert len(train) + len(test) == len(cleaned)
    assert len(test) == int(round(0.2 * len(cleaned)))
    assert set(train["cancelled"].unique()) == {0, 1} and set(test["cancelled"].unique()) == {0, 1}
    train_share, test_share = float(train.cancelled.mean()), float(test.cancelled.mean())
    assert abs(train_share - test_share) <= 1.0 / len(test), "Split is not sufficiently stratified"

    train_before_flags, test_before_flags = train.copy(), test.copy()
    train, test = flag_outliers(train, test)
    fences = dict(train.attrs["outlier_fences"])
    assert len(train) == len(train_before_flags) and len(test) == len(test_before_flags)
    expected_train_flags = (train_before_flags.order_value_inr.lt(fences["lower_fence"]) | train_before_flags.order_value_inr.gt(fences["upper_fence"]))
    expected_test_flags = (test_before_flags.order_value_inr.lt(fences["lower_fence"]) | test_before_flags.order_value_inr.gt(fences["upper_fence"]))
    assert np.array_equal(train.is_value_outlier.to_numpy(dtype=bool), expected_train_flags.to_numpy())
    assert np.array_equal(test.is_value_outlier.to_numpy(dtype=bool), expected_test_flags.to_numpy())
    write_csv(train, "data/train.csv")
    write_csv(test, "data/test.csv")

    train_imputed, test_imputed = impute_train_test(train, test)
    imputation = dict(train_imputed.attrs["imputation_values"])
    assert train.isna().sum().sum() > 0 and test.isna().sum().sum() > 0
    assert int(train_imputed.isna().sum().sum()) == 0 and int(test_imputed.isna().sum().sum()) == 0
    write_csv(train_imputed, "data/train_imputed.csv")
    write_csv(test_imputed, "data/test_imputed.csv")
    for column in ["distance_km", "prep_time_min", "rider_load"]:
        median = imputation[column]
        missing_test_values = test[column].isna()
        if missing_test_values.any():
            assert test_imputed.loc[missing_test_values, column].eq(median).all()
    missing_test_weather = test.weather.isna()
    if missing_test_weather.any():
        assert test_imputed.loc[missing_test_weather, "weather"].eq(imputation["weather_mode"]).all()

    # Ordered left joins use distinct indicator names; customer city is dropped
    # to preserve the canonical order city column.
    restaurants = generated["restaurants.csv"]
    customers = generated["customers.csv"].drop(columns=["city"])
    merged = train_imputed.merge(
        restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant", validate="many_to_one"
    ).merge(
        customers, on="customer_id", how="left", indicator="_merge_customer", validate="many_to_one"
    )
    restaurant_left = int(merged._merge_restaurant.eq("left_only").sum())
    customer_left = int(merged._merge_customer.eq("left_only").sum())
    assert restaurant_left == 0 and customer_left == 0, "A left join key was not found"
    assert len(merged) == len(train_imputed) and "city_cust" not in merged.columns

    pandas_weather = (
        merged.groupby(["city", "weather"], observed=True)
        .agg(mean_delivery_time_min=("delivery_time_min", "mean"), order_count=("order_id", "size"), cancellation_rate=("cancelled", "mean"))
        .reindex(pd.MultiIndex.from_product([CITY_ORDER, WEATHER_ORDER], names=["city", "weather"]))
        .reset_index()
    )
    assert pandas_weather.mean_delivery_time_min.notna().all()
    pandas_city = (
        merged.assign(above_60=merged.delivery_time_min.gt(60))
        .groupby("city", observed=True)
        .agg(percent_above_60=("above_60", lambda values: 100.0 * values.mean()))
        .reindex(CITY_ORDER)
        .rename_axis("city")
        .reset_index()
    )

    # NumPy exercise: Boolean masks and axis operations, with no row-wise loop.
    delivery = train_imputed.delivery_time_min.to_numpy(dtype=float)
    city = train_imputed.city.to_numpy(dtype=str)
    weather = train_imputed.weather.to_numpy(dtype=str)
    city_masks = city[:, None] == np.asarray(CITY_ORDER, dtype=str)[None, :]
    weather_masks = weather[:, None] == np.asarray(WEATHER_ORDER, dtype=str)[None, :]
    city_sizes = city_masks.sum(axis=0)
    numpy_city_percent = 100.0 * (city_masks & (delivery[:, None] > 60.0)).sum(axis=0) / city_sizes
    combo_masks = city_masks[:, :, None] & weather_masks[:, None, :]
    combo_counts = combo_masks.sum(axis=0)
    numpy_weather = (combo_masks * delivery[:, None, None]).sum(axis=0) / combo_counts
    pandas_city_percent = pandas_city.set_index("city").loc[CITY_ORDER, "percent_above_60"].to_numpy(dtype=float)
    pandas_weather_matrix = pandas_weather.pivot(index="city", columns="weather", values="mean_delivery_time_min").reindex(index=CITY_ORDER, columns=WEATHER_ORDER).to_numpy(dtype=float)
    city_diff = float(np.max(np.abs(numpy_city_percent - pandas_city_percent)))
    weather_diff = float(np.max(np.abs(numpy_weather - pandas_weather_matrix)))
    maximum_difference = max(city_diff, weather_diff)
    assert np.allclose(numpy_city_percent, pandas_city_percent, atol=1e-6, rtol=0.0)
    assert np.allclose(numpy_weather, pandas_weather_matrix, atol=1e-6, rtol=0.0)
    numpy_city = pd.DataFrame({"city": CITY_ORDER, "percent_above_60": numpy_city_percent})

    tests = hypothesis_tests(train_imputed)
    for p_value in [tests["weather"]["clear_p"], tests["weather"]["rain_p"], tests["weather"]["p"], tests["cities"]["p"], tests["payment"]["p"]]:
        assert 0.0 <= p_value <= 1.0
    assert tests["ci"]["lower"] < tests["ci"]["upper"]
    quality = quality_counts(raw, cleaned)
    split_rows = []
    for label, partition in [("Training", train), ("Test", test)]:
        counts = partition.cancelled.value_counts().reindex([0, 1], fill_value=0)
        split_rows.append([label, f"{int(counts.loc[0]):,}", f"{int(counts.loc[1]):,}", f"{len(partition):,}"])

    cleaning_log.extend([
        {"stage": "After stratified split — training", "rows": len(train), "missing_cells": missing_cells(train)},
        {"stage": "After stratified split — test", "rows": len(test), "missing_cells": missing_cells(test)},
        {"stage": "After training-fitted outlier flag — training", "rows": len(train), "missing_cells": missing_cells(train)},
        {"stage": "After training-fitted outlier flag — test", "rows": len(test), "missing_cells": missing_cells(test)},
        {"stage": "After training-fitted imputation — training", "rows": len(train_imputed), "missing_cells": missing_cells(train_imputed)},
        {"stage": "After training-fitted imputation — test", "rows": len(test_imputed), "missing_cells": missing_cells(test_imputed)},
    ])
    reconciliation = reconcile_generated_orders()
    report = build_report(
        raw=raw, cleaned=cleaned, cleaning_log=cleaning_log, dataset_rows=dataset_rows,
        train=train, test=test, train_imputed=train_imputed, test_imputed=test_imputed,
        merge_restaurant_left=restaurant_left, merge_customer_left=customer_left,
        pandas_weather=pandas_weather, pandas_city=pandas_city, numpy_difference=maximum_difference,
        numpy_city=numpy_city, numpy_weather=numpy_weather, imputation_values=imputation,
        outlier_fences=fences, tests=tests, quality_rows=quality, split_rows=split_rows,
        generator_reconciliation=reconciliation,
    )
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "partA_data_audit.md").write_text(report, encoding="utf-8", newline="\n")

    print(f"Split: train={len(train):,} test={len(test):,}; cancelled share train={train_share:.6f} test={test_share:.6f}.")
    print(f"Outlier flags: train={int(train.is_value_outlier.sum()):,} test={int(test.is_value_outlier.sum()):,}.")
    print("Training-only imputation values: " + ", ".join(f"{c}={imputation[c]}" for c in ["distance_km", "prep_time_min", "rider_load"]) + f", weather_mode={imputation['weather_mode']}.")
    print(f"Imputation validation: missing train={int(train_imputed.isna().sum().sum())} test={int(test_imputed.isna().sum().sum())}.")
    print(f"Merge: rows={len(merged):,}; restaurant left_only={restaurant_left}; customer left_only={customer_left}.")
    print(f"Pandas/NumPy maximum absolute difference: {maximum_difference:.12g} (tolerance 1e-6).")
    print(f"Test 1 {tests['weather']['name']}: statistic={tests['weather']['stat']:.8f}, p={tests['weather']['p']:.8g}.")
    print(f"Test 2 {tests['cities']['name']}: statistic={tests['cities']['stat']:.8f}, p={tests['cities']['p']:.8g}.")
    print(f"Test 3 chi-square: statistic={tests['payment']['stat']:.8f}, p={tests['payment']['p']:.8g}.")
    print(f"Test 4 95% CI: [{tests['ci']['lower']:.6f}, {tests['ci']['upper']:.6f}] minutes.")
    print(f"Part A complete: cleaned={len(cleaned)} train={len(train)} test={len(test)}; report=reports/partA_data_audit.md.")
    print("All Part A assertions passed.")


if __name__ == "__main__":
    main()
