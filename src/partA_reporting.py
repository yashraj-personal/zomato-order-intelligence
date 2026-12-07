"""Part A dataset summaries, audit metrics, and Markdown report generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.cleaning import MISSING_AUDIT_COLUMNS
from src.statistics import (
    chi_square_survival, independent_t_test, kruskal_wallis,
    mann_whitney_u, one_way_anova, shapiro_wilk,
)

CITY_ORDER = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHER_ORDER = ["clear", "rain", "heavy_rain"]
TIMESTAMP_START = pd.Timestamp("2026-01-01 00:00")
TIMESTAMP_END = pd.Timestamp("2026-04-30 23:59")
ALPHA = 0.05


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    clean = lambda value: str(value).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(clean(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def fmt(value: float, digits: int = 6) -> str:
    return f"{float(value):.{digits}f}"


def markdown_df(frame: pd.DataFrame, digits: int = 4) -> str:
    rows = []
    for values in frame.itertuples(index=False, name=None):
        rows.append([
            f"{value:.{digits}f}" if isinstance(value, (float, np.floating)) else value
            for value in values
        ])
    return md_table([str(column) for column in frame.columns], rows)


def summarize_generated_data(data_dir: Path) -> tuple[list[list[str]], dict[str, Any]]:
    """Read all eight outputs and return their observed dimensions and schemas."""
    csv_names = ["restaurants.csv", "customers.csv", "orders.csv", "anomaly_truth.csv", "interactions.csv", "tickets.csv"]
    json_names = ["help_center.json", "golden_set.json"]
    rows: list[list[str]] = []
    loaded: dict[str, Any] = {}
    for name in csv_names:
        path = data_dir / name
        assert path.is_file(), f"Missing generated dataset: {path}"
        frame = pd.read_csv(path, keep_default_na=False, na_values=[""])
        loaded[name] = frame
        rows.append([name, f"{len(frame):,} rows x {len(frame.columns)} columns", ", ".join(frame.columns)])
    for name in json_names:
        path = data_dir / name
        assert path.is_file(), f"Missing generated dataset: {path}"
        records = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(records, list), f"Expected a list of records in {name}"
        keys = list(records[0].keys()) if records else []
        loaded[name] = records
        rows.append([name, f"{len(records):,} records x {len(keys)} keys", ", ".join(keys)])
    assert len(rows) == 8, "The official generator must produce all eight datasets"
    return rows, loaded


def missing_cells(frame: pd.DataFrame) -> int:
    return int(frame.loc[:, MISSING_AUDIT_COLUMNS].isna().sum().sum())


def quality_counts(raw: pd.DataFrame, cleaned: pd.DataFrame) -> list[list[str]]:
    """Count source defects over unique raw rows, before their repairs."""
    source = raw.drop_duplicates(keep="first").copy()
    distance = pd.to_numeric(source["distance_km"], errors="coerce")
    items = pd.to_numeric(source["items"], errors="coerce")
    accuracy = int((items.eq(0) | distance.lt(0)).sum())
    missing = source.loc[:, MISSING_AUDIT_COLUMNS].isna().any(axis=1)
    weather_na = source["weather"].astype("string").str.strip().eq("NA").fillna(False)
    completeness = int((missing | weather_na).sum())
    city = source["city"].astype("string")
    normalized_city = city.str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    city_issue = city.ne(normalized_city).fillna(False)
    alternate_date = source["order_ts"].astype("string").str.contains("/", na=False)
    currency_text = source["order_value_inr"].astype("string").str.startswith("INR ", na=False)
    consistency = int((city_issue | alternate_date | currency_text).sum())
    ts = cleaned["order_ts"]
    untimely = int((ts.lt(TIMESTAMP_START) | ts.gt(TIMESTAMP_END) | ts.gt(pd.Timestamp.now())).sum())
    return [
        ["Accuracy", "Zero-item orders or negative distances", f"{accuracy:,} unique raw rows", "Step 4 removes impossible records."],
        ["Completeness", "Blank measurements and weather encoded as text NA", f"{completeness:,} unique raw rows", "Step 2 turns text NA into missing; remaining numeric/weather gaps are filled from training-only values."],
        ["Consistency", "Mixed timestamp formats, city case/spelling/whitespace, and INR-formatted text values", f"{consistency:,} unique raw rows", "Steps 2 and 3 standardize text/cities and parse dates and currency explicitly."],
        ["Timeliness", f"Outside {TIMESTAMP_START} through {TIMESTAMP_END}, or later than audit time", f"{untimely:,} cleaned rows", "No defect found." if not untimely else "Checked during timestamp validation after step 3."],
    ]


def hypothesis_tests(train_imputed: pd.DataFrame) -> dict[str, Any]:
    """Calculate all required Part A tests on the imputed training frame only."""
    clear = train_imputed.loc[train_imputed.weather.eq("clear"), "delivery_time_min"].sample(n=500, random_state=42).to_numpy(dtype=float)
    rain = train_imputed.loc[train_imputed.weather.eq("rain"), "delivery_time_min"].sample(n=500, random_state=42).to_numpy(dtype=float)
    clear_w, clear_p = shapiro_wilk(clear)
    rain_w, rain_p = shapiro_wilk(rain)
    normal = clear_p > ALPHA and rain_p > ALPHA
    if normal:
        weather_stat, weather_p, weather_df = independent_t_test(clear, rain)
        weather_name = "Independent two-sample t-test (pooled variance)"
        weather_h0 = "Mean delivery time is equal for clear and rain weather."
        weather_h1 = "Mean delivery time differs between clear and rain weather."
    else:
        weather_stat, weather_p = mann_whitney_u(clear, rain)
        weather_df = None
        weather_name = "Mann-Whitney U test (large-sample two-sided approximation, tie and continuity corrected)"
        weather_h0 = "Clear- and rain-weather delivery-time distributions are equal."
        weather_h1 = "Clear- and rain-weather delivery-time distributions differ."

    city_groups = [train_imputed.loc[train_imputed.city.eq(city), "delivery_time_min"].to_numpy(dtype=float) for city in CITY_ORDER]
    if normal:
        city_stat, city_p, dfn, dfd = one_way_anova(city_groups)
        city_name, city_df = "One-way ANOVA", f"F({dfn}, {dfd})"
        city_h0 = "Mean delivery time is equal across the five cities."
        city_h1 = "At least one city has a different mean delivery time."
    else:
        city_stat, city_p = kruskal_wallis(city_groups)
        city_name, city_df = "Kruskal-Wallis test", f"chi-square({len(city_groups) - 1})"
        city_h0 = "Delivery-time distributions are equal across the five cities."
        city_h1 = "At least one city has a different delivery-time distribution."

    observed = pd.crosstab(train_imputed.payment_mode, train_imputed.cancelled).reindex(
        index=["upi", "card", "cod", "wallet"], columns=[0, 1], fill_value=0
    )
    row_totals = observed.sum(axis=1).to_numpy(dtype=float)
    column_totals = observed.sum(axis=0).to_numpy(dtype=float)
    expected = np.outer(row_totals, column_totals) / float(observed.to_numpy().sum())
    chi_stat = float((((observed.to_numpy(dtype=float) - expected) ** 2) / expected).sum())
    chi_df = (observed.shape[0] - 1) * (observed.shape[1] - 1)
    chi_p = chi_square_survival(chi_stat, chi_df)

    delivery = train_imputed.delivery_time_min.to_numpy(dtype=float)
    mean = float(delivery.mean())
    sd = float(delivery.std(ddof=1))
    margin = 1.96 * sd / np.sqrt(delivery.size)
    return {
        "weather": {"clear_w": clear_w, "clear_p": clear_p, "rain_w": rain_w, "rain_p": rain_p,
                    "normal": normal, "name": weather_name, "stat": weather_stat, "p": weather_p,
                    "df": weather_df, "h0": weather_h0, "h1": weather_h1,
                    "clear_mean": float(clear.mean()), "rain_mean": float(rain.mean())},
        "cities": {"name": city_name, "stat": city_stat, "p": city_p, "df": city_df,
                   "h0": city_h0, "h1": city_h1, "means": [float(group.mean()) for group in city_groups]},
        "payment": {"observed": observed, "expected": pd.DataFrame(expected, index=observed.index, columns=observed.columns),
                    "stat": chi_stat, "p": chi_p, "df": chi_df},
        "ci": {"n": int(delivery.size), "mean": mean, "sd": sd, "lower": mean - margin, "upper": mean + margin},
    }


def build_report(
    *, raw: pd.DataFrame, cleaned: pd.DataFrame, cleaning_log: list[dict[str, Any]],
    dataset_rows: list[list[str]], train: pd.DataFrame, test: pd.DataFrame,
    train_imputed: pd.DataFrame, test_imputed: pd.DataFrame,
    merge_restaurant_left: int, merge_customer_left: int,
    pandas_weather: pd.DataFrame, pandas_city: pd.DataFrame,
    numpy_difference: float, numpy_city: pd.DataFrame, numpy_weather: np.ndarray,
    imputation_values: dict[str, Any], outlier_fences: dict[str, float],
    tests: dict[str, Any], quality_rows: list[list[str]], split_rows: list[list[Any]],
    generator_reconciliation: dict[str, Any] | None = None,
) -> str:
    """Render a results-backed Part A Markdown report."""
    clean_count = len(cleaned)
    out_train = int(train.is_value_outlier.sum())
    out_test = int(test.is_value_outlier.sum())
    text: list[str] = [
        "# Part A — Data foundation and statistical audit", "",
        "## Dataset overview", "",
        f"The official generator was run with seed 2026 from the repository root. Dimensions and observed columns/keys are calculated from all eight outputs below. This run reports a cancellation rate of {float(raw.drop_duplicates(keep='first')['cancelled'].mean()):.4f} across the {raw.drop_duplicates(keep='first').shape[0]:,} unique generated orders. The attached brief gives 0.0653 as its reference figure; the generator semantics and observed labels are retained rather than adjusted to force agreement.", "",
        md_table(["Generated file", "Observed dimensions", "Observed columns or keys"], dataset_rows), "",
        "Other generated files: `restaurants.csv` holds restaurant features; `customers.csv` holds customer profiles and behavioral columns; `anomaly_truth.csv` identifies injected abnormal baskets for Part C scoring; `interactions.csv` is a separate user/restaurant ratings panel; `tickets.csv` contains synthetic support tickets; `help_center.json` contains policy documents; `golden_set.json` contains retrieval questions and expected document IDs.", "",
        "## Orders data dictionary", "",
        md_table(["Column", "Meaning"], [
            ["order_id", "Order identifier."], ["customer_id", "Customer key joining to customers.csv."],
            ["restaurant_id", "Restaurant key joining to restaurants.csv."],
            ["order_ts", "Order time, originally text in YYYY-MM-DD HH:MM or DD/MM/YYYY HH:MM format."],
            ["city", "City with mixed case, stray whitespace, and the spelling Bangalore."],
            ["items", "Number of items in the basket."],
            ["order_value_inr", "Basket value in INR; some values are text such as INR 1,240."],
            ["distance_km", "Restaurant-to-customer distance."], ["prep_time_min", "Kitchen preparation time."],
            ["rider_load", "Orders already assigned to the rider."],
            ["weather", "clear, rain, heavy_rain, or text NA in the raw file."], ["payment_mode", "Payment method."],
            ["promo_used", "Promotion use indicator (0/1)."],
            ["delivery_time_min", "Delivery time in minutes; Part B Stage 1 target."],
            ["cancelled", "Cancellation outcome (0/1); Part B Stage 2 target."],
            ["refund_issued", "Refund outcome recorded after order outcome; unchanged in Part A."],
        ]), "",
        "## Cleaning log", "",
        "Missing-cell totals include only `distance_km`, `prep_time_min`, `rider_load`, and `weather`; all counts are calculated from the loaded data.", "",
        md_table(["Stage", "Rows", "Missing cells in audited fields"], [[r["stage"], f"{r['rows']:,}", f"{r['missing_cells']:,}"] for r in cleaning_log]), "",
        f"Exact duplicates removed: {int(cleaning_log[0]['rows']) - int(cleaning_log[1]['rows']):,}. Impossible rows removed at step 4: {int(cleaning_log[3]['rows']) - clean_count:,}. Extreme baskets were retained; order values and item counts were not capped.", "",
        "## Post-cleaning assertions", "",
        f"All assertions passed on {clean_count:,} cleaned rows: no duplicates; exactly the five required cities; item counts at least one; all observed distances positive; every timestamp parsed and within the inclusive 2026-01-01 00:00 to 2026-04-30 23:59 window; and numeric `order_value_inr`.", "",
        "## Stratified train/test split", "",
        "The split was made immediately after cleaning and before EDA, outlier fences, imputation, or feature engineering. It uses seed 42 and stratifies on `cancelled`. All exploratory statistics and hypothesis tests below use the training partition only. Test data are used only to apply training-learned fences/imputation and to validate required joins.", "",
        f"Training rows: {len(train):,}; test rows: {len(test):,}; total: {len(train) + len(test):,}.", "",
        md_table(["Partition", "cancelled = 0", "cancelled = 1", "Rows"], split_rows), "",
        "## Training-only outlier flags", "",
        f"Training order values gave Q1 = {outlier_fences['q1']:.4f}, Q3 = {outlier_fences['q3']:.4f}, and IQR = {outlier_fences['iqr']:.4f}. Applied fences: {outlier_fences['lower_fence']:.4f} and {outlier_fences['upper_fence']:.4f}. Flagged rows remain in both files.", "",
        md_table(["Partition", "Rows flagged `is_value_outlier`", "Rows retained"], [["Training", f"{out_train:,}", f"{len(train):,}"], ["Test", f"{out_test:,}", f"{len(test):,}"]]), "",
        "## Training-only imputation", "",
        "Numeric medians and weather mode were learned from `data/train.csv` only and applied unchanged to both partitions. `train.csv` and `test.csv` retain missing cells; the two `_imputed.csv` files have zero missing cells in every column.", "",
        md_table(["Training-learned value", "Imputation value"], [[column, str(value) if column == "weather_mode" else fmt(value, 4)] for column, value in imputation_values.items() if column == "weather_mode" or column in ["distance_km", "prep_time_min", "rider_load"]]), "",
        md_table(["Partition", "Missing before imputation", "Missing after imputation"], [["Training", f"{int(train.isna().sum().sum()):,}", f"{int(train_imputed.isna().sum().sum()):,}"], ["Test", f"{int(test.isna().sum().sum()):,}", f"{int(test_imputed.isna().sum().sum()):,}"]]), "",
        "## Dataset merge validation", "",
        f"The imputed training frame was left-joined first to restaurants on `restaurant_id` with `_merge_restaurant`, then to customers on `customer_id` with `_merge_customer` after dropping `customers.city`. The merged result has {len(train_imputed):,} rows; restaurant left-only rows: {merge_restaurant_left}; customer left-only rows: {merge_customer_left}. Both assertions passed.", "",
        "### Mean delivery time, order count, and cancellation rate by city and weather", "",
        markdown_df(pandas_weather, 4), "",
        "### Percentage of orders with delivery time above 60 minutes by city", "",
        markdown_df(pandas_city, 6), "",
        "## NumPy verification", "",
        "Boolean masks and axis reductions over NumPy arrays from the same imputed training frame reproduce the Pandas per-city percentages and 5 × 3 mean-delivery matrix.", "",
        f"Maximum absolute difference across both comparisons: {numpy_difference:.12g}; required tolerance: 1e-6.", "",
        "### NumPy per-city percentage above 60 minutes", "", markdown_df(numpy_city, 6), "",
        "### NumPy mean delivery time (minutes), city × weather", "",
        md_table(["City"] + WEATHER_ORDER, [[CITY_ORDER[row]] + [fmt(numpy_weather[row, col], 6) for col in range(3)] for row in range(5)]), "",
        "## Training-only exploratory analysis", "",
    ]

    skew_rows = []
    for column in ["delivery_time_min", "order_value_inr"]:
        series = train[column].dropna().astype(float)
        skew_rows.append([column, fmt(float(series.skew())), fmt(float(np.log(series).skew()))])
    text.extend(["### Skewness before and after natural-log transformation", "", md_table(["Variable", "Original skewness", "Skewness after log"], skew_rows), ""])

    numeric = train.select_dtypes(include=[np.number])
    correlations = numeric.corr(numeric_only=True)["delivery_time_min"].drop(labels=["delivery_time_min"], errors="ignore")
    correlations = correlations.drop(labels=["order_id", "customer_id", "restaurant_id"], errors="ignore")
    top = correlations.reindex(correlations.abs().sort_values(ascending=False).head(3).index)
    text.extend([
        "### Three strongest numeric correlations with delivery time", "",
        "Ranked by absolute Pearson correlation on training rows; identifiers and the target are excluded. These are descriptive associations, not a modeling feature list.", "",
        md_table(["Feature", "Pearson correlation"], [[name, fmt(value)] for name, value in top.items()]), "",
        "### Data-quality dimensions", "",
        "The data-quality table is a raw-source cleaning audit over unique orders after exact duplicate removal; counts are computed before the split because the listed defects are corrected during data preparation. Training-only EDA and all hypothesis tests do not use test statistics.", "",
        md_table(["Dimension", "Concrete defect", "Affected rows", "Cleaning action"], quality_rows), "",
        "## Hypothesis testing (training partition only)", "",
        f"Significance level: α = {ALPHA:.2f}. Normality was tested on separate random samples of 500 clear and 500 rain training observations (random_state=42).", "",
        "### Test 1 — Weather and delivery time", "",
        md_table(["Sample", "Shapiro-Wilk W", "p-value", "Normal at α = 0.05?"], [["Clear", fmt(tests['weather']['clear_w'], 8), f"{tests['weather']['clear_p']:.6g}", str(tests['weather']['clear_p'] > ALPHA)], ["Rain", fmt(tests['weather']['rain_w'], 8), f"{tests['weather']['rain_p']:.6g}", str(tests['weather']['rain_p'] > ALPHA)]]), "",
        f"Selected comparison: **{tests['weather']['name']}**. Sample means: clear {tests['weather']['clear_mean']:.4f} minutes; rain {tests['weather']['rain_mean']:.4f} minutes.", "",
        f"- H0: {tests['weather']['h0']}\n- H1: {tests['weather']['h1']}\n- Test statistic: {tests['weather']['stat']:.8f}" + (f" (df = {tests['weather']['df']})" if tests['weather']['df'] is not None else "") + f"\n- p-value: {tests['weather']['p']:.8g}\n- Significance level: {ALPHA:.2f}\n- Business decision: " + ("Reject H0; the observed weather-group difference is statistically detectable, so weather should be considered when setting delivery expectations." if tests['weather']['p'] < ALPHA else "Do not reject H0; this sample does not establish a weather-related delivery-time difference."), "",
        "The normality decision selects the test: either sample failing Shapiro-Wilk leads to Mann-Whitney; both must pass for the pooled t-test.", "",
        "### Test 2 — Delivery time across cities", "",
        f"Selected test: **{tests['cities']['name']}**, following Test 1's normality decision. Training means: " + "; ".join(f"{city}: {mean:.4f} min" for city, mean in zip(CITY_ORDER, tests['cities']['means'])) + ".", "",
        f"- H0: {tests['cities']['h0']}\n- H1: {tests['cities']['h1']}\n- Test statistic: {tests['cities']['stat']:.8f} ({tests['cities']['df']})\n- p-value: {tests['cities']['p']:.8g}\n- Significance level: {ALPHA:.2f}\n- Business decision: " + ("Reject H0; at least one city has a different delivery-time pattern, so local operations should compare capacity and service conditions before setting a single network-wide expectation." if tests['cities']['p'] < ALPHA else "Do not reject H0; this analysis does not provide evidence of a city-level delivery-time difference."), "",
        "### Test 3 — Payment mode and cancellation", "", "Observed frequency table:", "",
        markdown_df(tests["payment"]["observed"].rename_axis("payment_mode").reset_index(), 0), "",
        "Expected frequency table under independence:", "",
        markdown_df(tests["payment"]["expected"].rename_axis("payment_mode").reset_index(), 4), "",
        f"- H0: Payment mode and cancellation are independent.\n- H1: Payment mode and cancellation are associated.\n- Test statistic: χ²({tests['payment']['df']}) = {tests['payment']['stat']:.8f}\n- p-value: {tests['payment']['p']:.8g}\n- Significance level: {ALPHA:.2f}\n- Business interpretation: " + ("Reject H0; these synthetic orders show an association. Association does not establish causation because other order and customer conditions may influence both payment choice and cancellation." if tests['payment']['p'] < ALPHA else "Do not reject H0; these data do not provide evidence of an association. A significant association would not establish causation because other conditions may affect both."), "",
        "### Test 4 — 95% confidence interval for mean delivery time", "",
        f"For training rows, n = {tests['ci']['n']:,}, x̄ = {tests['ci']['mean']:.6f} minutes, and s = {tests['ci']['sd']:.6f} minutes. The specified x̄ ± 1.96 × s/√n interval is **[{tests['ci']['lower']:.6f}, {tests['ci']['upper']:.6f}] minutes**.", "",
        "Interpretation: over repeated samples constructed this way, 95% of such intervals would contain the population mean; it is not a 95% probability statement about a fixed mean.", "",
        "For Test 1, a Type I error is declaring a clear-versus-rain difference when none exists; a Type II error is failing to detect a real difference.", "",
        "## Reproduction and scope", "",
        (f"The seeded generator output was compared with repository baseline `{generator_reconciliation['baseline_revision']}`: {generator_reconciliation['changed_cell_count']} cells differ across {len(generator_reconciliation['changed_columns'])} column(s); changed columns: {', '.join(generator_reconciliation['changed_columns']) or 'none'}. The full order-ID/value reconciliation is in `reports/partA_generator_reconciliation.md`." if generator_reconciliation else "A Git baseline was unavailable for the committed-data comparison; the generated-data manifest still verifies the current outputs."), "",
        f"Source data hashes are recorded in `reports/partA_generator_reconciliation.json`; a two-directory test confirms deterministic regeneration. The attached brief lists 193 missing training weather rows, 46 missing test weather rows, and 184 heavy-rain test rows; this run observed {int(train.weather.isna().sum())}, {int(test.weather.isna().sum())}, and {int(test.weather.eq('heavy_rain').sum())}, respectively. Statistical test statistics, p-values, confidence limits, and summary tables above are recalculated from this run's data. Worked-example discrepancies remain visible rather than being overwritten.", "",
        "Run from the repository root in PowerShell: `$env:PYTHONPATH=\".\"; python scripts\\partA_clean_and_audit.py`. After intentionally regenerating data, rerun Parts A–E and their verification steps. Every reported numerical result is calculated by the executable pipeline.", "",
    ])
    return "\n".join(text)
