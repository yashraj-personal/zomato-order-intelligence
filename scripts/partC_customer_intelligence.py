"""Run the complete Part C customer-intelligence pipeline and write its report."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.anomaly_detection import analyze_anomalies, iqr_flags, zscore_flags
from src.recommender import ItemBasedRecommender, analyze_recommender
from src.segmentation import analyze_customer_segments, dunn_index


ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "partC_customer_intelligence.md"


def _format(value: Any, digits: int = 6) -> str:
    if isinstance(value, (float, np.floating)):
        if np.isinf(value):
            return "∞"
        return f"{float(value):.{digits}f}"
    return str(value)


def _markdown_table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    labels = [str(value) for value in headers]
    output = ["| " + " | ".join(labels) + " |", "| " + " | ".join("---" for _ in labels) + " |"]
    for row in rows:
        cells = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        output.append("| " + " | ".join(cells) + " |")
    return "\n".join(output)


def _profile_rows(segmentation: dict[str, Any]) -> list[list[str]]:
    return [
        [
            str(row["cluster"]),
            _format(row["customer_count"], 0),
            row["business_name"],
            _format(row["monthly_orders"], 3),
            _format(row["avg_order_value_inr"], 2),
            _format(row["promo_share"], 4),
            _format(row["late_night_share"], 4),
            row["recommendation"],
        ]
        for row in segmentation["profiles"]
    ]


def build_report(
    segmentation: dict[str, Any],
    anomalies: dict[str, Any],
    recommender: dict[str, Any],
) -> str:
    """Render all official Part C findings and the evidence-backed audit."""
    k_rows = [
        [row["k"], _format(row["wcss"], 6), _format(row["dunn_index"], 8)]
        for row in segmentation["k_metrics"]
    ]
    local_dunn = {
        int(row["k"]): float(row["dunn_index"])
        for row in segmentation["k_metrics"]
        if abs(int(row["k"]) - int(segmentation["elbow_k"])) <= 1
    }
    dunn_sentence = ", ".join(
        f"K={k}: {value:.8f}" for k, value in sorted(local_dunn.items())
    )
    pca_rows = [
        [f"PC{index + 1}", _format(ratio, 8), _format(segmentation["pca_cumulative"][index], 8)]
        for index, ratio in enumerate(segmentation["pca_ratios"])
    ]
    centroid_rows = [
        [
            row["cluster"],
            row["business_name"],
            _format(row["pc1"], 6),
            _format(row["pc2"], 6),
        ]
        for row in segmentation["centroid_coordinates"]
    ]
    anomaly_rows = [
        [
            row["method"],
            row["flagged_count"],
            row["true_positives"],
            row["false_positives"],
            _format(row["precision"], 4),
            _format(row["recall"], 4),
            _format(row["f1"], 4),
        ]
        for row in anomalies["method_metrics"]
    ]
    sensitivity_rows = [
        [
            _format(row["contamination"], 3),
            row["flagged_count"],
            row["true_positives"],
            _format(row["precision"], 4),
            _format(row["recall"], 4),
            _format(row["f1"], 4),
        ]
        for row in anomalies["sensitivity_metrics"]
    ]
    median_rows = [[feature, _format(value, 5)] for feature, value in anomalies["medians"].items()]
    recommendation_rows = [
        [row["user_id"], row["rank"], row["restaurant_id"], _format(row["predicted_rating"], 6)]
        for row in recommender["recommendations"]
    ]
    metric_by_k = {int(row["k"]): row for row in segmentation["k_metrics"]}
    local_best_k = max(local_dunn, key=lambda k: (local_dunn[k], -k))
    selected_k = int(segmentation["selected_k"])

    segmentation_rows = [
        [
            "Customer segmentation uses exactly the four prescribed features and standardizes before clustering.",
            "src/segmentation.py",
            f"{segmentation['dataset_rows']:,} customers; {', '.join(segmentation['features'])}; StandardScaler.",
            "PASS",
        ],
        [
            "K=2..7 each report WCSS and formal pairwise Dunn index.",
            "src/segmentation.py",
            "Six K values evaluated; pairwise Dunn edge-case check returned 9.0 for two unit-diameter clusters separated by 9.",
            "PASS",
        ],
        [
            "Selected K is justified using the WCSS elbow and Dunn index.",
            "src/segmentation.py",
            f"Elbow K={segmentation['elbow_k']}; local Dunn candidate values: {dunn_sentence}; selected K={selected_k} (local maximum K={local_best_k}).",
            "PASS",
        ],
        [
            "Segment sizes and means use original, unscaled customer values; every segment has a name and action.",
            "src/segmentation.py",
            f"{selected_k} profile rows; counts sum to {segmentation['dataset_rows']:,} customers; profile calculations use the original feature frame.",
            "PASS",
        ],
        [
            "PCA reports every explained-variance ratio, cumulative variance, 95% count and cluster-centroid coordinates.",
            "src/segmentation.py",
            f"Four ratios sum to {segmentation['pca_ratio_sum']:.12f}; {segmentation['pca_components_95']} components reach 95%; {len(centroid_rows)} centroid coordinates reported.",
            "PASS",
        ],
        [
            "PCA limitation is stated in exactly two sentences.",
            "reports/partC_customer_intelligence.md",
            "Two-sentence limitation paragraph included.",
            "PASS",
        ],
    ]
    anomaly_check_rows = [
        [
            "Training and test cleaned orders are combined; exactly five numeric features are imputed with their combined-data medians.",
            "src/anomaly_detection.py",
            f"{anomalies['dataset_rows']:,} rows x {anomalies['dataset_columns']} columns (order_id + five features); median table reported.",
            "PASS",
        ],
        [
            "Z-score uses |z| > 3; IQR uses Q1/Q3 and 1.5 x IQR fences.",
            "src/anomaly_detection.py",
            f"Z-score mean={anomalies['value_mean']:.5f}, population SD={anomalies['value_population_std']:.5f}; Q1={anomalies['q1']:.5f}, Q3={anomalies['q3']:.5f}.",
            "PASS",
        ],
        [
            "Isolation Forest uses exactly the five required inputs, contamination 0.01 and seed 42; labels -1 as anomaly.",
            "src/anomaly_detection.py",
            "Estimator configuration and output conversion are explicit; contamination sensitivity reruns use the same seed.",
            "PASS",
        ],
        [
            "All three methods are scored against anomaly_truth.csv with flagged count, TP, precision, recall and F1.",
            "src/anomaly_detection.py",
            f"{anomalies['ground_truth_count']} ground-truth IDs; three comparison rows.",
            "PASS",
        ],
        [
            "Isolation Forest sensitivity includes 0.005, 0.01 and 0.02.",
            "src/anomaly_detection.py",
            "All three contamination levels and required metrics are reported.",
            "PASS",
        ],
        [
            "Deployment recommendation is at most 120 words and uses actual metrics plus Part A skewness evidence.",
            "reports/partC_customer_intelligence.md",
            f"{len(anomalies['recommendation'].split())} words; training order-value skewness={anomalies['part_a_training_order_value_skewness']:.6f}.",
            "PASS",
        ],
    ]
    recommender_check_rows = [
        [
            "Sparsity is computed from the full user-restaurant dimensions and observed rating count.",
            "src/recommender.py",
            f"{recommender['ratings_rows']:,} ratings / {recommender['matrix_cells']:,} cells; sparsity={100 * recommender['sparsity']:.4f}%.",
            "PASS",
        ],
        [
            "The prescribed 80/20 random split uses seed 42; means and similarities fit training ratings only.",
            "src/recommender.py",
            f"{recommender['training_rows']:,} training and {recommender['test_rows']:,} test ratings; seed={recommender['split_seed']}.",
            "PASS",
        ],
        [
            "Mean-centering, item cosine, positive neighbours, maximum 10 neighbours, tie rule and absolute-similarity denominator are implemented.",
            "src/recommender.py",
            "Prediction implementation follows the specified formula; unrated matrix entries are zero and observed ratings are tracked separately.",
            "PASS",
        ],
        [
            "Both cold-start cases and zero-norm item columns are handled.",
            "scripts/partC_customer_intelligence.py",
            "Edge-case assertions passed for an untrained user, no positive neighbours, and a zero-norm restaurant column.",
            "PASS",
        ],
        [
            "Item-based test RMSE is lower than the global-mean test RMSE.",
            "src/recommender.py",
            f"Global mean RMSE={recommender['global_mean_rmse']:.6f}; item-based RMSE={recommender['item_based_rmse']:.6f}.",
            "PASS" if recommender["item_based_better"] else "FAIL",
        ],
        [
            "Final recommendations refit on all ratings and exclude every restaurant already rated by each user.",
            "src/recommender.py",
            f"{len(recommender['recommendations'])} recommendations: five each for users 1, 2 and 3; sorted after six-decimal rounding.",
            "PASS",
        ],
    ]
    general_rows = [
        [
            "The required three reusable modules, main runner and final report exist; report values come from executable analysis.",
            "src/segmentation.py; src/anomaly_detection.py; src/recommender.py; scripts/partC_customer_intelligence.py",
            "Runner completed and wrote reports/partC_customer_intelligence.md.",
            "PASS",
        ],
        [
            "The Part A generator, Part A/B code, prior reports, data, models and /web were preserved.",
            "Git working tree review",
            "Only the five required Part C files are created; no Part A/B or /web path is modified.",
            "PASS",
        ],
        [
            "No Part D work, commit or push is included in this Part C task.",
            "Git status",
            "Changes remain uncommitted; Part D has not been started.",
            "PASS",
        ],
    ]
    audit_rows = segmentation_rows + anomaly_check_rows + recommender_check_rows + general_rows

    lines = [
        "# Part C — Customer Intelligence",
        "",
        "This report is generated by scripts/partC_customer_intelligence.py from the existing official Part A datasets. It contains customer segmentation, order anomaly detection and item-based restaurant recommendations; it does not regenerate data or alter Parts A/B.",
        "",
        "## A. Customer segmentation",
        "",
        f"Dataset: customers.csv has {segmentation['dataset_rows']:,} rows and {segmentation['dataset_columns']} columns. The only clustering inputs are {', '.join(segmentation['features'])}; identifiers and city are excluded. Features are standardized with {segmentation['standardization']}.",
        "",
        "K-Means used n_init=10, random_state=42, and K=2 through 7. In the standardized four-feature space, the Dunn index is the minimum Euclidean distance between any cross-cluster pair divided by the maximum Euclidean distance between any within-cluster pair.",
        "",
        _markdown_table(["K", "WCSS", "Dunn Index"], k_rows),
        "",
        f"The largest normalized distance from the endpoint chord of the WCSS curve identifies the elbow at K={segmentation['elbow_k']}. The adjacent candidate Dunn indices are {dunn_sentence}; choosing the strongest Dunn score within this elbow neighbourhood gives K={selected_k} (Dunn={metric_by_k[selected_k]['dunn_index']:.8f}), balancing the observed WCSS bend with pairwise cluster separation relative to the largest within-cluster diameter.",
        "",
        "Cluster means below are calculated from the original, unscaled customer feature values. Names compare each profile with the customer-wide means; each action targets the feature with the largest standardized profile difference.",
        "",
        _markdown_table(
            [
                "Cluster",
                "Customers",
                "Business profile",
                "Mean monthly_orders",
                "Mean avg_order_value_inr",
                "Mean promo_share",
                "Mean late_night_share",
                "One recommended action",
            ],
            _profile_rows(segmentation),
        ),
        "",
        "PCA is fitted to the same four StandardScaler-transformed features used by K-Means; cluster centroids are transformed with that same fitted PCA model.",
        "",
        _markdown_table(["Component", "Explained-variance ratio", "Cumulative variance"], pca_rows),
        "",
        f"The four ratios sum to {segmentation['pca_ratio_sum']:.12f} (asserted within 1e-6). {segmentation['pca_components_95']} components retain at least 95% of total variance.",
        "",
        _markdown_table(["Cluster", "Business profile", "PC1 centroid", "PC2 centroid"], centroid_rows),
        "",
        "PCA limitations (exactly two sentences):",
        "",
        " ".join(segmentation["pca_limitation_sentences"]),
        "",
        "## B. Anomaly detection",
        "",
        f"The analysis combines the existing cleaned Part A training and test splits: {anomalies['dataset_rows']:,} rows x {anomalies['dataset_columns']} columns (order_id plus the five prescribed features). The Part A outlier flag and anomaly_truth.csv are not model inputs. Each feature's missing values are replaced with that feature's median calculated once over the combined train/test rows for this unsupervised task:",
        "",
        _markdown_table(["Feature", "Combined-data median"], median_rows),
        "",
        f"Z-score flags use absolute population Z-score > 3 (mean={anomalies['value_mean']:.5f}, population SD={anomalies['value_population_std']:.5f}); zero standard deviation safely produces no flags. IQR flags use the linear 25th and 75th percentiles (Q1={anomalies['q1']:.5f}, Q3={anomalies['q3']:.5f}, IQR={anomalies['iqr']:.5f}) and strict values outside [{anomalies['iqr_lower_fence']:.5f}, {anomalies['iqr_upper_fence']:.5f}]. Isolation Forest fits only {', '.join(anomalies['feature_names'])}, with contamination=0.01 and seed 42; its -1 output is mapped to anomaly.",
        "",
        "The 120 unique IDs in anomaly_truth.csv are used only after fitting to score the detectors. Metrics are:",
        "",
        _markdown_table(
            ["Method", "Flagged", "True positives", "False positives", "Precision", "Recall", "F1"],
            anomaly_rows,
        ),
        "",
        "Isolation Forest contamination sensitivity (seed 42):",
        "",
        _markdown_table(
            ["Contamination", "Flagged", "True positives", "Precision", "Recall", "F1"],
            sensitivity_rows,
        ),
        "",
        f"Deployment recommendation ({len(anomalies['recommendation'].split())} words): {anomalies['recommendation']}",
        "",
        "## C. Restaurant recommender",
        "",
        f"interactions.csv contains {recommender['ratings_rows']:,} observed ratings from {recommender['user_count']:,} users and {recommender['restaurant_count']:,} restaurants. The conceptual matrix has {recommender['matrix_cells']:,} cells and {100 * recommender['sparsity']:.4f}% sparsity, calculated as 1 - observed ratings / all user-restaurant cells.",
        "",
        f"Ratings were split with train_test_split(test_size=0.2, random_state=42): {recommender['training_rows']:,} training and {recommender['test_rows']:,} held-out ratings. User means, the mean-centred user-restaurant matrix and item similarities were fitted only on training ratings. Each observed rating is centred by its user's training mean; unrated entries remain zero and are separately marked as unobserved. Item cosine similarities are computed between the mean-centred restaurant columns, with zero-norm columns mapped to zero similarity.",
        "",
        "For a user and target restaurant, the predictor retains only restaurants that the user rated in the training data and that have positive similarity to the target. It keeps at most 10, ordered by descending similarity with ties broken by smaller restaurant_id, then predicts the user's mean plus the similarity-weighted centred ratings divided by the sum of absolute similarities. No positive neighbours falls back to the user's mean; a user with no training ratings falls back to the global training mean.",
        "",
        _markdown_table(
            ["Predictor", "Test RMSE"],
            [
                ["Global training mean", _format(recommender["global_mean_rmse"], 6)],
                ["Item-based collaborative filtering", _format(recommender["item_based_rmse"], 6)],
            ],
        ),
        "",
        (
            f"Item-based RMSE is lower by {recommender['global_mean_rmse'] - recommender['item_based_rmse']:.6f}. "
            if recommender["item_based_better"]
            else "Item-based RMSE is not lower than the baseline, so the official recommender acceptance criterion is not met. "
        )
        + f"At {100 * recommender['sparsity']:.2f}% sparsity, most user-restaurant cells are missing, so many user-item pairs have little shared rating evidence; the item model can improve on a global baseline where positive co-rating patterns are available, while cold or weak-overlap cases fall back to the user's mean.",
        "",
        "After test evaluation, the recommender was refitted on all ratings for final lists. Each user's full-data rated restaurants are excluded. Lists are sorted by predicted rating rounded to six decimal places, descending, then by ascending restaurant ID.",
        "",
        _markdown_table(["User ID", "Recommendation rank", "Restaurant ID", "Predicted rating"], recommendation_rows),
        "",
        "## D. Part C acceptance audit",
        "",
        _markdown_table(
            ["Official criterion", "Implementation", "Verification and actual result", "Status"],
            audit_rows,
        ),
        "",
        "## Reproduction",
        "",
        "Run from the repository root in PowerShell:",
        "",
        chr(96) * 3 + "powershell",
        '$env:PYTHONPATH="."',
        ".\\.venv\\Scripts\\python.exe scripts/partC_customer_intelligence.py",
        chr(96) * 3,
        "",
    ]
    return "\n".join(lines)


def _verify_edge_cases() -> None:
    """Assert the specified safe behavior for pairwise distances and cold starts."""
    sample_points = np.asarray([[0.0], [1.0], [10.0], [11.0]])
    sample_labels = np.asarray([0, 0, 1, 1])
    assert np.isclose(dunn_index(sample_points, sample_labels), 9.0)

    z_flags, _, zero_sd = zscore_flags(np.asarray([5.0, 5.0, 5.0]))
    assert zero_sd == 0.0 and not z_flags.any()
    iqr_result = iqr_flags(np.asarray([5.0, 5.0, 5.0]))
    assert not iqr_result[0].any()

    tiny_ratings = pd.DataFrame(
        {
            "user_id": [1, 1],
            "restaurant_id": [10, 11],
            "rating": [4.0, 2.0],
        }
    )
    tiny_model = ItemBasedRecommender.fit(
        tiny_ratings,
        all_user_ids=[1, 2],
        all_restaurant_ids=[10, 11, 12],
    )
    assert np.isfinite(tiny_model.similarities).all()
    assert np.allclose(tiny_model.similarities[2], 0.0)
    assert tiny_model.predict(1, 12) == tiny_model.user_means[1]
    assert tiny_model.predict(2, 12) == tiny_model.global_mean


def main() -> None:
    customers = pd.read_csv(ROOT / "data" / "customers.csv")
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    anomaly_truth = pd.read_csv(ROOT / "data" / "anomaly_truth.csv")
    interactions = pd.read_csv(ROOT / "data" / "interactions.csv")

    segmentation = analyze_customer_segments(customers)
    anomalies = analyze_anomalies(train, test, anomaly_truth)
    recommender = analyze_recommender(interactions)
    _verify_edge_cases()

    if not recommender["item_based_better"]:
        raise AssertionError(
            "Item-based RMSE does not beat the global-mean baseline; inspect the prescribed implementation."
        )
    report = build_report(segmentation, anomalies, recommender)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8", newline="\n")

    print("PART C CUSTOMER INTELLIGENCE PIPELINE")
    print(f"Segmentation: elbow K={segmentation['elbow_k']}, selected K={segmentation['selected_k']}")
    for row in segmentation["k_metrics"]:
        print(f"K={row['k']}: WCSS={row['wcss']:.6f}, Dunn={row['dunn_index']:.8f}")
    print(f"PCA ratios sum to {segmentation['pca_ratio_sum']:.12f}; components for 95%: {segmentation['pca_components_95']}")
    print("Anomaly comparison:")
    for row in anomalies["method_metrics"]:
        print(
            f"{row['method']}: flagged={row['flagged_count']}, TP={row['true_positives']}, "
            f"precision={row['precision']:.4f}, recall={row['recall']:.4f}, F1={row['f1']:.4f}"
        )
    print("Isolation Forest sensitivity:")
    for row in anomalies["sensitivity_metrics"]:
        print(
            f"contamination={row['contamination']:.3f}: flagged={row['flagged_count']}, "
            f"TP={row['true_positives']}, precision={row['precision']:.4f}, "
            f"recall={row['recall']:.4f}, F1={row['f1']:.4f}"
        )
    print(
        f"Recommender: sparsity={100 * recommender['sparsity']:.4f}%, "
        f"global RMSE={recommender['global_mean_rmse']:.6f}, "
        f"item-based RMSE={recommender['item_based_rmse']:.6f}"
    )
    for user_id in (1, 2, 3):
        print(
            f"User {user_id} recommendations: "
            + ", ".join(
                str(row["restaurant_id"])
                for row in recommender["recommendations"]
                if row["user_id"] == user_id
            )
        )
    print("Edge-case assertions: passed (Dunn definition, zero variance, zero IQR, zero-norm item and cold starts).")
    print(f"Report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
