"""Item-based collaborative filtering for Part C."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


RATING_COLUMNS = ("user_id", "restaurant_id", "rating")


@dataclass
class ItemBasedRecommender:
    """User-mean-centred item-cosine model with the prescribed positive-neighbour rule."""

    user_ids: list[Any]
    restaurant_ids: list[Any]
    global_mean: float
    user_means: dict[Any, float]
    ratings: np.ndarray
    observed: np.ndarray
    centered_ratings: np.ndarray
    similarities: np.ndarray
    user_to_row: dict[Any, int]
    restaurant_to_col: dict[Any, int]

    @classmethod
    def fit(
        cls,
        ratings: pd.DataFrame,
        *,
        all_user_ids: Iterable[Any] | None = None,
        all_restaurant_ids: Iterable[Any] | None = None,
    ) -> "ItemBasedRecommender":
        missing = set(RATING_COLUMNS).difference(ratings.columns)
        if missing:
            raise ValueError(f"Rating data is missing required columns: {sorted(missing)}")
        if ratings.empty:
            raise ValueError("Cannot fit a recommender without observed ratings")

        data = ratings.loc[:, list(RATING_COLUMNS)].copy()
        data["rating"] = pd.to_numeric(data["rating"], errors="raise")
        if data.isna().any().any() or not np.isfinite(data["rating"].to_numpy(dtype=float)).all():
            raise ValueError("Training ratings must be present and finite")
        if data.duplicated(["user_id", "restaurant_id"]).any():
            raise ValueError("Each user-restaurant pair must have at most one observed rating")

        users = set(data["user_id"].tolist())
        restaurants = set(data["restaurant_id"].tolist())
        if all_user_ids is not None:
            users.update(all_user_ids)
        if all_restaurant_ids is not None:
            restaurants.update(all_restaurant_ids)
        user_ids = sorted(users)
        restaurant_ids = sorted(restaurants)
        user_to_row = {user_id: index for index, user_id in enumerate(user_ids)}
        restaurant_to_col = {
            restaurant_id: index for index, restaurant_id in enumerate(restaurant_ids)
        }

        global_mean = float(data["rating"].mean())
        user_means = {
            user_id: float(group["rating"].mean())
            for user_id, group in data.groupby("user_id", sort=False)
        }
        rating_matrix = np.zeros((len(user_ids), len(restaurant_ids)), dtype=float)
        observed = np.zeros_like(rating_matrix, dtype=bool)
        centered = np.zeros_like(rating_matrix, dtype=float)
        for row in data.itertuples(index=False):
            user_id = row.user_id
            restaurant_id = row.restaurant_id
            user_index = user_to_row[user_id]
            restaurant_index = restaurant_to_col[restaurant_id]
            value = float(row.rating)
            rating_matrix[user_index, restaurant_index] = value
            observed[user_index, restaurant_index] = True
            centered[user_index, restaurant_index] = value - user_means[user_id]

        column_norms = np.linalg.norm(centered, axis=0)
        normalized = np.divide(
            centered,
            column_norms[np.newaxis, :],
            out=np.zeros_like(centered),
            where=column_norms[np.newaxis, :] > 0.0,
        )
        similarities = normalized.T @ normalized
        similarities = np.clip(similarities, -1.0, 1.0)
        similarities = np.nan_to_num(similarities, nan=0.0, posinf=0.0, neginf=0.0)
        if not np.isfinite(similarities).all():
            raise ArithmeticError("Item similarities contain non-finite values")

        return cls(
            user_ids=user_ids,
            restaurant_ids=restaurant_ids,
            global_mean=global_mean,
            user_means=user_means,
            ratings=rating_matrix,
            observed=observed,
            centered_ratings=centered,
            similarities=similarities,
            user_to_row=user_to_row,
            restaurant_to_col=restaurant_to_col,
        )

    def predict(self, user_id: Any, restaurant_id: Any, *, max_neighbours: int = 10) -> float:
        """Predict from at most ten positively similar restaurants rated by the user."""
        if max_neighbours < 1:
            raise ValueError("max_neighbours must be positive")
        if user_id not in self.user_to_row:
            return self.global_mean
        if restaurant_id not in self.restaurant_to_col:
            return self.user_means.get(user_id, self.global_mean)

        user_index = self.user_to_row[user_id]
        item_index = self.restaurant_to_col[restaurant_id]
        user_mean = self.user_means.get(user_id, self.global_mean)
        rated_items = np.flatnonzero(self.observed[user_index])
        candidates = [
            int(neighbour_index)
            for neighbour_index in rated_items
            if self.similarities[item_index, neighbour_index] > 0.0
        ]
        candidates.sort(
            key=lambda neighbour_index: (
                -float(self.similarities[item_index, neighbour_index]),
                self.restaurant_ids[neighbour_index],
            )
        )
        neighbours = candidates[:max_neighbours]
        denominator = sum(
            abs(float(self.similarities[item_index, index])) for index in neighbours
        )
        if not neighbours or denominator == 0.0:
            return float(user_mean)
        numerator = sum(
            float(self.similarities[item_index, index])
            * float(self.centered_ratings[user_index, index])
            for index in neighbours
        )
        return float(user_mean + numerator / denominator)


def analyze_recommender(interactions: pd.DataFrame) -> dict[str, Any]:
    """Evaluate a seeded 80/20 item-based model, then refit for top-five lists."""
    missing = set(RATING_COLUMNS).difference(interactions.columns)
    if missing:
        raise ValueError(f"interactions.csv is missing required columns: {sorted(missing)}")
    if interactions.empty or interactions.loc[:, list(RATING_COLUMNS)].isna().any().any():
        raise ValueError("interactions.csv must contain non-missing ratings")
    data = interactions.loc[:, list(RATING_COLUMNS)].copy()
    data["rating"] = pd.to_numeric(data["rating"], errors="raise")
    if not np.isfinite(data["rating"].to_numpy(dtype=float)).all():
        raise ValueError("interactions.csv ratings must be finite")
    if data.duplicated(["user_id", "restaurant_id"]).any():
        raise ValueError("interactions.csv contains duplicate user-restaurant rating pairs")

    user_ids = sorted(data["user_id"].unique().tolist())
    restaurant_ids = sorted(data["restaurant_id"].unique().tolist())
    observed_count = int(len(data))
    matrix_cells = len(user_ids) * len(restaurant_ids)
    if matrix_cells == 0:
        raise ValueError("The user-restaurant rating matrix has no cells")
    sparsity = 1.0 - observed_count / matrix_cells

    training, test = train_test_split(data, test_size=0.2, random_state=42)
    training = training.reset_index(drop=True)
    test = test.reset_index(drop=True)
    fitted_training = ItemBasedRecommender.fit(
        training,
        all_user_ids=user_ids,
        all_restaurant_ids=restaurant_ids,
    )
    global_predictions = np.full(len(test), fitted_training.global_mean, dtype=float)
    item_predictions = np.asarray(
        [
            fitted_training.predict(row.user_id, row.restaurant_id)
            for row in test.itertuples(index=False)
        ],
        dtype=float,
    )
    actual = test["rating"].to_numpy(dtype=float)
    global_rmse = float(np.sqrt(np.mean(np.square(actual - global_predictions))))
    item_rmse = float(np.sqrt(np.mean(np.square(actual - item_predictions))))
    if not np.isfinite([global_rmse, item_rmse]).all():
        raise ArithmeticError("Recommender evaluation produced non-finite RMSE")

    full_model = ItemBasedRecommender.fit(
        data,
        all_user_ids=user_ids,
        all_restaurant_ids=restaurant_ids,
    )
    recommendations: list[dict[str, Any]] = []
    for user_id in (1, 2, 3):
        if user_id not in full_model.user_to_row:
            raise AssertionError(f"User {user_id} is not present in interactions.csv")
        row_index = full_model.user_to_row[user_id]
        already_rated = set(
            full_model.restaurant_ids[index]
            for index in np.flatnonzero(full_model.observed[row_index])
        )
        candidates = [
            restaurant_id
            for restaurant_id in restaurant_ids
            if restaurant_id not in already_rated
        ]
        ranked = [
            (restaurant_id, full_model.predict(user_id, restaurant_id))
            for restaurant_id in candidates
        ]
        ranked.sort(key=lambda item: (-round(float(item[1]), 6), item[0]))
        if len(ranked) < 5:
            raise AssertionError(f"User {user_id} has fewer than five unrated restaurants")
        recommendations.extend(
            {
                "user_id": user_id,
                "restaurant_id": restaurant_id,
                "predicted_rating": float(predicted_rating),
                "rank": rank,
            }
            for rank, (restaurant_id, predicted_rating) in enumerate(ranked[:5], start=1)
        )

    assert fitted_training.observed.sum() == len(training)
    assert full_model.observed.sum() == len(data)
    assert len(test) + len(training) == len(data)
    assert len(recommendations) == 15
    return {
        "ratings_rows": observed_count,
        "user_count": int(len(user_ids)),
        "restaurant_count": int(len(restaurant_ids)),
        "matrix_cells": int(matrix_cells),
        "sparsity": float(sparsity),
        "training_rows": int(len(training)),
        "test_rows": int(len(test)),
        "split_seed": 42,
        "global_training_mean": fitted_training.global_mean,
        "global_mean_rmse": global_rmse,
        "item_based_rmse": item_rmse,
        "item_based_better": bool(item_rmse < global_rmse),
        "max_neighbours": 10,
        "similarity_definition": "Cosine similarity between columns of the mean-centred training matrix; missing entries are zero.",
        "prediction_rule": (
            "User mean + sum(similarity * user's centred rating) / sum(abs(similarity)) "
            "over the up-to-10 highest-similarity positive neighbours; ties use smaller restaurant_id."
        ),
        "recommendations": recommendations,
    }
