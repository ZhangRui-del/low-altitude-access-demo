"""Evaluation utilities for selected low-altitude access sites."""

from __future__ import annotations

import numpy as np
import pandas as pd


COVERAGE_RADIUS = 16.0


def assign_to_nearest(
    demand: pd.DataFrame,
    selected: pd.DataFrame,
    method: str,
    distance_matrix: np.ndarray | None = None,
    distance_mode: str = "euclidean",
    experiment_name: str = "experiment_k_10",
) -> pd.DataFrame:
    """Assign each demand point to its nearest selected site."""
    if distance_matrix is None:
        demand_xy = demand[["x", "y"]].to_numpy(float)
        site_xy = selected[["x", "y"]].to_numpy(float)
        distances = np.linalg.norm(demand_xy[:, None, :] - site_xy[None, :, :], axis=2)
    else:
        distances = np.asarray(distance_matrix, dtype=float)

    nearest_idx = np.argmin(distances, axis=1)
    assigned = demand.copy()
    assigned["experiment_name"] = experiment_name
    assigned["method"] = method
    assigned["distance_mode"] = distance_mode
    assigned["assigned_site_id"] = selected.iloc[nearest_idx]["id"].to_numpy()
    assigned["access_distance"] = distances[np.arange(len(demand)), nearest_idx]
    assigned["covered"] = assigned["access_distance"] <= COVERAGE_RADIUS
    return assigned


def evaluate_selection(
    demand: pd.DataFrame,
    selected: pd.DataFrame,
    assignment: pd.DataFrame,
    runtime_seconds: float,
    coverage_radius: float = COVERAGE_RADIUS,
    distance_matrix: np.ndarray | None = None,
    distance_mode: str = "euclidean",
    experiment_name: str = "experiment_k_10",
) -> dict[str, float | str | int]:
    weights = demand["weight"].to_numpy(float)
    distances = assignment["access_distance"].to_numpy(float)
    selected_xy = selected[["x", "y"]].to_numpy(float)
    demand_xy = demand[["x", "y"]].to_numpy(float)

    coverage_rate = float(np.average(distances <= coverage_radius, weights=weights))
    avg_access_distance = float(np.mean(distances))
    weighted_access_cost = float(np.average(distances, weights=weights))
    spatial_dispersion = _mean_pairwise_distance(selected_xy)

    if distance_matrix is None:
        coverage_distances = np.linalg.norm(demand_xy[:, None, :] - selected_xy[None, :, :], axis=2)
    else:
        coverage_distances = np.asarray(distance_matrix, dtype=float)
    coverage_matrix = coverage_distances <= coverage_radius
    covered_counts = coverage_matrix.sum(axis=1)
    covered_mask = covered_counts > 0
    service_redundancy = float(covered_counts[covered_mask].mean()) if covered_mask.any() else 0.0

    return {
        "experiment_name": experiment_name,
        "method": str(assignment["method"].iloc[0]),
        "distance_mode": distance_mode,
        "selected_count": int(len(selected)),
        "coverage_rate": round(coverage_rate, 6),
        "avg_access_distance": round(avg_access_distance, 6),
        "weighted_access_cost": round(weighted_access_cost, 6),
        "spatial_dispersion": round(spatial_dispersion, 6),
        "service_redundancy": round(service_redundancy, 6),
        "runtime_seconds": round(float(runtime_seconds), 6),
    }


def _mean_pairwise_distance(xy: np.ndarray) -> float:
    if len(xy) < 2:
        return 0.0
    distances = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    upper = distances[np.triu_indices(len(xy), k=1)]
    return float(upper.mean())
