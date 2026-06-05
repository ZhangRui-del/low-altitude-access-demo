"""Generate reproducible synthetic demand points and candidate low-altitude sites."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_SEED = 20260605


def generate_demo_data(
    data_dir: str | Path = "data",
    n_demand: int = 240,
    n_candidates: int = 90,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create synthetic demand and candidate-site CSV files.

    The data is intentionally small and artificial. Demand is generated around
    several urban clusters; candidate scores combine nearby weighted demand,
    centrality, and a small reproducible noise term.
    """
    rng = np.random.default_rng(seed)
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    centers = np.array(
        [
            [18.0, 22.0],
            [35.0, 72.0],
            [62.0, 38.0],
            [78.0, 78.0],
            [52.0, 58.0],
        ]
    )
    cluster_prob = np.array([0.18, 0.2, 0.24, 0.17, 0.21])
    cluster_ids = rng.choice(len(centers), size=n_demand, p=cluster_prob)
    demand_xy = centers[cluster_ids] + rng.normal(0, 8.5, size=(n_demand, 2))
    demand_xy = np.clip(demand_xy, 0.0, 100.0)
    weights = rng.gamma(shape=2.2, scale=2.0, size=n_demand) + rng.uniform(0.5, 2.0, n_demand)

    demand = pd.DataFrame(
        {
            "id": [f"D{i:03d}" for i in range(n_demand)],
            "x": demand_xy[:, 0].round(4),
            "y": demand_xy[:, 1].round(4),
            "weight": weights.round(4),
        }
    )

    candidate_cluster_ids = rng.choice(len(centers), size=int(n_candidates * 0.75), p=cluster_prob)
    clustered_sites = centers[candidate_cluster_ids] + rng.normal(0, 13.0, size=(len(candidate_cluster_ids), 2))
    uniform_sites = rng.uniform(0, 100, size=(n_candidates - len(candidate_cluster_ids), 2))
    candidate_xy = np.vstack([clustered_sites, uniform_sites])
    candidate_xy = np.clip(candidate_xy, 0.0, 100.0)
    rng.shuffle(candidate_xy, axis=0)

    distances = _pairwise_distances(candidate_xy, demand_xy)
    catchment = np.exp(-distances / 18.0)
    demand_pull = catchment @ weights
    center_distance = np.linalg.norm(candidate_xy - np.array([50.0, 50.0]), axis=1)
    centrality = 1.0 - center_distance / np.sqrt(2 * 50.0**2)
    noise = rng.normal(0.0, 0.035, size=n_candidates)
    raw_score = 0.72 * _minmax(demand_pull) + 0.22 * centrality + 0.06 * noise
    base_score = _minmax(raw_score)

    candidates = pd.DataFrame(
        {
            "id": [f"C{i:03d}" for i in range(n_candidates)],
            "x": candidate_xy[:, 0].round(4),
            "y": candidate_xy[:, 1].round(4),
            "base_score": base_score.round(6),
        }
    )

    demand.to_csv(data_path / "demand_points.csv", index=False)
    candidates.to_csv(data_path / "candidate_sites.csv", index=False)
    return demand, candidates


def _pairwise_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)


def _minmax(values: np.ndarray) -> np.ndarray:
    min_value = float(values.min())
    max_value = float(values.max())
    if np.isclose(max_value, min_value):
        return np.ones_like(values)
    return (values - min_value) / (max_value - min_value)


if __name__ == "__main__":
    generate_demo_data()
