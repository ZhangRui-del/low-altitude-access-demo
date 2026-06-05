"""Lightweight site-selection heuristics for the demo."""


import numpy as np
import pandas as pd


DEFAULT_K = 10


def score_top_k(candidates: pd.DataFrame, k: int = DEFAULT_K) -> pd.DataFrame:
    """Select the K candidates with the highest base score."""
    return candidates.sort_values("base_score", ascending=False).head(k).copy()


def spatial_diversity_greedy(candidates: pd.DataFrame, k: int = DEFAULT_K) -> pd.DataFrame:
    """Greedy selection balancing site score and distance from selected sites."""
    work = candidates.reset_index(drop=True).copy()
    xy = work[["x", "y"]].to_numpy(float)
    scores = work["base_score"].to_numpy(float)
    selected: list[int] = []
    remaining = set(range(len(work)))

    first = int(np.argmax(scores))
    selected.append(first)
    remaining.remove(first)

    while len(selected) < min(k, len(work)):
        selected_xy = xy[selected]
        best_idx = None
        best_value = -np.inf
        for idx in remaining:
            min_distance = np.min(np.linalg.norm(xy[idx] - selected_xy, axis=1))
            distance_score = min_distance / np.sqrt(100.0**2 + 100.0**2)
            value = 0.62 * scores[idx] + 0.38 * distance_score
            if value > best_value:
                best_value = value
                best_idx = idx
        selected.append(int(best_idx))
        remaining.remove(int(best_idx))

    return work.iloc[selected].copy()


def graph_aware_greedy(
    candidates: pd.DataFrame,
    demand: pd.DataFrame,
    k: int = DEFAULT_K,
    coverage_radius: float = 16.0,
    neighbor_radius: float = 22.0,
) -> pd.DataFrame:
    """Select sites using demand coverage plus a light candidate-neighborhood penalty.

    This is graph-aware in a deliberately small-demo sense: candidate-candidate
    proximity forms a local graph, and already selected neighbors reduce a site's
    marginal value to avoid redundant adjacent pads.
    """
    work = candidates.reset_index(drop=True).copy()
    candidate_xy = work[["x", "y"]].to_numpy(float)
    demand_xy = demand[["x", "y"]].to_numpy(float)
    weights = demand["weight"].to_numpy(float)
    scores = work["base_score"].to_numpy(float)

    cd = _pairwise_distances(candidate_xy, demand_xy)
    coverage_strength = np.clip(1.0 - cd / coverage_radius, 0.0, 1.0)
    candidate_graph = _pairwise_distances(candidate_xy, candidate_xy) <= neighbor_radius
    np.fill_diagonal(candidate_graph, False)

    covered_strength = np.zeros(len(demand), dtype=float)
    selected: list[int] = []
    remaining = set(range(len(work)))

    while len(selected) < min(k, len(work)):
        best_idx = None
        best_value = -np.inf
        for idx in remaining:
            marginal_strength = np.maximum(coverage_strength[idx] - covered_strength, 0.0)
            marginal_coverage = float(marginal_strength @ weights) / float(weights.sum())
            graph_penalty = 0.0
            if selected:
                graph_penalty = float(candidate_graph[idx, selected].sum()) / max(1, len(selected))
            value = 0.55 * marginal_coverage + 0.35 * scores[idx] - 0.10 * graph_penalty
            if value > best_value:
                best_value = value
                best_idx = idx
        selected.append(int(best_idx))
        remaining.remove(int(best_idx))
        covered_strength = np.maximum(covered_strength, coverage_strength[int(best_idx)])

    return work.iloc[selected].copy()


def _pairwise_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
