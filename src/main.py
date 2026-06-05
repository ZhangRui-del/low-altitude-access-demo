"""Run the full low-altitude site selection and access-routing demo."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import pandas as pd

from evaluate import assign_to_nearest, evaluate_selection
from generate_demo_data import generate_demo_data
from road_graph import build_grid_road_graph, compute_access_distance_matrix, snap_points_to_graph
from site_selectors import graph_aware_greedy, score_top_k, spatial_diversity_greedy
from visualize import plot_layout_compare, plot_metrics_compare, plot_metrics_v0_2_compare, plot_road_graph_layout


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = ROOT / "figures"
MAIN_K = 10
EXPERIMENTS = {
    "experiment_k_8": 8,
    "experiment_k_10": 10,
    "experiment_k_12": 12,
}
DISTANCE_MODE = "graph_shortest_path"
SHORTEST_PATH_ALGORITHM = "dijkstra"


def main() -> None:
    for directory in (DATA_DIR, OUTPUTS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    demand, candidates = generate_demo_data(DATA_DIR)
    road_graph = build_grid_road_graph(rows=16, cols=16, perturbation=1.2, diagonal=False)
    demand = demand.copy()
    candidates = candidates.copy()
    demand["graph_node"] = snap_points_to_graph(demand, road_graph)
    candidates["graph_node"] = snap_points_to_graph(candidates, road_graph)

    all_selected_frames = []
    all_assignment_frames = []
    all_metric_rows = []

    for experiment_name, k in EXPERIMENTS.items():
        selected_frames, assignment_frames, metric_rows = _run_experiment(
            demand=demand,
            candidates=candidates,
            k=k,
            experiment_name=experiment_name,
            road_graph=road_graph,
        )
        all_selected_frames.extend(selected_frames)
        all_assignment_frames.extend(assignment_frames)
        all_metric_rows.extend(metric_rows)

    selected_all = pd.concat(all_selected_frames, ignore_index=True)
    assignments_all = pd.concat(all_assignment_frames, ignore_index=True)
    metrics_v0_2 = pd.DataFrame(all_metric_rows)

    main_experiment = f"experiment_k_{MAIN_K}"
    selected_main = selected_all[selected_all["experiment_name"] == main_experiment].copy()
    assignments_main = assignments_all[assignments_all["experiment_name"] == main_experiment].copy()
    metrics_main = metrics_v0_2[metrics_v0_2["experiment_name"] == main_experiment].copy()

    selected_main.to_csv(OUTPUTS_DIR / "selected_sites.csv", index=False)
    assignments_main.to_csv(OUTPUTS_DIR / "assignment.csv", index=False)
    metrics_main.to_csv(OUTPUTS_DIR / "metrics.csv", index=False)
    metrics_v0_2.to_csv(OUTPUTS_DIR / "metrics_v0_2.csv", index=False)

    plot_layout_compare(demand, candidates, selected_main, assignments_main, FIGURES_DIR / "layout_compare.png")
    plot_metrics_compare(metrics_main, FIGURES_DIR / "metrics_compare.png")
    plot_metrics_v0_2_compare(metrics_v0_2, FIGURES_DIR / "metrics_v0_2_compare.png")
    plot_road_graph_layout(road_graph, demand, candidates, selected_main, FIGURES_DIR / "road_graph_layout.png")

    print("Demo v0.2 completed.")
    print(f"Demand points: {len(demand)}")
    print(f"Candidate sites: {len(candidates)}")
    print(f"Road graph: {road_graph.number_of_nodes()} nodes, {road_graph.number_of_edges()} edges")
    print(metrics_v0_2.to_string(index=False))
    print(f"Outputs: {OUTPUTS_DIR}")
    print(f"Figures: {FIGURES_DIR}")


def _run_experiment(
    demand: pd.DataFrame,
    candidates: pd.DataFrame,
    k: int,
    experiment_name: str,
    road_graph,
) -> tuple[list[pd.DataFrame], list[pd.DataFrame], list[dict[str, float | str | int]]]:
    methods: dict[str, Callable[[], pd.DataFrame]] = {
        "score_top_k": lambda: score_top_k(candidates, k),
        "spatial_diversity_greedy": lambda: spatial_diversity_greedy(candidates, k),
        "graph_aware_greedy": lambda: graph_aware_greedy(candidates, demand, k),
    }

    selected_frames = []
    assignment_frames = []
    metric_rows = []

    for method, selector in methods.items():
        start = time.perf_counter()
        selected = selector().copy()
        distance_matrix = compute_access_distance_matrix(
            road_graph,
            demand["graph_node"].tolist(),
            selected["graph_node"].tolist(),
            algorithm=SHORTEST_PATH_ALGORITHM,
        )
        runtime_seconds = time.perf_counter() - start
        selected.insert(0, "experiment_name", experiment_name)
        selected.insert(1, "method", method)
        selected["distance_mode"] = DISTANCE_MODE

        assignment = assign_to_nearest(
            demand=demand,
            selected=selected,
            method=method,
            distance_matrix=distance_matrix,
            distance_mode=DISTANCE_MODE,
            experiment_name=experiment_name,
        )
        metrics = evaluate_selection(
            demand=demand,
            selected=selected,
            assignment=assignment,
            runtime_seconds=runtime_seconds,
            distance_matrix=distance_matrix,
            distance_mode=DISTANCE_MODE,
            experiment_name=experiment_name,
        )

        selected_frames.append(selected)
        assignment_frames.append(assignment)
        metric_rows.append(metrics)

    return selected_frames, assignment_frames, metric_rows


if __name__ == "__main__":
    main()
