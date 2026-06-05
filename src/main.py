"""Run the full low-altitude site selection and access-routing demo."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from evaluate import assign_to_nearest, evaluate_selection
from generate_demo_data import generate_demo_data
from site_selectors import graph_aware_greedy, score_top_k, spatial_diversity_greedy
from visualize import plot_layout_compare, plot_metrics_compare


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = ROOT / "figures"
K = 10


def main() -> None:
    for directory in (DATA_DIR, OUTPUTS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    demand, candidates = generate_demo_data(DATA_DIR)

    methods = {
        "score_top_k": lambda: score_top_k(candidates, K),
        "spatial_diversity_greedy": lambda: spatial_diversity_greedy(candidates, K),
        "graph_aware_greedy": lambda: graph_aware_greedy(candidates, demand, K),
    }

    selected_frames = []
    assignment_frames = []
    metric_rows = []

    for method, selector in methods.items():
        start = time.perf_counter()
        selected = selector().copy()
        runtime_seconds = time.perf_counter() - start
        selected.insert(0, "method", method)

        assignment = assign_to_nearest(demand, selected, method)
        metrics = evaluate_selection(demand, selected, assignment, runtime_seconds)

        selected_frames.append(selected)
        assignment_frames.append(assignment)
        metric_rows.append(metrics)

    selected_sites = pd.concat(selected_frames, ignore_index=True)
    assignments = pd.concat(assignment_frames, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)

    selected_sites.to_csv(OUTPUTS_DIR / "selected_sites.csv", index=False)
    assignments.to_csv(OUTPUTS_DIR / "assignment.csv", index=False)
    metrics.to_csv(OUTPUTS_DIR / "metrics.csv", index=False)

    plot_layout_compare(demand, candidates, selected_sites, assignments, FIGURES_DIR / "layout_compare.png")
    plot_metrics_compare(metrics, FIGURES_DIR / "metrics_compare.png")

    print("Demo completed.")
    print(f"Demand points: {len(demand)}")
    print(f"Candidate sites: {len(candidates)}")
    print(metrics.to_string(index=False))
    print(f"Outputs: {OUTPUTS_DIR}")
    print(f"Figures: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
