"""Visualization helpers for demo outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHOD_LABELS = {
    "score_top_k": "Score top-K",
    "spatial_diversity_greedy": "Spatial diversity",
    "graph_aware_greedy": "Graph-aware greedy",
}


def plot_layout_compare(
    demand: pd.DataFrame,
    candidates: pd.DataFrame,
    selected_sites: pd.DataFrame,
    assignments: pd.DataFrame,
    output_path: str | Path = "figures/layout_compare.png",
) -> None:
    methods = list(METHOD_LABELS.keys())
    fig, axes = plt.subplots(1, len(methods), figsize=(17, 5.5), sharex=True, sharey=True)
    weight_sizes = _weight_sizes(demand)

    for ax, method in zip(axes, methods):
        method_selected = selected_sites[selected_sites["method"] == method]
        method_assignment = assignments[assignments["method"] == method]
        covered = method_assignment["covered"].to_numpy(bool)

        ax.scatter(candidates["x"], candidates["y"], s=18, c="#d8d8d8", label="candidate", alpha=0.55)
        ax.scatter(demand.loc[~covered, "x"], demand.loc[~covered, "y"], s=weight_sizes[~covered], c="#d95f02", alpha=0.35, label="uncovered demand")
        ax.scatter(demand.loc[covered, "x"], demand.loc[covered, "y"], s=weight_sizes[covered], c="#4c78a8", alpha=0.32, label="covered demand")
        ax.scatter(method_selected["x"], method_selected["y"], s=110, c="#111111", marker="*", edgecolors="white", linewidths=0.7, label="selected site")
        ax.set_title(METHOD_LABELS[method])
        ax.set_xlim(-3, 103)
        ax.set_ylim(-3, 103)
        ax.grid(alpha=0.18)
        ax.set_aspect("equal", adjustable="box")

    axes[0].set_ylabel("Y coordinate")
    for ax in axes:
        ax.set_xlabel("X coordinate")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Low-altitude Site Selection and Graph-based Access Assignment", fontsize=14)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    _save(fig, output_path)


def plot_metrics_compare(metrics: pd.DataFrame, output_path: str | Path = "figures/metrics_compare.png") -> None:
    metrics_to_plot = [
        "coverage_rate",
        "avg_access_distance",
        "weighted_access_cost",
        "spatial_dispersion",
        "service_redundancy",
        "runtime_seconds",
    ]
    labels = [METHOD_LABELS.get(method, method) for method in metrics["method"]]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    colors = ["#2f6f73", "#c47f2c", "#5969a6"]

    for ax, metric in zip(axes, metrics_to_plot):
        values = metrics[metric].to_numpy(float)
        ax.bar(labels, values, color=colors, alpha=0.88)
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=0.2)
        for i, value in enumerate(values):
            ax.text(i, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Main Experiment Metrics", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, output_path)


def plot_metrics_v0_2_compare(metrics: pd.DataFrame, output_path: str | Path = "figures/metrics_v0_2_compare.png") -> None:
    """Plot multi-K experiment comparison for v0.2."""
    metrics_to_plot = ["coverage_rate", "weighted_access_cost", "spatial_dispersion", "service_redundancy"]
    methods = list(METHOD_LABELS.keys())
    experiments = list(metrics["experiment_name"].drop_duplicates())
    x = np.arange(len(experiments))
    width = 0.24

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes = axes.flatten()
    colors = ["#2f6f73", "#c47f2c", "#5969a6"]

    for ax, metric in zip(axes, metrics_to_plot):
        for offset, method in enumerate(methods):
            method_rows = metrics[metrics["method"] == method].set_index("experiment_name")
            values = [float(method_rows.loc[exp, metric]) for exp in experiments]
            ax.plot(x, values, marker="o", linewidth=2.0, color=colors[offset], label=METHOD_LABELS[method])
        ax.set_title(metric)
        ax.set_xticks(x)
        ax.set_xticklabels(experiments, rotation=15)
        ax.grid(alpha=0.22)

    axes[0].legend(loc="best", frameon=False)
    fig.suptitle("v0.2 Multi-K Graph Shortest-path Experiment Comparison", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, output_path)


def plot_road_graph_layout(
    graph,
    demand: pd.DataFrame,
    candidates: pd.DataFrame,
    selected_sites: pd.DataFrame,
    output_path: str | Path = "figures/road_graph_layout.png",
) -> None:
    """Show simulated road graph with demand, candidates, and main selected sites."""
    fig, ax = plt.subplots(figsize=(8.5, 8))

    for source, target in graph.edges:
        sx, sy = graph.nodes[source]["x"], graph.nodes[source]["y"]
        tx, ty = graph.nodes[target]["x"], graph.nodes[target]["y"]
        ax.plot([sx, tx], [sy, ty], color="#c7c7c7", linewidth=0.6, alpha=0.65, zorder=1)

    weight_sizes = _weight_sizes(demand)
    ax.scatter(demand["x"], demand["y"], s=weight_sizes, c="#4c78a8", alpha=0.24, label="demand", zorder=2)
    ax.scatter(candidates["x"], candidates["y"], s=18, c="#8a8a8a", alpha=0.5, label="candidate", zorder=3)

    for method, marker, color in [
        ("score_top_k", "*", "#111111"),
        ("spatial_diversity_greedy", "P", "#c47f2c"),
        ("graph_aware_greedy", "X", "#2f6f73"),
    ]:
        rows = selected_sites[selected_sites["method"] == method]
        ax.scatter(rows["x"], rows["y"], s=95, marker=marker, c=color, edgecolors="white", linewidths=0.6, label=METHOD_LABELS[method], zorder=4)

    ax.set_title("Simulated Road Graph and Main Experiment Sites")
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("X coordinate")
    ax.set_ylabel("Y coordinate")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.18)
    ax.legend(loc="upper left", frameon=True, fontsize=8)
    fig.tight_layout()
    _save(fig, output_path)


def _weight_sizes(demand: pd.DataFrame) -> pd.Series:
    spread = demand["weight"].max() - demand["weight"].min()
    if np.isclose(spread, 0.0):
        return pd.Series(np.full(len(demand), 22.0), index=demand.index)
    return 10 + 32 * (demand["weight"] - demand["weight"].min()) / spread


def _save(fig: plt.Figure, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
