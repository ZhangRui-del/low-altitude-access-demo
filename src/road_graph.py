"""Lightweight road-network construction and shortest-path utilities."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Literal

import networkx as nx
import numpy as np
import pandas as pd


NodeId = tuple[int, int]
Algorithm = Literal["dijkstra", "astar"]


def build_grid_road_graph(
    width: float = 100.0,
    height: float = 100.0,
    rows: int = 16,
    cols: int = 16,
    perturbation: float = 1.2,
    diagonal: bool = False,
    seed: int = 20260605,
) -> nx.Graph:
    """Build a reproducible perturbed grid graph with Euclidean edge costs."""
    rng = np.random.default_rng(seed)
    graph = nx.Graph()
    x_values = np.linspace(0.0, width, cols)
    y_values = np.linspace(0.0, height, rows)

    for row, y in enumerate(y_values):
        for col, x in enumerate(x_values):
            is_boundary = row in (0, rows - 1) or col in (0, cols - 1)
            dx, dy = (0.0, 0.0) if is_boundary else rng.normal(0.0, perturbation, size=2)
            graph.add_node((row, col), x=float(np.clip(x + dx, 0.0, width)), y=float(np.clip(y + dy, 0.0, height)))

    directions = [(1, 0), (0, 1)]
    if diagonal:
        directions.extend([(1, 1), (1, -1)])

    for row in range(rows):
        for col in range(cols):
            for d_row, d_col in directions:
                other = (row + d_row, col + d_col)
                if 0 <= other[0] < rows and 0 <= other[1] < cols:
                    _add_weighted_edge(graph, (row, col), other, rng)

    return graph


def snap_points_to_graph(points: pd.DataFrame, graph: nx.Graph) -> pd.Series:
    """Return nearest graph node for each point in a DataFrame with x/y columns."""
    point_xy = points[["x", "y"]].to_numpy(float)
    nodes = list(graph.nodes)
    node_xy = np.array([[graph.nodes[node]["x"], graph.nodes[node]["y"]] for node in nodes], dtype=float)
    distances = np.linalg.norm(point_xy[:, None, :] - node_xy[None, :, :], axis=2)
    nearest = np.argmin(distances, axis=1)
    return pd.Series([nodes[idx] for idx in nearest], index=points.index, name="graph_node")


def compute_shortest_path_distance(
    graph: nx.Graph,
    source: Hashable,
    target: Hashable,
    algorithm: Algorithm = "dijkstra",
) -> float:
    """Compute one shortest-path distance with Dijkstra or A*."""
    if source == target:
        return 0.0
    if algorithm == "dijkstra":
        return float(nx.shortest_path_length(graph, source, target, weight="weight", method="dijkstra"))
    if algorithm == "astar":
        return float(nx.astar_path_length(graph, source, target, heuristic=lambda a, b: _heuristic(graph, a, b), weight="weight"))
    raise ValueError(f"Unsupported shortest-path algorithm: {algorithm}")


def compute_access_distance_matrix(
    graph: nx.Graph,
    demand_nodes: Iterable[Hashable],
    site_nodes: Iterable[Hashable],
    algorithm: Algorithm = "dijkstra",
) -> np.ndarray:
    """Compute demand-to-site network distance matrix."""
    demand_list = list(demand_nodes)
    site_list = list(site_nodes)
    distances = np.zeros((len(demand_list), len(site_list)), dtype=float)

    if algorithm == "dijkstra":
        unique_sources = set(demand_list)
        lengths_by_source = {
            source: nx.single_source_dijkstra_path_length(graph, source, weight="weight")
            for source in unique_sources
        }
        for i, source in enumerate(demand_list):
            lengths = lengths_by_source[source]
            for j, target in enumerate(site_list):
                distances[i, j] = float(lengths.get(target, np.inf))
        return distances

    if algorithm == "astar":
        for i, source in enumerate(demand_list):
            for j, target in enumerate(site_list):
                distances[i, j] = compute_shortest_path_distance(graph, source, target, algorithm="astar")
        return distances

    raise ValueError(f"Unsupported shortest-path algorithm: {algorithm}")


def _add_weighted_edge(graph: nx.Graph, source: NodeId, target: NodeId, rng: np.random.Generator) -> None:
    sx, sy = graph.nodes[source]["x"], graph.nodes[source]["y"]
    tx, ty = graph.nodes[target]["x"], graph.nodes[target]["y"]
    euclidean = float(np.hypot(sx - tx, sy - ty))
    cost_factor = float(rng.uniform(1.0, 1.18))
    graph.add_edge(source, target, weight=euclidean * cost_factor, euclidean=euclidean)


def _heuristic(graph: nx.Graph, source: Hashable, target: Hashable) -> float:
    sx, sy = graph.nodes[source]["x"], graph.nodes[source]["y"]
    tx, ty = graph.nodes[target]["x"], graph.nodes[target]["y"]
    return float(np.hypot(sx - tx, sy - ty))
