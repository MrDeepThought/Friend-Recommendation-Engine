"""Structural node features, the GNN input (spec 03, section 4.1).

Values are returned with their heavy tails already compressed by a logarithm.
Standardisation with training statistics happens in :mod:`fblp.features.store`.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import igraph as ig
import numpy as np
import pandas as pd
import scipy.sparse as sp

from fblp.features.graph_ops import (
    SplitGraph,
    personalized_pagerank,
    select_anchors,
    transition_matrix,
)

ANCHOR_GROUP = "anchor_ppr"  # expands to anchor_ppr_1 .. anchor_ppr_K
_LOG_EPS = 1e-8


@dataclass(frozen=True)
class AnchorParams:
    """Personalised PageRank from a few landmark nodes."""

    n_anchors: int = 8
    alpha: float = 0.15
    tol: float = 1e-8
    max_iter: int = 100


def _reciprocity(graph: SplitGraph) -> np.ndarray:
    """Share of each node's out-edges that are returned (0 without out-edges)."""
    returned = graph.adj.multiply(graph.adj_t).sum(axis=1)
    return np.divide(
        returned, graph.out_degree, out=np.zeros(graph.num_nodes), where=graph.out_degree > 0
    )


def _undirected_igraph(graph: SplitGraph) -> ig.Graph:
    upper = sp.triu(graph.adj_und, k=1).tocoo()
    return ig.Graph(n=graph.num_nodes, edges=np.column_stack([upper.row, upper.col]))


def _clustering(graph: SplitGraph) -> np.ndarray:
    return np.asarray(_undirected_igraph(graph).transitivity_local_undirected(mode="zero"))


def _core_number(graph: SplitGraph) -> np.ndarray:
    return np.log1p(np.asarray(_undirected_igraph(graph).coreness(), dtype=np.float64))


def _log_average_neighbour_degree(graph: SplitGraph) -> np.ndarray:
    summed = graph.adj_und @ graph.total_degree.astype(np.float64)
    mean = np.divide(
        summed, graph.und_degree, out=np.zeros(graph.num_nodes), where=graph.und_degree > 0
    )
    return np.log1p(mean)


# PageRank and HITS scores are multiplied by N, so that 1 means "average" at any graph size.
NODE_FEATURES: dict[str, Callable[[SplitGraph], np.ndarray]] = {
    "log_in_deg": lambda g: np.log1p(g.in_degree),
    "log_out_deg": lambda g: np.log1p(g.out_degree),
    "reciprocity": _reciprocity,
    "is_isolated": lambda g: (g.total_degree == 0).astype(np.float64),
    "pagerank": lambda g: np.log1p(g.num_nodes * g.pagerank),
    "katz": lambda g: np.log(g.katz_unnormalised / g.params.katz_beta),
    "hub": lambda g: np.log1p(g.num_nodes * g.hubs),
    "authority": lambda g: np.log1p(g.num_nodes * g.authorities),
    "clustering": _clustering,
    "core_number": _core_number,
    "log_avg_nbr_deg": _log_average_neighbour_degree,
}


def node_feature_names(enabled: Sequence[str], n_anchors: int) -> list[str]:
    """Return the column names for a list of enabled features.

    Args:
        enabled: Names from ``NODE_FEATURES``, plus optionally ``"anchor_ppr"``.
        n_anchors: Number of columns ``anchor_ppr`` expands to.

    Raises:
        ValueError: If the list is empty, repeats a name or holds an unknown one.
    """
    unknown = [n for n in enabled if n != ANCHOR_GROUP and n not in NODE_FEATURES]
    if unknown:
        known = [*NODE_FEATURES, ANCHOR_GROUP]
        raise ValueError(f"Unknown node features {unknown}; choose from {known}")
    if not enabled or len(set(enabled)) != len(enabled):
        raise ValueError("The node feature list must be non-empty and without repeats")
    names: list[str] = []
    for name in enabled:
        if name == ANCHOR_GROUP:
            names += [f"{ANCHOR_GROUP}_{i}" for i in range(1, n_anchors + 1)]
        else:
            names.append(name)
    return names


def choose_anchors(graph: SplitGraph, params: AnchorParams) -> np.ndarray:
    """Return the anchor nodes: the top-PageRank nodes. Call it on the training graph only."""
    return select_anchors(graph.pagerank, params.n_anchors)


def anchor_ppr(graph: SplitGraph, anchors: np.ndarray, params: AnchorParams) -> np.ndarray:
    """Return ``log(1e-8 + ppr)`` of every node as seen from each anchor, ``[N, K]``."""
    walk, dangling = transition_matrix(graph.adj)
    scores = personalized_pagerank(
        walk, dangling, anchors, params.alpha, params.max_iter, params.tol
    )
    return np.log(_LOG_EPS + scores)


def compute_node_features(
    graph: SplitGraph,
    enabled: Sequence[str],
    anchors: np.ndarray,
    params: AnchorParams | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute the enabled node features of one graph.

    Args:
        graph: The split's message-passing graph.
        enabled: Feature names (see :func:`node_feature_names`).
        anchors: Anchor nodes chosen on the training graph. Used by ``anchor_ppr``.
        params: Anchor PageRank settings.

    Returns:
        A ``[N, F]`` table, unstandardised, and the seconds spent on each feature. Shared
        work is counted for the first feature that needs it.

    Raises:
        ValueError: On unknown names, or if a feature isn't finite.
    """
    params = params or AnchorParams()
    names = node_feature_names(enabled, len(anchors))
    columns: dict[str, np.ndarray] = {}
    timings: dict[str, float] = {}
    for feature in enabled:
        start = time.perf_counter()
        if feature == ANCHOR_GROUP:
            scores = anchor_ppr(graph, anchors, params)
            for i in range(len(anchors)):
                columns[f"{ANCHOR_GROUP}_{i + 1}"] = scores[:, i]
        else:
            columns[feature] = np.asarray(NODE_FEATURES[feature](graph), dtype=np.float64)
        timings[feature] = round(time.perf_counter() - start, 3)
    table = pd.DataFrame(columns, columns=names)
    bad = [name for name in names if not np.isfinite(table[name].to_numpy()).all()]
    if bad:
        raise ValueError(f"Non-finite node features: {bad}")
    return table, timings
