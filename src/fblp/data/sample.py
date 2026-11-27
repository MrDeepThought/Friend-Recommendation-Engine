"""Graph sampling (snowball BFS) and the small CSR helpers the data pipeline shares."""

import logging
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data

logger = logging.getLogger(__name__)

MODES = ("none", "snowball")


def build_csr(edge_index: torch.Tensor, num_nodes: int, undirected: bool = False) -> sp.csr_array:
    """Return the adjacency pattern of a graph as CSR.

    Row ``u`` lists, sorted and without duplicates, the out-neighbours of ``u`` or, with
    ``undirected=True``, every node linked to ``u`` in either direction.

    Args:
        edge_index: ``[2, E]`` directed edges.
        num_nodes: Number of nodes.
        undirected: Whether to ignore edge direction.
    """
    src, dst = edge_index.numpy()
    if undirected:
        src, dst = np.concatenate([src, dst]), np.concatenate([dst, src])
    values = np.ones(src.size, dtype=np.int8)
    adjacency = sp.coo_array((values, (src, dst)), shape=(num_nodes, num_nodes)).tocsr()
    adjacency.sum_duplicates()
    adjacency.sort_indices()
    return adjacency


def graph_stats(edge_index: torch.Tensor, num_nodes: int) -> dict[str, float | int]:
    """Return node and edge counts, mean total degree and the share of isolated nodes."""
    num_edges = int(edge_index.size(1))
    touched = int(torch.unique(edge_index).numel())
    return {
        "num_nodes": int(num_nodes),
        "num_edges": num_edges,
        "mean_degree": 2 * num_edges / num_nodes if num_nodes else 0.0,
        "isolated_share": (num_nodes - touched) / num_nodes if num_nodes else 0.0,
    }


def _bfs_nodes(
    adjacency: sp.csr_array,
    n_nodes: int,
    n_seeds: int,
    max_neighbors: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Breadth-first search with a per-node cap on expanded neighbours, one level at a time."""
    indptr, indices = adjacency.indptr, adjacency.indices
    total_nodes = adjacency.shape[0]
    visited = np.zeros(total_nodes, dtype=bool)
    frontier = rng.choice(total_nodes, size=min(n_seeds, n_nodes, total_nodes), replace=False)
    visited[frontier] = True
    count = frontier.size

    while count < n_nodes and frontier.size:
        starts = indptr[frontier].astype(np.int64)
        degrees = indptr[frontier + 1].astype(np.int64) - starts
        total = int(degrees.sum())
        if total == 0:
            break
        # Every (frontier node, neighbour) slot, grouped by frontier node.
        owner = np.repeat(np.arange(frontier.size), degrees)
        rank = np.arange(total) - np.repeat(np.cumsum(degrees) - degrees, degrees)
        neighbours = indices[starts[owner] + rank]
        # Shuffle inside each group, then keep the first ``max_neighbors`` of each.
        shuffled = neighbours[np.lexsort((rng.random(total), owner))]
        chosen = shuffled[rank < max_neighbors]

        frontier = np.unique(chosen[~visited[chosen]])
        if frontier.size > n_nodes - count:
            frontier = rng.choice(frontier, size=n_nodes - count, replace=False)
        visited[frontier] = True
        count += frontier.size

    return np.flatnonzero(visited)


def snowball_sample(
    data: Data, n_nodes: int, n_seeds: int, max_neighbors: int, seed: int
) -> tuple[Data, np.ndarray]:
    """Take a node-induced subgraph around random seeds, found by BFS on the undirected view.

    The result is deliberately structurally biased: it is denser than the full graph.

    Args:
        data: The directed graph to sample from.
        n_nodes: Maximum number of nodes in the sample.
        n_seeds: Number of uniformly random start nodes.
        max_neighbors: Random neighbours expanded per node, which limits hub dominance.
        seed: Random seed.

    Returns:
        The subgraph (directed edges kept, nodes relabelled to ``0..n-1``) and the old ID
        of every new node.

    Raises:
        ValueError: If a size argument isn't positive.
    """
    if min(n_nodes, n_seeds, max_neighbors) < 1:
        raise ValueError("n_nodes, n_seeds and max_neighbors must all be positive")
    rng = np.random.default_rng(seed)
    adjacency = build_csr(data.edge_index, data.num_nodes, undirected=True)
    nodes = _bfs_nodes(adjacency, n_nodes, n_seeds, max_neighbors, rng)
    if nodes.size < min(n_nodes, data.num_nodes):
        logger.warning(
            "Snowball sampling ran out of reachable nodes at %d of %d; raise n_seeds or "
            "max_neighbors for a larger sample",
            nodes.size,
            n_nodes,
        )

    new_id = np.full(data.num_nodes, -1, dtype=np.int64)
    new_id[nodes] = np.arange(nodes.size)
    relabelled = torch.from_numpy(new_id)[data.edge_index]
    edge_index = relabelled[:, (relabelled >= 0).all(dim=0)]
    return Data(edge_index=edge_index, num_nodes=int(nodes.size)), nodes


def sample_graph(data: Data, cfg: Any) -> tuple[Data, np.ndarray]:
    """Apply ``cfg.mode`` (``none`` or ``snowball``) and log full against sampled statistics.

    Args:
        data: The full graph.
        cfg: The ``data.graph_sample`` config.

    Returns:
        The graph to split and the old ID of every one of its nodes.
    """
    if cfg.mode not in MODES:
        raise ValueError(f"Unknown graph_sample.mode {cfg.mode!r}; use one of {MODES}")
    if cfg.mode == "none":
        sampled, nodes = data, np.arange(data.num_nodes, dtype=np.int64)
    else:
        sampled, nodes = snowball_sample(
            data, cfg.n_nodes, cfg.n_seeds, cfg.max_neighbors, cfg.seed
        )
    for name, graph in (("full", data), ("sampled", sampled)):
        logger.info("%s graph: %s", name, graph_stats(graph.edge_index, graph.num_nodes))
    return sampled, nodes
