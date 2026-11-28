"""Vectorised link heuristics for node pairs (spec 03, section 4.2).

Every feature of a pair ``(s, d)`` is computed on one message-passing graph, passed in as a
:class:`~fblp.features.graph_ops.SplitGraph`. A split's supervision edges are never in that
graph, so no edge has to be removed first.

Columns keep the names of the legacy table where the legacy notebooks had the feature.
Notation: ``N_out(u)`` are the followees of ``u``, ``N_in(u)`` its followers.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from fblp.data.negatives import contains, pair_keys
from fblp.features.graph_ops import SplitGraph, ppr_pairs, shortest_path_pairs
from fblp.features.registry import Feature, FeatureRegistry

# These cost one search per distinct source, so they get all pairs at once, not chunks.
WHOLE_SET_FAMILIES = ("paths", "ppr")


@dataclass(frozen=True)
class LinkParams:
    """Pair-level parameters. Only the first three change the feature values."""

    ppr_alpha: float = 0.15
    ppr_max_iter: int = 30
    path_limit: int = 6
    chunk_size: int = 50_000
    ppr_batch_size: int = 64
    path_batch_size: int = 64
    num_threads: int | None = None
    memory_budget_gb: float = 4.0


def _row_sums(matrix: sp.csr_array) -> np.ndarray:
    return np.asarray(matrix.sum(axis=1)).ravel()


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """``numerator / denominator``, with 0 where the denominator is 0."""
    return np.divide(numerator, denominator, out=np.zeros(numerator.shape), where=denominator > 0)


def _jaccard(common: np.ndarray, size_s: np.ndarray, size_d: np.ndarray) -> np.ndarray:
    return _ratio(common, size_s + size_d - common)


def _cosine(common: np.ndarray, size_s: np.ndarray, size_d: np.ndarray) -> np.ndarray:
    return _ratio(common, np.sqrt(size_s.astype(np.float64) * size_d))


class PairBatch:
    """A batch of pairs on one graph, with the intermediate results several features share.

    Each ``common_*`` property is a sparse ``[P, N]`` matrix whose row ``i`` marks the
    shared neighbours of pair ``i``.
    """

    def __init__(
        self, graph: SplitGraph, src: np.ndarray, dst: np.ndarray, params: LinkParams
    ) -> None:
        self.graph = graph
        self.src = src
        self.dst = dst
        self.params = params

    @cached_property
    def common_followees(self) -> sp.csr_array:
        return self.graph.adj[self.src].multiply(self.graph.adj[self.dst]).tocsr()

    @cached_property
    def common_followers(self) -> sp.csr_array:
        return self.graph.adj_t[self.src].multiply(self.graph.adj_t[self.dst]).tocsr()

    @cached_property
    def middle_nodes(self) -> sp.csr_array:
        """Nodes ``u`` on a path ``s -> u -> d``: row ``s`` of ``A`` and row ``d`` of ``A^T``."""
        return self.graph.adj[self.src].multiply(self.graph.adj_t[self.dst]).tocsr()

    @cached_property
    def common_neighbours(self) -> sp.csr_array:
        """Shared neighbours, ignoring edge direction."""
        return self.graph.adj_und[self.src].multiply(self.graph.adj_und[self.dst]).tocsr()

    @cached_property
    def n_common_followees(self) -> np.ndarray:
        return _row_sums(self.common_followees)

    @cached_property
    def n_common_followers(self) -> np.ndarray:
        return _row_sums(self.common_followers)

    @cached_property
    def n_common_neighbours(self) -> np.ndarray:
        return _row_sums(self.common_neighbours)

    @cached_property
    def distance(self) -> np.ndarray:
        p = self.params
        return shortest_path_pairs(
            self.graph.adj, self.src, self.dst, p.path_limit, p.path_batch_size
        )

    @cached_property
    def ppr(self) -> np.ndarray:
        p = self.params
        return ppr_pairs(
            self.graph.adj,
            self.src,
            self.dst,
            alpha=p.ppr_alpha,
            max_iter=p.ppr_max_iter,
            batch_size=p.ppr_batch_size,
            n_threads=p.num_threads,
            memory_budget_gb=p.memory_budget_gb,
            transition=self.graph.walk_float32,
        )

    @cached_property
    def weight_in(self) -> np.ndarray:
        return 1.0 / np.sqrt(1.0 + self.graph.in_degree[self.dst])

    @cached_property
    def weight_out(self) -> np.ndarray:
        return 1.0 / np.sqrt(1.0 + self.graph.out_degree[self.src])


def _directed_features() -> list[Feature]:
    """Features that depend on edge direction."""
    table = {
        "degree": {
            "num_followers_s": lambda b: b.graph.in_degree[b.src],
            "num_followers_d": lambda b: b.graph.in_degree[b.dst],
            "num_followees_s": lambda b: b.graph.out_degree[b.src],
            "num_followees_d": lambda b: b.graph.out_degree[b.dst],
        },
        "common_neighbours": {
            "inter_followers": lambda b: b.n_common_followers,
            "inter_followees": lambda b: b.n_common_followees,
            "n_paths_2": lambda b: _row_sums(b.middle_nodes),
        },
        "jaccard": {
            "jaccard_followers": lambda b: _jaccard(
                b.n_common_followers, b.graph.in_degree[b.src], b.graph.in_degree[b.dst]
            ),
            "jaccard_followees": lambda b: _jaccard(
                b.n_common_followees, b.graph.out_degree[b.src], b.graph.out_degree[b.dst]
            ),
        },
        "cosine": {
            "cosine_followers": lambda b: _cosine(
                b.n_common_followers, b.graph.in_degree[b.src], b.graph.in_degree[b.dst]
            ),
            "cosine_followees": lambda b: _cosine(
                b.n_common_followees, b.graph.out_degree[b.src], b.graph.out_degree[b.dst]
            ),
        },
        "adamic_adar": {
            "adar_followee": lambda b: b.common_followees @ b.graph.log_weight_in,
            "adar_follower": lambda b: b.common_followers @ b.graph.log_weight_out,
            "adar_paths": lambda b: b.middle_nodes @ b.graph.log_weight_total,
        },
        "preferential_attachment": {
            "pf_attach_followers": lambda b: b.graph.in_degree[b.src] * b.graph.in_degree[b.dst],
            "pf_attach_followees": lambda b: b.graph.out_degree[b.src] * b.graph.out_degree[b.dst],
        },
        "reciprocity": {
            "follows_back": lambda b: contains(
                b.graph.keys, pair_keys(b.dst, b.src, b.graph.num_nodes)
            ),
        },
        "centrality": {
            "hubs_s": lambda b: b.graph.hubs[b.src],
            "hubs_d": lambda b: b.graph.hubs[b.dst],
            "authorities_s": lambda b: b.graph.authorities[b.src],
            "authorities_d": lambda b: b.graph.authorities[b.dst],
        },
        "weight": {
            "weight_in": lambda b: b.weight_in,
            "weight_out": lambda b: b.weight_out,
            "weight_f1": lambda b: b.weight_in + b.weight_out,
            "weight_f2": lambda b: b.weight_in * b.weight_out,
            "weight_f3": lambda b: 2 * b.weight_in + b.weight_out,
            "weight_f4": lambda b: b.weight_in + 2 * b.weight_out,
        },
    }
    return [
        Feature(name, family, True, fn)
        for family, members in table.items()
        for name, fn in members.items()
    ]


def _undirected_features() -> list[Feature]:
    """Counterparts computed on ``A or A^T``, for undirected graphs."""
    table = {
        "degree": {
            "deg_s": lambda b: b.graph.und_degree[b.src],
            "deg_d": lambda b: b.graph.und_degree[b.dst],
        },
        "common_neighbours": {"cn": lambda b: b.n_common_neighbours},
        "jaccard": {
            "jaccard": lambda b: _jaccard(
                b.n_common_neighbours, b.graph.und_degree[b.src], b.graph.und_degree[b.dst]
            ),
        },
        "cosine": {
            "cosine": lambda b: _cosine(
                b.n_common_neighbours, b.graph.und_degree[b.src], b.graph.und_degree[b.dst]
            ),
        },
        "adamic_adar": {
            "adamic_adar": lambda b: b.common_neighbours @ b.graph.log_weight_und,
            "ra": lambda b: b.common_neighbours @ b.graph.inverse_und_degree,
        },
        "preferential_attachment": {
            "pa": lambda b: b.graph.und_degree[b.src] * b.graph.und_degree[b.dst],
        },
    }
    return [
        Feature(name, family, False, fn)
        for family, members in table.items()
        for name, fn in members.items()
    ]


def _shared_features(svd_k: int) -> list[Feature]:
    """Features that are defined on directed and undirected graphs alike."""
    features = [
        Feature("shortest_path", "paths", False, lambda b: b.distance),
        Feature("sp_unreachable", "paths", False, lambda b: b.distance > b.params.path_limit),
        Feature(
            "same_comp",
            "paths",
            False,
            lambda b: b.graph.weak_component[b.src] == b.graph.weak_component[b.dst],
        ),
        Feature("ppr_s_d", "ppr", False, lambda b: b.ppr),
        Feature("page_rank_s", "centrality", False, lambda b: b.graph.pagerank[b.src]),
        Feature("page_rank_d", "centrality", False, lambda b: b.graph.pagerank[b.dst]),
        Feature("katz_s", "centrality", False, lambda b: b.graph.katz[b.src]),
        Feature("katz_d", "centrality", False, lambda b: b.graph.katz[b.dst]),
    ]
    # svd_{u|v}_{s|d}_{component}: left or right singular vector, at the source or target.
    for side, index in (("u", 0), ("v", 2)):
        for end in ("s", "d"):
            for k in range(svd_k):
                features.append(
                    Feature(
                        f"svd_{side}_{end}_{k + 1}",
                        "svd",
                        False,
                        lambda b, index=index, end=end, k=k: b.graph.svd[index][
                            b.src if end == "s" else b.dst, k
                        ],
                    )
                )
    features.append(
        Feature(
            "svd_dot",  # the rank-k reconstruction of A[s, d]
            "svd",
            False,
            lambda b: np.einsum(
                "pk,k,pk->p", b.graph.svd[0][b.src], b.graph.svd[1], b.graph.svd[2][b.dst]
            ),
        )
    )
    return features


def build_registry(svd_k: int = 6) -> FeatureRegistry:
    """Return every link feature, with ``svd_k`` components for the SVD family."""
    return FeatureRegistry(
        [*_directed_features(), *_shared_features(svd_k), *_undirected_features()]
    )


def as_pair_array(pairs: np.ndarray, num_nodes: int) -> np.ndarray:
    """Return ``pairs`` as an int64 ``[P, 2]`` array of valid node IDs.

    Raises:
        ValueError: On a wrong shape, non-integer values or IDs outside the graph.
    """
    pairs = np.asarray(pairs)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError(f"pairs must have shape [P, 2], got {pairs.shape}")
    if not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError("pairs must hold integer node IDs")
    if pairs.size and (pairs.min() < 0 or pairs.max() >= num_nodes):
        raise ValueError(f"pairs hold node IDs outside 0..{num_nodes - 1}")
    return pairs.astype(np.int64, copy=False)


def compute_link_features(
    graph: SplitGraph,
    pairs: np.ndarray,
    names: Sequence[str],
    registry: FeatureRegistry | None = None,
    params: LinkParams | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute link features for node pairs on one graph.

    Args:
        graph: The split's message-passing graph.
        pairs: ``[P, 2]`` pairs ``(source, destination)``.
        names: Features to compute, in column order.
        registry: Where the names are looked up.
        params: Pair-level parameters.

    Returns:
        A float32 ``[P, K]`` table in the order of ``pairs``, and the seconds spent on each
        feature family. Shared work is counted for the first family that needs it.

    Raises:
        ValueError: On bad pairs or names, or if a feature isn't finite.
    """
    registry = registry or build_registry(graph.params.svd_k)
    params = params or LinkParams()
    features = registry.select(list(names))
    pairs = as_pair_array(pairs, graph.num_nodes)
    src, dst = pairs[:, 0], pairs[:, 1]
    values = np.empty((len(pairs), len(features)), dtype=np.float32)
    timings = {feature.family: 0.0 for feature in features}

    def fill(batch: PairBatch, rows: slice, columns: list[int]) -> None:
        for column in columns:
            feature = features[column]
            start = time.perf_counter()
            values[rows, column] = feature.fn(batch)
            timings[feature.family] += time.perf_counter() - start

    chunked = [i for i, f in enumerate(features) if f.family not in WHOLE_SET_FAMILIES]
    whole = [i for i, f in enumerate(features) if f.family in WHOLE_SET_FAMILIES]
    for first in range(0, len(pairs), params.chunk_size):
        rows = slice(first, first + params.chunk_size)
        fill(PairBatch(graph, src[rows], dst[rows], params), rows, chunked)
    if len(pairs):
        fill(PairBatch(graph, src, dst, params), slice(None), whole)

    bad = [f.name for i, f in enumerate(features) if not np.isfinite(values[:, i]).all()]
    if bad:
        raise ValueError(f"Non-finite link features: {bad}")
    table = pd.DataFrame(values, columns=[f.name for f in features])
    return table, {family: round(seconds, 3) for family, seconds in timings.items()}


def cold_destination_report(
    train_mp: torch.Tensor,
    train_pos: torch.Tensor,
    test_mp: torch.Tensor,
    test_pos: torch.Tensor,
    num_nodes: int,
    seed: int,
) -> dict[str, float]:
    """Leakage check: how often is a positive's destination without followers?

    If a training positive's own edge were in ``train_mp``, its destination would always
    have a follower. ``train_mp`` is also sparser than ``test_mp``, so the test share is
    measured again on ``test_mp`` thinned at random to the size of ``train_mp``, which
    compares like with like.

    Returns:
        The shares of positives with ``num_followers_d == 0``: ``train`` (on ``train_mp``),
        ``test`` (on ``test_mp``) and ``test_matched`` (on the thinned ``test_mp``).
    """

    def share(mp: torch.Tensor, pos: torch.Tensor) -> float:
        followers = np.bincount(mp[1].numpy(), minlength=num_nodes)
        return float((followers[pos[1].numpy()] == 0).mean())

    rng = np.random.default_rng(seed)
    size = min(train_mp.size(1), test_mp.size(1))
    keep = torch.from_numpy(rng.choice(test_mp.size(1), size=size, replace=False))
    return {
        "train": share(train_mp, train_pos),
        "test": share(test_mp, test_pos),
        "test_matched": share(test_mp[:, keep], test_pos),
    }
