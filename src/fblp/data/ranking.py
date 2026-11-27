"""Hard per-source ranking sets: each positive against 2-hop and random negatives.

Depends only on edge tensors, so the OGB benchmark (spec 07) can reuse it.
"""

import logging

import numpy as np
import pandas as pd
import torch

from fblp.data.negatives import contains, edge_keys, pair_keys
from fblp.data.sample import build_csr

logger = logging.getLogger(__name__)

TWO_HOP_MODES = ("out", "both")
_RNG_STREAM = 3


def _unique_in_order(values: np.ndarray) -> np.ndarray:
    """Drop repeats, keeping the order of first appearance."""
    _, first = np.unique(values, return_index=True)
    return values[np.sort(first)]


def _two_hop_candidates(
    indptr: np.ndarray,
    indices: np.ndarray,
    source: int,
    banned: np.ndarray,
    n: int,
    n_walks: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return up to ``n`` distinct end nodes of random 2-step walks from ``source``."""
    start, stop = indptr[source], indptr[source + 1]
    empty = np.empty(0, dtype=np.int64)
    if n == 0 or stop == start:
        return empty
    middle = indices[rng.integers(start, stop, size=n_walks)]
    starts, stops = indptr[middle], indptr[middle + 1]
    alive = stops > starts  # walks stuck at a node with no onward edge end here
    if not alive.any():
        return empty
    ends = indices[rng.integers(starts[alive], stops[alive])].astype(np.int64)
    return _unique_in_order(ends[~np.isin(ends, banned)])[:n]


def _random_candidates(
    num_nodes: int, banned: np.ndarray, n: int, rng: np.random.Generator
) -> np.ndarray:
    """Return ``n`` distinct uniform nodes outside ``banned`` (which has no repeats)."""
    if num_nodes - banned.size < n:
        raise ValueError(
            f"Only {num_nodes - banned.size} nodes can be negatives, but {n} are needed; "
            "lower data.ranking.n_neg or use a larger graph"
        )
    chosen = np.empty(0, dtype=np.int64)
    while chosen.size < n:
        draw = rng.integers(0, num_nodes, size=2 * (n - chosen.size) + 16)
        chosen = _unique_in_order(np.concatenate([chosen, draw[~np.isin(draw, banned)]]))
    return chosen[:n]


def build_ranking_set(
    pos: torch.Tensor,
    mp: torch.Tensor,
    full: torch.Tensor,
    num_nodes: int,
    n_queries: int,
    n_neg: int,
    hard_frac: float,
    two_hop_mode: str,
    walks_per_hard: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the ranking candidates for the positives of one evaluation split.

    Each query is a positive ``(s, d)``. Its negatives are up to
    ``floor(hard_frac * n_neg)`` 2-hop nodes of ``s`` in ``mp``, filled up to ``n_neg``
    with uniform random nodes. No negative ``s -> v`` is an edge of ``full``.

    Args:
        pos: ``[2, P]`` positives of the split.
        mp: The split's message-passing graph, used to find 2-hop nodes.
        full: The full graph, used only to exclude known edges.
        num_nodes: Number of nodes.
        n_queries: Positives sampled without replacement (all of them if there are fewer).
        n_neg: Negatives per query.
        hard_frac: Target share of 2-hop negatives.
        two_hop_mode: ``"out"`` walks follow edge direction (``s -> u -> v``, followees of
            followees). ``"both"`` ignores direction at each step.
        walks_per_hard: Random walks tried per wanted 2-hop negative.
        seed: Random seed.

    Returns:
        The candidate table ``query_id, src, cand, label, neg_type`` (``pos``, ``hard`` or
        ``random``) and the query table ``query_id, src, dst, n_hard_actual``.

    Raises:
        ValueError: On invalid arguments, or if a source lacks ``n_neg`` possible negatives.
    """
    if two_hop_mode not in TWO_HOP_MODES:
        raise ValueError(f"Unknown two_hop_mode {two_hop_mode!r}; use one of {TWO_HOP_MODES}")
    if not 0 <= hard_frac <= 1:
        raise ValueError("hard_frac must be in [0, 1]")
    if min(n_queries, n_neg, walks_per_hard) < 1 or pos.size(1) == 0:
        raise ValueError("n_queries, n_neg, walks_per_hard and the positives must be non-empty")

    rng = np.random.default_rng([seed, _RNG_STREAM])
    n_used = min(n_queries, pos.size(1))
    if n_used < n_queries:
        logger.info("Only %d positives: using all of them as ranking queries", n_used)
    chosen = np.sort(rng.choice(pos.size(1), size=n_used, replace=False))
    sources, targets = pos.numpy()[:, chosen]

    walk_graph = build_csr(mp, num_nodes, undirected=two_hop_mode == "both")
    walk_indptr, walk_indices = walk_graph.indptr.astype(np.int64), walk_graph.indices
    known = build_csr(full, num_nodes)
    n_hard = int(hard_frac * n_neg)

    candidates = np.empty((n_used, n_neg + 1), dtype=np.int64)
    n_hard_actual = np.empty(n_used, dtype=np.int64)
    for query, (s, d) in enumerate(zip(sources, targets, strict=True)):
        followed = known.indices[known.indptr[s] : known.indptr[s + 1]]
        banned = np.union1d(followed, [s, d])
        hard = _two_hop_candidates(
            walk_indptr, walk_indices, s, banned, n_hard, n_hard * walks_per_hard, rng
        )
        rest = _random_candidates(num_nodes, np.concatenate([banned, hard]), n_neg - hard.size, rng)
        candidates[query] = np.concatenate([[d], hard, rest])
        n_hard_actual[query] = hard.size

    column = np.arange(n_neg + 1)
    neg_type = np.where(column <= n_hard_actual[:, None], "hard", "random")
    neg_type[:, 0] = "pos"
    query_id = np.arange(n_used, dtype=np.int64)
    table = pd.DataFrame(
        {
            "query_id": np.repeat(query_id, n_neg + 1),
            "src": np.repeat(sources, n_neg + 1),
            "cand": candidates.ravel(),
            "label": np.tile((column == 0).astype(np.int8), n_used),
            "neg_type": neg_type.ravel(),
        }
    )
    queries = pd.DataFrame(
        {"query_id": query_id, "src": sources, "dst": targets, "n_hard_actual": n_hard_actual}
    )
    return table, queries


def validate_ranking_set(
    table: pd.DataFrame, full: torch.Tensor, num_nodes: int, n_neg: int
) -> None:
    """Check that every query has 1 positive, ``n_neg`` distinct valid negatives.

    Raises:
        ValueError: On the first violated property.
    """
    per_query = table.groupby("query_id")["label"].agg(["size", "sum"])
    if not ((per_query["size"] == n_neg + 1) & (per_query["sum"] == 1)).all():
        raise ValueError(f"Every query needs 1 positive and {n_neg} negatives")
    if table.duplicated(["query_id", "cand"]).any():
        raise ValueError("A ranking query lists a candidate twice")
    negatives = table[table["label"] == 0]
    src, cand = negatives["src"].to_numpy(), negatives["cand"].to_numpy()
    if (src == cand).any() or contains(
        edge_keys(full, num_nodes), pair_keys(src, cand, num_nodes)
    ).any():
        raise ValueError("Invalid ranking negatives: self-loops or known edges")


def ranking_stats(queries: pd.DataFrame, n_neg: int, hard_frac: float) -> dict[str, float | int]:
    """Summarise how many 2-hop negatives the queries actually received."""
    wanted = int(hard_frac * n_neg)
    actual = queries["n_hard_actual"]
    return {
        "n_queries": int(len(queries)),
        "n_neg": int(n_neg),
        "n_hard_wanted": wanted,
        "mean_n_hard_actual": float(actual.mean()),
        "share_full_hard_quota": float((actual == wanted).mean()),
        "share_without_hard": float((actual == 0).mean()),
    }
