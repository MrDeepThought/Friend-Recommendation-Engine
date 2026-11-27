"""Vectorised negative sampling and membership tests on directed node pairs.

A pair ``(u, v)`` is hashed to ``u * num_nodes + v``, so membership in a large edge set is a
binary search over one sorted int64 array.
"""

import numpy as np
import torch

_RNG_STREAM = 1
_MAX_BATCH = 10_000_000


def pair_keys(src: np.ndarray, dst: np.ndarray, num_nodes: int) -> np.ndarray:
    """Return the int64 key ``src * num_nodes + dst`` of every pair."""
    return np.asarray(src, dtype=np.int64) * num_nodes + np.asarray(dst, dtype=np.int64)


def edge_keys(edge_index: torch.Tensor, num_nodes: int) -> np.ndarray:
    """Return the sorted unique keys of an edge set."""
    src, dst = edge_index.numpy()
    return np.unique(pair_keys(src, dst, num_nodes))


def contains(sorted_keys: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Return a mask telling which ``keys`` occur in the sorted array ``sorted_keys``."""
    if sorted_keys.size == 0:
        return np.zeros(np.shape(keys), dtype=bool)
    position = np.searchsorted(sorted_keys, keys).clip(max=sorted_keys.size - 1)
    return sorted_keys[position] == keys


def invalid_negatives(pairs: torch.Tensor, full_keys: np.ndarray, num_nodes: int) -> np.ndarray:
    """Return a mask of pairs that can't be negatives: self-loops and known edges."""
    src, dst = pairs.numpy()
    return (src == dst) | contains(full_keys, pair_keys(src, dst, num_nodes))


def sample_random_negatives(
    num_nodes: int, exclude_edge_index: torch.Tensor, n: int, seed: int
) -> torch.Tensor:
    """Draw ``n`` uniform random non-edges, with replacement, by rejection sampling.

    A reverse edge doesn't disqualify a pair: ``v -> u`` may be returned when ``u -> v`` is
    excluded.

    Args:
        num_nodes: Number of nodes.
        exclude_edge_index: ``[2, E]`` directed pairs that must not be returned. The pipeline
            passes the full graph, so that no negative is a real edge.
        n: Number of pairs to draw.
        seed: Random seed.

    Returns:
        ``[2, n]`` pairs ``(u, v)`` with ``u != v`` and ``u -> v`` not excluded.

    Raises:
        ValueError: If ``n`` is negative, or no valid pair exists.
    """
    if n < 0:
        raise ValueError("n must not be negative")
    excluded = edge_keys(exclude_edge_index, num_nodes)
    n_loops_excluded = int(np.sum(excluded // num_nodes == excluded % num_nodes))
    n_valid = num_nodes * (num_nodes - 1) - (excluded.size - n_loops_excluded)
    if n and n_valid <= 0:
        raise ValueError("The graph has no non-edges to sample")

    rng = np.random.default_rng([seed, _RNG_STREAM])
    out = np.empty((2, n), dtype=np.int64)
    filled = 0
    while filled < n:
        acceptance = n_valid / (num_nodes * num_nodes)
        batch = min(int(1.1 * (n - filled) / acceptance) + 16, _MAX_BATCH)
        src, dst = rng.integers(0, num_nodes, size=(2, batch))
        keep = (src != dst) & ~contains(excluded, pair_keys(src, dst, num_nodes))
        take = min(int(keep.sum()), n - filled)
        out[0, filled : filled + take] = src[keep][:take]
        out[1, filled : filled + take] = dst[keep][:take]
        filled += take
    return torch.from_numpy(out)
