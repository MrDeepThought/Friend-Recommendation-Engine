"""Sparse graph operations shared by node and link features (spec 03).

Everything works on a binary CSR adjacency ``A`` with ``A[u, v] = 1`` iff ``u -> v``.
:class:`SplitGraph` holds the adjacency of one message-passing graph and computes each
derived quantity once, the first time it is asked for.
"""

import logging
import os
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import svds

from fblp.data.negatives import edge_keys
from fblp.data.sample import build_csr

logger = logging.getLogger(__name__)

TINY = 1e-12  # numerical noise in singular vectors is set to exactly zero
DENSE_SVD_MAX_NODES = 1000  # below this, an exact dense SVD is cheap and fully stable
_KATZ_DIVERGED = 1e12
_MAX_AUTO_THREADS = 8


@dataclass(frozen=True)
class GraphParams:
    """Parameters of the node-level graph algorithms."""

    damping: float = 0.85
    pagerank_tol: float = 1e-10
    pagerank_max_iter: int = 200
    katz_alpha: float = 0.005
    katz_beta: float = 1.0
    katz_tol: float = 1e-8
    katz_max_iter: int = 1000
    svd_k: int = 6


# --- matrices -----------------------------------------------------------------------


def build_adjacency(edge_index: torch.Tensor, num_nodes: int) -> sp.csr_array:
    """Return the binary directed adjacency ``A[u, v] = 1`` iff ``u -> v`` (float64 CSR)."""
    adjacency = build_csr(edge_index, num_nodes).astype(np.float64)
    adjacency.data[:] = 1.0
    return adjacency


def transition_matrix(
    adj: sp.csr_array, dtype: type = np.float64
) -> tuple[sp.csr_array, np.ndarray]:
    """Return the random-walk matrix ``(D_out^-1 A)^T`` and the mask of dangling nodes.

    Args:
        adj: Binary adjacency.
        dtype: Floating type of the returned matrix.

    Returns:
        The matrix that moves a probability vector one step along the edges, and a boolean
        mask of the nodes without out-edges.
    """
    out_degree = np.diff(adj.indptr)
    inverse = np.divide(1.0, out_degree, out=np.zeros(adj.shape[0]), where=out_degree > 0)
    walk = (sp.diags_array(inverse) @ adj).T.tocsr().astype(dtype)
    return walk, out_degree == 0


# --- centralities -------------------------------------------------------------------


def pagerank(
    adj: sp.csr_array, damping: float = 0.85, tol: float = 1e-10, max_iter: int = 200
) -> np.ndarray:
    """PageRank by power iteration, spreading the mass of dangling nodes uniformly.

    Args:
        adj: Binary adjacency.
        damping: Probability of following an edge.
        tol: Stop once the L1 change of one iteration is below this.
        max_iter: Iteration limit.

    Returns:
        A probability vector over the nodes.
    """
    n = adj.shape[0]
    walk, dangling = transition_matrix(adj)
    scores = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        updated = damping * (walk @ scores + scores[dangling].sum() / n) + (1 - damping) / n
        change = np.abs(updated - scores).sum()
        scores = updated
        if change < tol:
            break
    else:
        logger.warning("PageRank stopped at %d iterations with change %.2e", max_iter, change)
    return scores


def katz(
    adj: sp.csr_array,
    alpha: float = 0.005,
    beta: float = 1.0,
    tol: float = 1e-8,
    max_iter: int = 1000,
) -> tuple[np.ndarray, float]:
    """Katz centrality ``x = alpha * A^T x + beta`` by power iteration, before normalisation.

    The iteration only converges for ``alpha < 1 / lambda_max``. If it diverges or runs out
    of iterations, ``alpha`` is halved and the iteration starts again.

    Args:
        adj: Binary adjacency. A node's score comes from the nodes that point to it.
        alpha: Attenuation per step.
        beta: Score every node starts with.
        tol: Stop once no score changes by more than this in one iteration.
        max_iter: Iteration limit per value of ``alpha``.

    Returns:
        The unnormalised scores and the ``alpha`` that was actually used.

    Raises:
        ValueError: If ``alpha`` or ``beta`` isn't positive.
    """
    if alpha <= 0 or beta <= 0:
        raise ValueError("Katz alpha and beta must be positive")
    incoming = adj.T.tocsr()
    while True:
        scores = np.full(adj.shape[0], float(beta))
        for _ in range(max_iter):
            updated = alpha * (incoming @ scores) + beta
            if updated.max(initial=0.0) > _KATZ_DIVERGED * beta:
                break
            if np.abs(updated - scores).max(initial=0.0) < tol:
                return updated, alpha
            scores = updated
        logger.warning("Katz doesn't converge with alpha=%g; trying alpha=%g", alpha, alpha / 2)
        alpha /= 2


def truncated_svd(
    adj: sp.csr_array,
    k: int,
    reference: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the ``k`` leading singular triplets, largest singular value first.

    The sign of a singular pair is arbitrary, so it is fixed here: with a ``reference``
    decomposition (of another graph on the same nodes), each pair is oriented to agree with
    the reference. Otherwise the largest entry of the left vector is made positive.

    Args:
        adj: Square sparse matrix.
        k: Number of components. Components that don't exist (rank below ``k``) are zero.
        reference: ``(U, S, V)`` returned by an earlier call.

    Returns:
        ``U [N, k]``, ``S [k]`` and ``V [N, k]``, with ``A ~= U diag(S) V^T``.
    """
    n_rows, n_cols = adj.shape
    left = np.zeros((n_rows, k))
    values = np.zeros(k)
    right = np.zeros((n_cols, k))
    found = min(k, n_rows, n_cols)
    if adj.nnz == 0 or found == 0:
        return left, values, right

    if min(n_rows, n_cols) <= max(DENSE_SVD_MAX_NODES, k + 1):
        u, s, vt = np.linalg.svd(adj.toarray())
    else:
        start = np.random.default_rng(0).uniform(size=min(n_rows, n_cols))  # reproducible
        u, s, vt = svds(adj.astype(np.float64), k=found, v0=start, rng=0)
    order = np.argsort(-s, kind="stable")[:found]
    left[:, :found] = u[:, order]
    values[:found] = s[order]
    right[:, :found] = vt[order].T

    absent = values <= values[0] * 1e-10  # their vectors are arbitrary
    left[:, absent], values[absent], right[:, absent] = 0.0, 0.0, 0.0
    left[np.abs(left) < TINY] = 0.0
    right[np.abs(right) < TINY] = 0.0

    for component in range(found):
        agreement = 0.0
        if reference is not None:
            agreement = float(
                left[:, component] @ reference[0][:, component]
                + right[:, component] @ reference[2][:, component]
            )
        if abs(agreement) <= TINY:
            agreement = left[np.argmax(np.abs(left[:, component])), component]
        if agreement < 0:
            left[:, component] *= -1
            right[:, component] *= -1
    return left, values, right


def hits(adj: sp.csr_array) -> tuple[np.ndarray, np.ndarray]:
    """Return HITS hub and authority scores, each summing to 1 (all zero without edges).

    They are the leading left and right singular vectors of ``A``. The sign of a singular
    vector is arbitrary, so absolute values are taken.
    """
    left, _, right = truncated_svd(adj, 1)
    scores = []
    for vector in (np.abs(left[:, 0]), np.abs(right[:, 0])):
        total = vector.sum()
        scores.append(vector / total if total > 0 else vector)
    return scores[0], scores[1]


def select_anchors(scores: np.ndarray, k: int) -> np.ndarray:
    """Return the ``k`` highest-scoring nodes, breaking ties by node ID.

    Raises:
        ValueError: If there are fewer than ``k`` nodes.
    """
    if k > scores.size:
        raise ValueError(f"Can't choose {k} anchors from {scores.size} nodes")
    return np.argsort(-scores, kind="stable")[:k].astype(np.int64)


# --- personalised PageRank and shortest paths ---------------------------------------


def personalized_pagerank(
    walk: sp.csr_array,
    dangling: np.ndarray,
    sources: np.ndarray,
    alpha: float = 0.15,
    max_iter: int = 30,
    tol: float = 0.0,
) -> np.ndarray:
    """Personalised PageRank from several sources at once.

    A walk restarts at its source with probability ``alpha``, and always when it reaches a
    node without out-edges (the same convention as networkx).

    Args:
        walk: Random-walk matrix from :func:`transition_matrix`; its dtype sets the result's.
        dangling: Mask of the nodes without out-edges.
        sources: ``[B]`` source nodes without repeats.
        alpha: Restart probability.
        max_iter: Iteration limit.
        tol: Stop early once the largest L1 change of a column is below this (0: never).

    Returns:
        ``[N, B]``: column ``j`` is the distribution seen from ``sources[j]``.
    """
    dtype = walk.dtype
    columns = np.arange(len(sources))
    scores = np.zeros((walk.shape[0], len(sources)), dtype=dtype)
    scores[sources, columns] = 1.0
    stuck = dangling.astype(dtype)
    damping = dtype.type(1 - alpha)
    for _ in range(max_iter):
        updated = walk @ scores
        updated *= damping
        updated[sources, columns] += dtype.type(alpha) + damping * (stuck @ scores)
        done = tol > 0 and np.abs(updated - scores).sum(axis=0).max() < tol
        scores = updated
        if done:
            break
    return scores


def _source_batches(
    src: np.ndarray, batch_size: int
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Group pairs by source, ``batch_size`` distinct sources at a time.

    Yields:
        The batch's sources, the indices of the pairs that start at one of them, and for
        each of those pairs the position of its source within the batch.
    """
    unique, inverse = np.unique(src, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    grouped = inverse[order]
    for start in range(0, unique.size, batch_size):
        low, high = np.searchsorted(grouped, [start, start + batch_size])
        yield unique[start : start + batch_size], order[low:high], grouped[low:high] - start


def _thread_count(requested: int | None, bytes_per_thread: int, memory_budget_gb: float) -> int:
    """Return the worker count: as requested, else limited by cores and memory."""
    if requested is not None:
        return max(1, int(requested))
    affordable = int(memory_budget_gb * 1024**3 // max(bytes_per_thread, 1))
    return max(1, min(os.cpu_count() or 1, _MAX_AUTO_THREADS, affordable))


def _run_batches(task: Callable, batches: Iterator, n_threads: int) -> None:
    if n_threads == 1:
        for batch in batches:
            task(batch)
        return
    with ThreadPoolExecutor(n_threads) as pool:
        for _ in pool.map(task, batches):  # consuming the results re-raises worker errors
            pass


def ppr_pairs(
    adj: sp.csr_array,
    src: np.ndarray,
    dst: np.ndarray,
    alpha: float = 0.15,
    max_iter: int = 30,
    batch_size: int = 64,
    n_threads: int | None = None,
    memory_budget_gb: float = 4.0,
    transition: tuple[sp.csr_array, np.ndarray] | None = None,
) -> np.ndarray:
    """Return the personalised PageRank of ``dst[i]`` seen from ``src[i]`` for every pair.

    The cost grows with the number of distinct sources, not with the number of pairs. Exactly
    ``max_iter`` iterations run, so the result doesn't depend on how sources are batched.

    Args:
        adj: Binary adjacency.
        src, dst: ``[P]`` pair endpoints.
        alpha: Restart probability.
        max_iter: Iterations per source.
        batch_size: Sources iterated together.
        n_threads: Batches computed in parallel; ``None`` picks a number that fits the
            cores and ``memory_budget_gb``.
        memory_budget_gb: Memory limit for the automatic thread count.
        transition: ``transition_matrix(adj, np.float32)``, if the caller keeps it; it is
            computed here otherwise.

    Returns:
        ``[P]`` float32 scores.
    """
    result = np.zeros(src.size, dtype=np.float32)
    # A source that follows nobody keeps all of its probability, so needs no iteration.
    moving = np.diff(adj.indptr)[src] > 0
    result[~moving] = src[~moving] == dst[~moving]
    active = np.flatnonzero(moving)
    if active.size == 0:
        return result
    walk, dangling = transition or transition_matrix(adj, np.float32)

    def task(batch: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        sources, members, column = batch
        scores = personalized_pagerank(walk, dangling, sources, alpha, max_iter)
        pairs = active[members]
        result[pairs] = scores[dst[pairs], column]

    # Each worker holds about three dense [N, batch_size] float32 arrays.
    per_thread = adj.shape[0] * batch_size * 4 * 3
    threads = _thread_count(n_threads, per_thread, memory_budget_gb)
    _run_batches(task, _source_batches(src[active], batch_size), threads)
    return result


def shortest_path_pairs(
    adj: sp.csr_array, src: np.ndarray, dst: np.ndarray, limit: int = 6, batch_size: int = 64
) -> np.ndarray:
    """Return the directed hop distance ``src[i] -> dst[i]`` for every pair.

    Args:
        adj: Binary adjacency.
        src, dst: ``[P]`` pair endpoints.
        limit: Longest distance searched.
        batch_size: Sources searched per call; the result holds ``batch_size * N`` floats.

    Returns:
        ``[P]`` int64 distances; ``limit + 1`` where no path of length ``<= limit`` exists.
    """
    unreachable = limit + 1
    result = np.full(src.size, unreachable, dtype=np.int64)
    moving = np.diff(adj.indptr)[src] > 0
    result[~moving & (src == dst)] = 0
    active = np.flatnonzero(moving)
    if active.size == 0:
        return result
    for sources, members, row in _source_batches(src[active], batch_size):
        distances = dijkstra(adj, directed=True, unweighted=True, indices=sources, limit=limit)
        pairs = active[members]
        found = distances[row, dst[pairs]]
        result[pairs] = np.where(np.isfinite(found), found, unreachable)
    return result


# --- one split's graph --------------------------------------------------------------


class SplitGraph:
    """The matrices and node-level scores of one message-passing graph, computed lazily.

    Args:
        edge_index: ``[2, E]`` directed edges.
        num_nodes: Number of nodes.
        params: Algorithm parameters.
        reference: The training graph, when this is a later split. Its singular vectors
            orient this graph's, and its Katz ``alpha`` is the starting value here, so that
            the feature columns mean the same thing in every split.
    """

    def __init__(
        self,
        edge_index: torch.Tensor,
        num_nodes: int,
        params: GraphParams | None = None,
        reference: "SplitGraph | None" = None,
    ) -> None:
        self.num_nodes = int(num_nodes)
        self.params = params or GraphParams()
        self.reference = reference
        self.edge_index = edge_index
        self.adj = build_adjacency(edge_index, self.num_nodes)

    @cached_property
    def adj_t(self) -> sp.csr_array:
        """``A^T``: row ``v`` lists the followers of ``v``."""
        return self.adj.T.tocsr()

    @cached_property
    def adj_und(self) -> sp.csr_array:
        """``A or A^T`` as a binary matrix."""
        both = (self.adj + self.adj_t).tocsr()
        both.data[:] = 1.0
        both.sort_indices()
        return both

    @cached_property
    def keys(self) -> np.ndarray:
        """Sorted edge keys ``u * num_nodes + v``, for membership tests."""
        return edge_keys(self.edge_index, self.num_nodes)

    @cached_property
    def out_degree(self) -> np.ndarray:
        return np.diff(self.adj.indptr).astype(np.int64)

    @cached_property
    def in_degree(self) -> np.ndarray:
        return np.diff(self.adj_t.indptr).astype(np.int64)

    @cached_property
    def total_degree(self) -> np.ndarray:
        """In-degree plus out-degree (a reciprocated edge counts twice)."""
        return self.in_degree + self.out_degree

    @cached_property
    def und_degree(self) -> np.ndarray:
        """Number of distinct undirected neighbours."""
        return np.diff(self.adj_und.indptr).astype(np.int64)

    # Adamic-Adar weights. A common neighbour always has degree >= 2; the clamp only
    # protects the logarithm for nodes that are never used.
    @cached_property
    def log_weight_in(self) -> np.ndarray:
        return 1.0 / np.log(np.maximum(self.in_degree, 2))

    @cached_property
    def log_weight_out(self) -> np.ndarray:
        return 1.0 / np.log(np.maximum(self.out_degree, 2))

    @cached_property
    def log_weight_total(self) -> np.ndarray:
        return 1.0 / np.log(np.maximum(self.total_degree, 2))

    @cached_property
    def log_weight_und(self) -> np.ndarray:
        return 1.0 / np.log(np.maximum(self.und_degree, 2))

    @cached_property
    def inverse_und_degree(self) -> np.ndarray:
        """Resource-allocation weights."""
        return 1.0 / np.maximum(self.und_degree, 1)

    @cached_property
    def pagerank(self) -> np.ndarray:
        p = self.params
        return pagerank(self.adj, p.damping, p.pagerank_tol, p.pagerank_max_iter)

    @cached_property
    def _katz_result(self) -> tuple[np.ndarray, float]:
        p = self.params
        alpha = self.reference.katz_alpha if self.reference else p.katz_alpha
        return katz(self.adj, alpha, p.katz_beta, p.katz_tol, p.katz_max_iter)

    @property
    def katz_alpha(self) -> float:
        """The Katz ``alpha`` actually used."""
        return self._katz_result[1]

    @property
    def katz_unnormalised(self) -> np.ndarray:
        """Katz scores with ``beta`` as the smallest possible value."""
        return self._katz_result[0]

    @cached_property
    def katz(self) -> np.ndarray:
        """Katz scores scaled to unit L2 norm, as networkx returns them."""
        scores = self.katz_unnormalised
        return scores / np.linalg.norm(scores)

    @cached_property
    def _hits(self) -> tuple[np.ndarray, np.ndarray]:
        return hits(self.adj)

    @property
    def hubs(self) -> np.ndarray:
        return self._hits[0]

    @property
    def authorities(self) -> np.ndarray:
        return self._hits[1]

    @cached_property
    def svd(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(U, S, V)`` of rank ``params.svd_k``, largest singular value first."""
        reference = self.reference.svd if self.reference else None
        return truncated_svd(self.adj, self.params.svd_k, reference)

    @cached_property
    def weak_component(self) -> np.ndarray:
        """Weakly connected component label of every node."""
        return connected_components(self.adj, directed=True, connection="weak")[1]

    @cached_property
    def walk_float32(self) -> tuple[sp.csr_array, np.ndarray]:
        """The float32 random-walk matrix and dangling mask of personalised PageRank."""
        return transition_matrix(self.adj, np.float32)

    # --- saved scores ----------------------------------------------------------------

    def node_scores(self) -> dict[str, np.ndarray]:
        """Return the node-level results that are costly to compute, as plain arrays.

        A serving bundle stores them, so that a request does only the pairwise work.
        """
        katz, alpha = self._katz_result
        hubs, authorities = self._hits
        left, values, right = self.svd
        return {
            "pagerank": self.pagerank,
            "katz_unnormalised": katz,
            "katz_alpha": np.array(alpha),
            "hubs": hubs,
            "authorities": authorities,
            "svd_u": left,
            "svd_s": values,
            "svd_v": right,
            "weak_component": self.weak_component,
        }

    def set_node_scores(self, scores: dict[str, np.ndarray]) -> None:
        """Use results returned by :meth:`node_scores` for the same graph, without computing."""
        self.__dict__.update(
            pagerank=scores["pagerank"],
            _katz_result=(scores["katz_unnormalised"], float(scores["katz_alpha"])),
            _hits=(scores["hubs"], scores["authorities"]),
            svd=(scores["svd_u"], scores["svd_s"], scores["svd_v"]),
            weak_component=scores["weak_component"],
        )
