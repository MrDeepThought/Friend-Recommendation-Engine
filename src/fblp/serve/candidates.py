"""Stage 1 of a recommendation: choose which accounts the model scores.

Scoring every node would be too slow for models that need heuristics per pair, so three
cheap generators propose candidates, and their union is re-ranked by the model:

* ``2hop``: nodes two steps away, ignoring edge direction, most paths first;
* ``ann``: nodes whose embedding has the largest inner product with the source's;
* ``popular``: the most-followed nodes, so that the list is never empty. Under the policy
  ``always`` they all join; under ``fill`` only as many as are needed to reach
  ``min_candidates``.

Every generator breaks ties by node number, so a request always gets the same answer.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

logger = logging.getLogger(__name__)

TWO_HOP = "2hop"
ANN = "ann"
POPULAR = "popular"
SOURCES = (TWO_HOP, ANN, POPULAR)
ALWAYS = "always"
FILL = "fill"
POPULAR_POLICIES = (ALWAYS, FILL)
DEFAULT_MIN_CANDIDATES = 100


def top_by_score(nodes: np.ndarray, scores: np.ndarray, k: int) -> np.ndarray:
    """Return the ``k`` nodes with the highest scores, best first, ties by node number."""
    order = np.lexsort((nodes, -scores))
    return nodes[order[: max(k, 0)]]


def popularity_order(in_degree: np.ndarray, k: int) -> np.ndarray:
    """Return the ``k`` most-followed nodes, most followed first."""
    return top_by_score(np.arange(in_degree.size), in_degree, k)


@dataclass(frozen=True)
class Candidates:
    """The nodes to score for one source.

    Attributes:
        nodes: Distinct node numbers in increasing order.
        sources: ``[P, 3]`` booleans: which of ``SOURCES`` proposed each node.
    """

    nodes: np.ndarray
    sources: np.ndarray

    def labels(self, row: int) -> list[str]:
        """Return the generators that proposed the node of a row."""
        return [name for name, found in zip(SOURCES, self.sources[row], strict=True) if found]


class _FaissSearch:
    """Exact inner-product search with faiss, for large catalogues."""

    def __init__(self, embeddings: np.ndarray) -> None:
        import faiss

        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(np.ascontiguousarray(embeddings, dtype=np.float32))

    def __call__(self, query: np.ndarray, k: int) -> np.ndarray:
        _, found = self.index.search(query[None, :].astype(np.float32), k)
        return found[0][found[0] >= 0]


class CandidateGenerator:
    """Proposes candidates on one graph.

    Args:
        adjacency: Binary directed adjacency of the serving graph.
        settings: ``two_hop``, ``ann``, ``popular`` (candidates of each),
            ``faiss_min_nodes``, and optionally ``popular_policy`` (``always``) and
            ``min_candidates`` (100), which older bundles don't have.
        embeddings: ``[N, D]`` node vectors; ``None`` skips the ``ann`` generator.

    Raises:
        ValueError: On an unknown policy, or a ``min_candidates`` below 1.
    """

    def __init__(
        self,
        adjacency: sp.csr_array,
        settings: Mapping[str, int],
        embeddings: np.ndarray | None = None,
    ) -> None:
        self.adjacency = adjacency.tocsr()
        self.settings = dict(settings)
        self.popular_policy = self.settings.get("popular_policy", ALWAYS)
        if self.popular_policy not in POPULAR_POLICIES:
            raise ValueError(
                f"Unknown popular_policy {self.popular_policy!r}; use one of {POPULAR_POLICIES}"
            )
        self.min_candidates = self.settings.get("min_candidates", DEFAULT_MIN_CANDIDATES)
        if self.min_candidates < 1:
            raise ValueError("min_candidates must be positive")
        # Both directions of every edge; a reciprocated edge counts twice.
        both = self.adjacency.astype(np.float32) + self.adjacency.T.astype(np.float32)
        self.both = both.tocsr()
        in_degree = np.bincount(self.adjacency.indices, minlength=self.adjacency.shape[0])
        self.popular = popularity_order(in_degree, self.settings["popular"])
        self.embeddings = embeddings
        self._faiss = None
        large = self.adjacency.shape[0] >= self.settings["faiss_min_nodes"]
        if embeddings is not None and large:
            try:
                self._faiss = _FaissSearch(embeddings)
            except ImportError:
                logger.warning(
                    "faiss isn't installed (extra `ann`): searching %d embeddings with numpy",
                    len(embeddings),
                )

    def followees(self, node: int) -> np.ndarray:
        """Return the nodes that ``node`` follows."""
        start, stop = self.adjacency.indptr[node], self.adjacency.indptr[node + 1]
        return self.adjacency.indices[start:stop]

    def two_hop(self, node: int) -> np.ndarray:
        """Return the nodes two steps from ``node``, ignoring direction, most paths first."""
        paths = (self.both[[node]] @ self.both).tocsr()
        keep = paths.indices != node
        return top_by_score(paths.indices[keep], paths.data[keep], self.settings["two_hop"])

    def nearest(self, node: int) -> np.ndarray:
        """Return the nodes whose embeddings best match ``node``'s by inner product.

        Nothing for a zero embedding (a node Node2Vec never walked from): every inner
        product would be zero.
        """
        k = self.settings["ann"]
        if self.embeddings is None or k < 1 or not np.any(self.embeddings[node]):
            return np.empty(0, dtype=np.int64)
        query = self.embeddings[node]
        if self._faiss is not None:
            found = self._faiss(query, k + 1)
            return found[found != node][:k]
        scores = self.embeddings @ query
        scores[node] = -np.inf
        k = min(k, scores.size - 1)
        # Every node tied with the k-th score competes for the last places, by node number.
        threshold = np.partition(scores, -k)[-k]
        pool = np.flatnonzero(scores >= threshold)
        return top_by_score(pool, scores[pool], k)

    def generate(self, node: int, exclude_existing: bool = True) -> Candidates:
        """Return the union of the generators' proposals for ``node``.

        Args:
            node: Source node number.
            exclude_existing: Leave out the nodes ``node`` already follows.
        """
        banned = np.array([node])
        if exclude_existing:
            banned = np.append(banned, self.followees(node))
        proposals = [self.two_hop(node), self.nearest(node)]
        popular = self.popular
        if self.popular_policy == FILL:
            others = np.setdiff1d(np.concatenate(proposals), banned)
            missing = max(self.min_candidates - others.size, 0)
            new = popular[~np.isin(popular, banned) & ~np.isin(popular, others)]
            popular = new[:missing]  # most followed first
        proposals.append(popular)
        nodes = np.unique(np.concatenate(proposals).astype(np.int64))
        nodes = nodes[~np.isin(nodes, banned)]
        sources = np.column_stack([np.isin(nodes, found) for found in proposals])
        return Candidates(nodes, sources)
