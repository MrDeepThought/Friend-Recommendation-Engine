"""The recommendation engine: candidates, re-ranking, cold fallback and explanations.

A :class:`Recommender` serves one bundle. It speaks raw node IDs; internal node numbers never
leave it. Pairs are featurised with :func:`fblp.features.link.compute_link_features`, the
function training used, and scored by the same classes evaluation used
(:class:`fblp.models.classical.ClassicalScorer`, :class:`fblp.models.train_gnn.GNNScorer`).

Explanations describe the pair (common followees, paths, ...). They are **not** attributions
of the model's score.
"""

import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch

from fblp.features.graph_ops import SplitGraph
from fblp.features.link import LinkParams, build_registry, compute_link_features
from fblp.models import classical, train_gnn
from fblp.models.node2vec import Node2VecFeatures
from fblp.serve.bundle import GNN_MODELS, Bundle, load_bundle
from fblp.serve.candidates import POPULAR, CandidateGenerator, popularity_order, top_by_score

STRATEGY_MODEL = "model"
STRATEGY_FALLBACK = "popularity_fallback"
NODE_BUCKETS = ("warm", "lowdeg", "cold")
# Reason shown to the user -> link feature it comes from.
REASONS = {
    "common_followees": "inter_followees",
    "common_followers": "inter_followers",
    "n_paths_2": "n_paths_2",
    "adamic_adar": "adar_followee",
    "follows_back": "follows_back",
    "shortest_path": "shortest_path",
}
# The scorers choose features by split and set name; serving has one graph, called "test".
_SPLIT = "test"
_SET = "test_rank"


class UnknownNodeError(KeyError):
    """A raw node ID that isn't in the serving graph."""

    def __init__(self, node_id: int) -> None:
        super().__init__(f"node_id {node_id} not in serving graph")
        self.node_id = node_id

    def __str__(self) -> str:
        return str(self.args[0])


class EmptyBucketError(LookupError):
    """No node of the serving graph belongs to the requested bucket."""


@dataclass(frozen=True)
class Reasons:
    """What connects a source and a recommended node in the serving graph.

    ``shortest_path`` is ``None`` if there is no directed path within the search limit.
    """

    common_followees: int
    common_followers: int
    n_paths_2: int
    adamic_adar: float
    follows_back: bool
    shortest_path: int | None


@dataclass(frozen=True)
class RecommendationItem:
    """One recommended node. ``score`` is ``None`` for a popularity fallback."""

    rank: int
    node_id: int
    score: float | None
    candidate_sources: tuple[str, ...]
    reasons: Reasons | None


@dataclass(frozen=True)
class Recommendation:
    """The answer for one node.

    ``strategy`` is ``model``, or ``popularity_fallback`` for a node without any edge: the
    models know nothing about it, so the most-followed nodes are listed instead.
    """

    node_id: int
    run_id: str
    model: str
    strategy: str
    items: tuple[RecommendationItem, ...]


@dataclass(frozen=True)
class Ranking:
    """Every candidate of a source in recommended order, as node numbers.

    Attributes:
        strategy: ``model`` or ``popularity_fallback``.
        nodes: Candidates, best first.
        scores: Their model scores; ``None`` for the fallback.
        sources: The generators that proposed each node.
        features: The link features computed to score them, in the same order, or ``None``.
    """

    strategy: str
    nodes: np.ndarray
    scores: np.ndarray | None
    sources: list[list[str]]
    features: pd.DataFrame | None = None


@dataclass(frozen=True)
class NodeInfo:
    """Degrees and PageRank of a node in the serving graph."""

    node_id: int
    in_degree: int
    out_degree: int
    pagerank: float
    is_isolated: bool


@dataclass(frozen=True)
class EgoGraph:
    """The neighbourhood of a node.

    ``nodes`` are ``(node_id, role)`` with role ``center``, ``followee``, ``follower``,
    ``mutual`` or ``hop2``. ``edges`` are ``(source, target)`` follows among them.
    ``truncated`` says that a limit left nodes or edges out.
    """

    center: int
    nodes: tuple[tuple[int, str], ...]
    edges: tuple[tuple[int, int], ...]
    truncated: bool


class _RequestFeatures:
    """The link features of one request, computed on the serving graph.

    Stands in for a :class:`fblp.features.store.FeatureStore` in the scorers, and keeps the
    table it computed so that explanations can reuse it. One per request, so that requests
    don't share state.
    """

    def __init__(self, graph: SplitGraph, names: list[str], registry, params: LinkParams) -> None:
        self.graph = graph
        self.link_feature_names = names
        self.registry = registry
        self.params = params
        self.table: pd.DataFrame | None = None

    def link_features(self, split: str, pairs: np.ndarray, setname: str) -> pd.DataFrame:
        self.table, _ = compute_link_features(
            self.graph, pairs, self.link_feature_names, self.registry, self.params
        )
        return self.table


class _Cache:
    """A small thread-safe least-recently-used cache."""

    def __init__(self, size: int) -> None:
        self.size = size
        self._items: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key not in self._items:
                return None
            self._items.move_to_end(key)
            return self._items[key]

    def put(self, key, value) -> None:
        if self.size < 1:
            return
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                self._items.popitem(last=False)


class Recommender:
    """Recommendations from one serving bundle, safe to call from several threads.

    Use :meth:`load`.
    """

    def __init__(self, bundle: Bundle) -> None:
        self.bundle = bundle
        self.manifest = bundle.manifest
        self.run_id: str = self.manifest["run_id"]
        self.name: str = self.manifest["name"]
        graph = self.graph = bundle.graph
        self.raw_ids = bundle.raw_ids
        self._order = np.argsort(self.raw_ids, kind="stable")
        self._sorted_ids = self.raw_ids[self._order]

        self._registry = build_registry(self.manifest["graph_params"]["svd_k"])
        self._feature_names = list(self.manifest["link_feature_names"])
        # One thread: the server runs requests side by side already.
        self._params = LinkParams(**self.manifest["link_params"], num_threads=1)
        serve = self.manifest["serve"]
        self.generator = CandidateGenerator(graph.adj, serve["cand"], bundle.embeddings)
        most = max(serve["fallback_size"], 0)
        self._fallback = popularity_order(graph.in_degree, most + 1)  # + 1: the node itself
        self._fallback_size = most
        self._ego_edges = serve["ego"]["max_edges"]
        self._cache = _Cache(serve["cache_size"])
        self._load_model()
        self._warm_up()

    @classmethod
    def load(cls, bundle_dir: str | Path) -> "Recommender":
        """Load the bundle in ``bundle_dir``."""
        return cls(load_bundle(bundle_dir))

    def _load_model(self) -> None:
        folder, model = self.bundle.folder, self.manifest["model"]
        self._classical = None
        self._network = None
        if model in GNN_MODELS:
            network, scaler, _ = train_gnn.load_checkpoint(folder)
            self._network = (network, scaler, torch.from_numpy(self.bundle.embeddings))
            return
        payload = classical.load_model(folder)
        self._classical = payload["estimator"]
        expected = payload["feature_names"]
        found = self._pair_features(self._request_features()).feature_names
        if list(found) != list(expected):
            raise ValueError("The bundle's features don't match what the model was fitted on")

    def _warm_up(self) -> None:
        """Compute every lazy part of the graph now, before requests run side by side."""
        pairs = np.array([[0, min(1, self.graph.num_nodes - 1)]], dtype=np.int64)
        self._request_features().link_features(_SPLIT, pairs, _SET)
        compute_link_features(self.graph, pairs, list(REASONS.values()), self._registry)
        self._scores(pairs, self._request_features())

    # --- lookups ----------------------------------------------------------------

    def index_of(self, node_id: int) -> int:
        """Return the node number of a raw ID.

        Raises:
            UnknownNodeError: If the serving graph doesn't hold it.
        """
        position = np.searchsorted(self._sorted_ids, node_id) if 0 <= node_id < 2**63 else None
        if (
            position is None
            or position >= self._sorted_ids.size
            or self._sorted_ids[position] != node_id
        ):
            raise UnknownNodeError(node_id)
        return int(self._order[position])

    def node_info(self, node_id: int) -> NodeInfo:
        """Return degrees and PageRank of a node."""
        node = self.index_of(node_id)
        return NodeInfo(
            node_id=int(node_id),
            in_degree=int(self.graph.in_degree[node]),
            out_degree=int(self.graph.out_degree[node]),
            pagerank=float(self.graph.pagerank[node]),
            is_isolated=bool(self.graph.total_degree[node] == 0),
        )

    def random_node(
        self, bucket: Literal["warm", "lowdeg", "cold"] = "warm", seed: int | None = None
    ) -> int:
        """Return a random node: ``warm`` has an edge, ``lowdeg`` at least one and at most
        ``lowdeg_threshold``, ``cold`` none.

        Raises:
            ValueError: On an unknown bucket.
            EmptyBucketError: If no node belongs to the bucket.
        """
        degree = self.graph.total_degree
        if bucket == "warm":
            chosen = degree > 0
        elif bucket == "lowdeg":
            chosen = (degree > 0) & (degree <= self.manifest["lowdeg_threshold"])
        elif bucket == "cold":
            chosen = degree == 0
        else:
            raise ValueError(f"Unknown bucket {bucket!r}; use one of {NODE_BUCKETS}")
        pool = np.flatnonzero(chosen)
        if not pool.size:
            raise EmptyBucketError(f"no {bucket} node in the serving graph")
        node = np.random.default_rng(seed).choice(pool)
        return int(self.raw_ids[node])

    # --- scoring ----------------------------------------------------------------

    def _request_features(self) -> _RequestFeatures:
        return _RequestFeatures(self.graph, self._feature_names, self._registry, self._params)

    def _pair_features(self, features: _RequestFeatures) -> classical.PairFeatures:
        """Describe pairs to a classical model the way training did."""
        heuristics = self.manifest["use_heuristics"]
        if self.manifest["model"] == "node2vec":
            return Node2VecFeatures(self.bundle.embeddings, features if heuristics else None)
        return classical.HeuristicFeatures(features)

    def _scores(self, pairs: np.ndarray, features: _RequestFeatures) -> np.ndarray:
        """Score pairs of node numbers with the bundled model."""
        if not len(pairs):
            return np.empty(0, dtype=np.float64)
        if self._network is None:
            scorer = classical.ClassicalScorer(self._classical, self._pair_features(features))
        else:
            network, scaler, z = self._network
            scorer = train_gnn.GNNScorer(
                network, None, features, scaler, torch.device("cpu")
            ).with_embeddings(_SPLIT, z)
        score = scorer.query_scorer(_SPLIT, pairs, _SET)
        return np.asarray(score(np.arange(len(pairs))), dtype=np.float64)

    @torch.inference_mode()
    def score_pairs(self, raw_pairs: np.ndarray | Sequence) -> np.ndarray:
        """Score ``[P, 2]`` pairs ``(source, destination)`` of raw IDs.

        Scores are model outputs on the serving graph: higher means more likely, and they
        are comparable only within one model. For a pair that is already an edge, the model
        sees that edge, which it never did in training.

        Raises:
            UnknownNodeError: On an ID that isn't in the serving graph.
            ValueError: If the pairs don't have shape ``[P, 2]``.
        """
        raw_pairs = np.asarray(raw_pairs, dtype=object)
        if raw_pairs.ndim != 2 or raw_pairs.shape[1] != 2:
            raise ValueError("pairs must have shape [P, 2]")
        pairs = np.array(
            [[self.index_of(int(s)), self.index_of(int(d))] for s, d in raw_pairs], dtype=np.int64
        )
        return self._scores(pairs, self._request_features())

    @torch.inference_mode()
    def rank(self, node: int, exclude_existing: bool = True) -> Ranking:
        """Rank every candidate of a node number (stage 1 and stage 2)."""
        if self.graph.total_degree[node] == 0:
            popular = self._fallback[self._fallback != node][: self._fallback_size]
            return Ranking(STRATEGY_FALLBACK, popular, None, [[POPULAR]] * len(popular))
        found = self.generator.generate(node, exclude_existing)
        pairs = np.column_stack([np.full(found.nodes.size, node), found.nodes])
        features = self._request_features()
        scores = self._scores(pairs, features)
        rows = np.arange(found.nodes.size)
        order = top_by_score(rows, scores, rows.size)  # ties go to the lower node number
        table = None if features.table is None else features.table.iloc[order]
        return Ranking(
            STRATEGY_MODEL,
            found.nodes[order],
            scores[order],
            [found.labels(row) for row in order],
            table,
        )

    def _reasons(self, node: int, ranking: Ranking, k: int) -> list[Reasons]:
        """Describe the top ``k`` pairs, reusing the scoring features where they suffice."""
        names = list(REASONS.values())
        table = ranking.features
        if table is None or not set(names) <= set(table.columns):
            top = ranking.nodes[:k]
            pairs = np.column_stack([np.full(top.size, node), top])
            table, _ = compute_link_features(self.graph, pairs, names, self._registry, self._params)
        limit = self._params.path_limit
        found = []
        for row in table.head(k).to_dict("records"):
            values = {reason: row[feature] for reason, feature in REASONS.items()}
            found.append(
                Reasons(
                    common_followees=int(values["common_followees"]),
                    common_followers=int(values["common_followers"]),
                    n_paths_2=int(values["n_paths_2"]),
                    adamic_adar=float(values["adamic_adar"]),
                    follows_back=bool(values["follows_back"]),
                    shortest_path=None
                    if values["shortest_path"] > limit
                    else int(values["shortest_path"]),
                )
            )
        return found

    @torch.inference_mode()
    def _recommend(
        self, node_id: int, k: int, exclude_existing: bool, explain: bool
    ) -> Recommendation:
        node = self.index_of(node_id)
        ranking = self.rank(node, exclude_existing)
        count = min(k, ranking.nodes.size)
        model = ranking.strategy == STRATEGY_MODEL
        reasons = self._reasons(node, ranking, count) if explain and model and count else None
        items = tuple(
            RecommendationItem(
                rank=position + 1,
                node_id=int(self.raw_ids[ranking.nodes[position]]),
                score=float(ranking.scores[position]) if model else None,
                candidate_sources=tuple(ranking.sources[position]),
                reasons=None if reasons is None else reasons[position],
            )
            for position in range(count)
        )
        return Recommendation(int(node_id), self.run_id, self.name, ranking.strategy, items)

    def lookup(
        self, node_id: int, k: int = 10, exclude_existing: bool = True, explain: bool = True
    ) -> tuple[Recommendation, bool]:
        """Like :meth:`recommend`, also saying whether the answer came from the cache."""
        if k < 1:
            raise ValueError("k must be at least 1")
        key = (int(node_id), int(k), bool(exclude_existing), bool(explain), self.run_id)
        cached = self._cache.get(key)
        if cached is not None:
            return cached, True
        found = self._recommend(*key[:4])
        self._cache.put(key, found)
        return found, False

    def recommend(
        self, node_id: int, k: int = 10, exclude_existing: bool = True, explain: bool = True
    ) -> Recommendation:
        """Recommend up to ``k`` nodes for a node to follow.

        Args:
            node_id: Raw ID of the source.
            k: Recommendations wanted; fewer if there are fewer candidates.
            exclude_existing: Leave out the nodes it already follows.
            explain: Add :class:`Reasons` to each recommendation (not for the fallback).

        Raises:
            UnknownNodeError: If the serving graph doesn't hold the node.
            ValueError: If ``k`` isn't positive.
        """
        return self.lookup(node_id, k, exclude_existing, explain)[0]

    # --- neighbourhoods ----------------------------------------------------------

    def ego_graph(self, node_id: int, hops: int = 1, max_neighbors: int = 50) -> EgoGraph:
        """Return the neighbourhood of a node, for drawing.

        Neighbours are kept mutual first, then followees, then followers, each the most
        followed first. With ``hops=2`` up to ``max_neighbors`` further nodes are added,
        those connected to the most kept neighbours first.

        Raises:
            UnknownNodeError: If the serving graph doesn't hold the node.
            ValueError: If ``hops`` isn't 1 or 2, or ``max_neighbors`` isn't positive.
        """
        if hops not in (1, 2):
            raise ValueError("hops must be 1 or 2")
        if max_neighbors < 1:
            raise ValueError("max_neighbors must be positive")
        center = self.index_of(node_id)
        graph = self.graph

        def row(matrix, node: int) -> np.ndarray:
            return matrix.indices[matrix.indptr[node] : matrix.indptr[node + 1]]

        followees, followers = row(graph.adj, center), row(graph.adj_t, center)
        near = np.union1d(followees, followers).astype(np.int64)
        near = near[near != center]
        follows, followed = np.isin(near, followees), np.isin(near, followers)
        priority = np.where(follows & followed, 0, np.where(follows, 1, 2))
        order = np.lexsort((near, -graph.in_degree[near], priority))
        truncated = near.size > max_neighbors
        order = order[:max_neighbors]
        kept = near[order]
        names = np.array(["mutual", "followee", "follower"])[priority[order]]
        roles = [(center, "center"), *zip(kept.tolist(), names.tolist(), strict=True)]

        if hops == 2 and kept.size:
            reached = np.asarray(graph.adj_und[kept].sum(axis=0)).ravel()
            reached[near] = 0
            reached[center] = 0
            further = np.flatnonzero(reached)
            truncated |= further.size > max_neighbors
            chosen = top_by_score(further, reached[further], max_neighbors)
            roles += [(int(node), "hop2") for node in chosen]

        nodes = np.array([node for node, _ in roles], dtype=np.int64)
        among = graph.adj[nodes][:, nodes].tocoo()
        sources, targets = nodes[among.row], nodes[among.col]
        # Edges of the center first, so that a limit never cuts those.
        away = (sources != center) & (targets != center)
        order = np.lexsort((targets, sources, away))
        truncated |= order.size > self._ego_edges
        order = order[: self._ego_edges]
        raw = self.raw_ids
        return EgoGraph(
            center=int(node_id),
            nodes=tuple((int(raw[node]), role) for node, role in roles),
            edges=tuple(
                (int(raw[s]), int(raw[d]))
                for s, d in zip(sources[order], targets[order], strict=True)
            ),
            truncated=bool(truncated),
        )
