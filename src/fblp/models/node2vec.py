"""Node2Vec embeddings of the training graph and the pair features built on them (spec 06, 3.2).

The embeddings are learned without labels, from random walks on the **undirected** view of
``train_mp``: directed walks get stuck at nodes without out-edges. One table serves training,
validation and test, because a classifier can't move between separately trained embedding
spaces. Validation and test edges therefore never reach Node2Vec (it is transductive, unlike
the GNNs).

Two backends learn the embeddings: ``torch_geometric.nn.Node2Vec`` (needs pyg-lib), and a
fallback of uniform walks in NumPy followed by gensim's skip-gram. Both sample uniform walks
only, which is Node2Vec with ``p = q = 1`` (DeepWalk walks).

Nodes without an edge in ``train_mp`` start no walk and keep a **zero** embedding.
"""

import hashlib
import logging
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from torch_geometric.utils import to_undirected

from fblp.data.split import LinkSplits
from fblp.features.store import FeatureStore, set_split
from fblp.utils import cache
from fblp.utils.device import get_device
from fblp.utils.env import get_capabilities

logger = logging.getLogger(__name__)

BACKENDS = ("pyg", "gensim")
# Bump when training changes what it produces, so that cached embeddings are recomputed.
EMBEDDING_VERSION = 1
_FILE = "embeddings.pt"


@dataclass(frozen=True)
class Node2VecParams:
    """Settings of the walks and of the skip-gram training.

    ``lr`` and ``batch_size`` belong to the PyG backend (SparseAdam); gensim keeps its own
    learning-rate schedule and uses ``gensim_workers`` threads.
    """

    embedding_dim: int = 64
    walk_length: int = 20  # nodes per walk
    context_size: int = 10  # nodes per skip-gram context
    walks_per_node: int = 10
    num_negative_samples: int = 1
    p: float = 1.0
    q: float = 1.0
    epochs: int = 5
    lr: float = 0.01
    batch_size: int = 128  # start nodes per step
    gensim_workers: int = 1  # more is faster but not repeatable

    def __post_init__(self) -> None:
        if self.p != 1 or self.q != 1:
            raise ValueError(
                f"Only uniform walks (p = q = 1) are supported, got p={self.p}, q={self.q}: "
                "pyg-lib samples uniform walks only, and the gensim fallback is DeepWalk"
            )
        if not 2 <= self.context_size <= self.walk_length:
            raise ValueError("Node2Vec needs 2 <= context_size <= walk_length")
        sizes = ("embedding_dim", "walks_per_node", "num_negative_samples", "epochs", "batch_size")
        if bad := [name for name in sizes if getattr(self, name) < 1]:
            raise ValueError(f"Node2Vec settings must be positive: {bad}")

    @classmethod
    def from_config(cls, model_cfg: DictConfig) -> "Node2VecParams":
        """Read the settings from ``cfg.model``."""
        return cls(**{name: model_cfg[name] for name in cls.__dataclass_fields__})


@dataclass
class Embeddings:
    """A trained embedding table.

    Attributes:
        z: ``[N, D]`` float32 embeddings; zero for nodes without a training edge.
        backend: ``"pyg"`` or ``"gensim"``.
        n_active: Nodes with at least one edge in ``train_mp``.
        losses: Mean training loss per epoch (PyG backend only).
        seconds: Training time.
        key: Cache key.
    """

    z: torch.Tensor
    backend: str
    n_active: int
    losses: list[float]
    seconds: float
    key: str = ""


def resolve_backend(preference: str = "auto") -> str:
    """Return the backend to use: ``auto`` picks PyG if its random walks are available.

    Raises:
        ValueError: If the name is unknown.
        RuntimeError: If PyG was asked for and its random walks aren't available.
    """
    available = get_capabilities()["pyg_random_walk_available"]
    if preference == "auto":
        return "pyg" if available else "gensim"
    if preference not in BACKENDS:
        raise ValueError(f"Unknown model.backend {preference!r}; use auto or one of {BACKENDS}")
    if preference == "pyg" and not available:
        raise RuntimeError("model.backend=pyg needs pyg-lib or torch-cluster")
    return preference


def random_walks(
    rowptr: np.ndarray, col: np.ndarray, starts: np.ndarray, length: int, rng: np.random.Generator
) -> np.ndarray:
    """Return uniform random walks of ``length`` nodes over a CSR adjacency, ``[W, length]``.

    Args:
        rowptr, col: Neighbours of node ``v`` are ``col[rowptr[v]:rowptr[v + 1]]``.
        starts: First node of every walk.
        length: Nodes per walk.
        rng: Random generator.

    Raises:
        ValueError: If a walk reaches a node without neighbours.
    """
    walks = np.empty((len(starts), length), dtype=np.int64)
    walks[:, 0] = starts
    degree = np.diff(rowptr)
    for step in range(1, length):
        current = walks[:, step - 1]
        if (degree[current] == 0).any():
            raise ValueError("A walk reached a node without neighbours")
        walks[:, step] = col[rowptr[current] + rng.integers(0, degree[current])]
    return walks


class _WalkCorpus:
    """Walks as lists of strings, one at a time, restartable as gensim requires."""

    def __init__(self, walks: np.ndarray, num_nodes: int) -> None:
        self.walks = walks
        self.tokens = np.array([str(node) for node in range(num_nodes)], dtype=object)

    def __iter__(self) -> Iterator[list[str]]:
        for walk in self.walks:
            yield self.tokens[walk].tolist()


def _train_pyg(
    edges: torch.Tensor,
    active: torch.Tensor,
    num_nodes: int,
    params: Node2VecParams,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, list[float]]:
    from torch_geometric.nn import Node2Vec

    torch.manual_seed(seed)  # initial weights, batch order, walks and negatives
    model = Node2Vec(
        edges,
        embedding_dim=params.embedding_dim,
        walk_length=params.walk_length,
        context_size=params.context_size,
        walks_per_node=params.walks_per_node,
        num_negative_samples=params.num_negative_samples,
        p=params.p,
        q=params.q,
        num_nodes=num_nodes,
        sparse=True,
    ).to(device)
    # Walks start at connected nodes only (the model's own loader would start one everywhere).
    loader = DataLoader(
        active.tolist(), batch_size=params.batch_size, shuffle=True, collate_fn=model.sample
    )
    optimiser = torch.optim.SparseAdam(list(model.parameters()), lr=params.lr)
    losses = []
    for epoch in range(1, params.epochs + 1):
        began, total = time.perf_counter(), 0.0
        model.train()
        for positive, negative in loader:
            optimiser.zero_grad()
            loss = model.loss(positive.to(device), negative.to(device))
            loss.backward()
            optimiser.step()
            total += loss.item()
        losses.append(total / len(loader))
        logger.info(
            "Node2Vec epoch %d/%d: loss %.4f in %.1f s",
            epoch,
            params.epochs,
            losses[-1],
            time.perf_counter() - began,
        )
    return model.embedding.weight.detach().cpu().float(), losses


def _train_gensim(
    edges: torch.Tensor,
    active: torch.Tensor,
    num_nodes: int,
    params: Node2VecParams,
    seed: int,
) -> torch.Tensor:
    try:
        from gensim.models import Word2Vec
    except ImportError as error:
        raise RuntimeError(
            "The gensim backend needs the optional extra: uv sync --extra node2vec"
        ) from error

    order = np.lexsort((edges[1].numpy(), edges[0].numpy()))
    source, target = edges[0].numpy()[order], edges[1].numpy()[order]
    rowptr = np.concatenate([[0], np.cumsum(np.bincount(source, minlength=num_nodes))])
    rng = np.random.default_rng(seed)
    starts = rng.permutation(np.tile(active.numpy(), params.walks_per_node))
    walks = random_walks(rowptr, target, starts, params.walk_length, rng)
    model = Word2Vec(
        sentences=_WalkCorpus(walks, num_nodes),
        vector_size=params.embedding_dim,
        window=params.context_size - 1,
        sg=1,
        negative=params.num_negative_samples,
        sample=0,  # no down-sampling of frequent nodes, as in the PyG backend
        min_count=1,
        epochs=params.epochs,
        seed=seed,
        workers=params.gensim_workers,
    )
    z = torch.zeros(num_nodes, params.embedding_dim)
    nodes = active.tolist()
    z[active] = torch.from_numpy(model.wv[[str(node) for node in nodes]].copy())
    return z


def train_embeddings(
    train_mp: torch.Tensor,
    num_nodes: int,
    params: Node2VecParams,
    seed: int,
    *,
    backend: str = "auto",
    device: str | torch.device = "cpu",
) -> Embeddings:
    """Learn Node2Vec embeddings on the undirected view of a graph.

    Args:
        train_mp: ``[2, E]`` directed training graph.
        num_nodes: Number of nodes.
        params: Walk and training settings.
        seed: Seeds the initial weights, walks and negatives.
        backend: ``auto``, ``pyg`` or ``gensim``.
        device: Device of the PyG backend. SparseAdam is best kept on the CPU.

    Returns:
        The embeddings; nodes without an edge are zero.

    Raises:
        ValueError: If the graph has no edges.
    """
    backend = resolve_backend(backend)
    edges = to_undirected(train_mp.cpu(), num_nodes=num_nodes)
    active = torch.unique(edges[0])
    if not active.numel():
        raise ValueError("The training graph has no edges to walk on")
    logger.info(
        "Node2Vec (%s backend): %d of %d nodes have a training edge",
        backend,
        active.numel(),
        num_nodes,
    )
    start = time.perf_counter()
    losses: list[float] = []
    if backend == "pyg":
        z, losses = _train_pyg(edges, active, num_nodes, params, seed, torch.device(device))
    else:
        z = _train_gensim(edges, active, num_nodes, params, seed)
    cold = torch.ones(num_nodes, dtype=torch.bool)
    cold[active] = False
    z[cold] = 0.0  # never walked from: negative samples are all that ever moved them
    if not torch.isfinite(z).all():
        raise RuntimeError("Node2Vec produced non-finite embeddings")
    seconds = round(time.perf_counter() - start, 3)
    return Embeddings(z, backend, int(active.numel()), losses, seconds)


def _graph_digest(edges: torch.Tensor) -> str:
    return hashlib.sha1(np.ascontiguousarray(edges.numpy()).tobytes()).hexdigest()


def build_embeddings(cfg: DictConfig, splits: LinkSplits) -> Embeddings:
    """Return the embeddings of the splits, training and caching them on the first call.

    The cache lives in ``<data cache>/node2vec/<key>/``; the key covers the settings, the seed
    and the backend, so every classifier of one configuration shares the same table.
    ``model.force_rebuild=true`` retrains. Splits without a cache folder aren't cached.

    Args:
        cfg: A config composed with ``model=node2vec``.
        splits: The splits; only ``train_mp`` is read.
    """
    params = Node2VecParams.from_config(cfg.model)
    backend = resolve_backend(cfg.model.backend)
    key = cache.cache_key(
        {
            "version": EMBEDDING_VERSION,
            "seed": int(cfg.seed),
            "backend": backend,
            "params": asdict(params),
        }
    )
    digest = _graph_digest(splits.train_mp)
    path = None
    if splits.cache_dir is not None:
        path = Path(splits.cache_dir) / "node2vec" / key / _FILE
        if path.is_file() and not cfg.model.force_rebuild:
            stored = cache.load_tensors(path)
            if stored.pop("graph") == digest:
                logger.info("Cache hit: %s", path)
                return Embeddings(**stored, key=key)
            logger.warning("The training graph changed since %s was written; retraining", path)
    device = get_device(cfg.model.device or cfg.device)
    result = train_embeddings(
        splits.train_mp,
        splits.num_nodes,
        params,
        int(cfg.seed),
        backend=backend,
        device=device,
    )
    result.key = key
    if path is not None:
        stored = {name: value for name, value in vars(result).items() if name != "key"}
        cache.save_tensors({**stored, "graph": digest}, path)
    return result


class Node2VecFeatures:
    """Pair features ``[z_s, z_d, z_s * z_d]``, followed by the link heuristics if wanted.

    Implements :class:`fblp.models.classical.PairFeatures`.

    Args:
        z: ``[N, D]`` node embeddings.
        store: Adds the cached link heuristics of a feature store; ``None`` for none.
        directed: ``False`` for an undirected graph: every pair is described with its lower
            node ID first, as the feature store does (spec 07, 3.3).
    """

    def __init__(
        self,
        z: torch.Tensor | np.ndarray,
        store: FeatureStore | None = None,
        *,
        directed: bool = True,
    ) -> None:
        self.directed = directed
        self.z = np.asarray(z, dtype=np.float32)
        self.store = store
        dim = self.z.shape[1]
        self.feature_names = [
            f"n2v_{part}_{i}" for part in ("s", "d", "prod") for i in range(1, dim + 1)
        ]
        if store is not None:
            self.feature_names += store.link_feature_names

    def matrix(
        self, split: str, pairs: np.ndarray, setname: str, rows: np.ndarray | None = None
    ) -> np.ndarray:
        """Return the features of ``pairs`` (or of the chosen ``rows`` of the set).

        Raises:
            ValueError: If the set doesn't belong to the split.
        """
        if set_split(setname) != split:
            raise ValueError(f"Set {setname!r} belongs to {set_split(setname)!r}, not {split!r}")
        pairs = np.asarray(pairs)
        chosen = pairs if rows is None else pairs[rows]
        if not self.directed:
            chosen = np.sort(chosen, axis=1)
        source, destination = self.z[chosen[:, 0]], self.z[chosen[:, 1]]
        parts = [source, destination, source * destination]
        if self.store is not None:
            # The cached table covers the whole set; rows are picked before the conversion.
            table = self.store.link_features(split, pairs, setname)[self.store.link_feature_names]
            if rows is not None:
                table = table.iloc[rows]
            parts.append(table.to_numpy(dtype=np.float64))
        return np.concatenate(parts, axis=1)
