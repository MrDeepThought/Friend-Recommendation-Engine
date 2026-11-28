"""Load an OGB link prediction dataset and turn its time split into link splits (spec 07).

The graph is undirected, so every message-passing graph holds each pair in both directions,
and the training collaborations of different years are merged into one edge. Validation and
test use the official positives and negatives unchanged. A validation or test positive may
already be connected by a collaboration of an earlier year: the one being predicted isn't in
the graph, but the pair is, and that is the task as OGB poses it.

The first call downloads and processes the dataset into ``root`` (``data/ogb``). OGB's files
are pickles, and since torch 2.6 ``torch.load`` refuses pickles that name classes it doesn't
know. Three ways are tried in turn, and the one used is recorded:

1. ``safe_globals``: ``weights_only`` stays on, and only the PyG and NumPy classes these
   files are known to hold are allowed;
2. ``no_weights_only``: ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`` for the call. A pickle can then
   run any code, so this relies on the files being the official ones;
3. ``numpy``: OGB's framework-free ``LinkPropPredDataset``, also with the variable set.
"""

import logging
import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from fblp.data.negatives import (
    contains,
    edge_keys,
    invalid_negatives,
    pair_keys,
    sample_random_negatives,
)
from fblp.data.split import LinkSplits

logger = logging.getLogger(__name__)

SAFE_GLOBALS = "safe_globals"
NO_WEIGHTS_ONLY = "no_weights_only"
NUMPY = "numpy"
_FORCE_VARIABLE = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
_OVERRIDE_VARIABLE = "TORCH_FORCE_WEIGHTS_ONLY_LOAD"

DISJOINT = "disjoint"
ALL = "all"
SUPERVISION_MODES = (DISJOINT, ALL)
_RNG_STREAM = 4


@dataclass(frozen=True)
class RawLinkData:
    """An OGB link dataset as plain tensors, edges ``[2, E]``.

    Attributes:
        name: OGB dataset name.
        num_nodes: Number of nodes.
        x: ``[N, F]`` node features.
        train_edge: Training edges, possibly with the same pair in several rows.
        train_weight, train_year: One value per training edge.
        valid_pos, valid_neg: Official validation positives and negatives.
        valid_weight, valid_year: One value per validation positive.
        test_pos, test_neg: Official test positives and negatives.
        test_year: One value per test positive.
        load_path: Which of the three ways loaded the files.
    """

    name: str
    num_nodes: int
    x: torch.Tensor
    train_edge: torch.Tensor
    train_weight: torch.Tensor
    train_year: torch.Tensor
    valid_pos: torch.Tensor
    valid_neg: torch.Tensor
    valid_weight: torch.Tensor
    valid_year: torch.Tensor
    test_pos: torch.Tensor
    test_neg: torch.Tensor
    test_year: torch.Tensor
    load_path: str


def _allowed_globals() -> list[Any]:
    """Return the classes that OGB's processed files and split files name."""
    import _codecs

    from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
    from torch_geometric.data.storage import GlobalStorage

    core = getattr(np, "_core", None) or np.core  # NumPy 2 renamed the module
    dtypes = {type(np.dtype(kind)) for kind in ("int32", "int64", "float32", "float64", "bool")}
    return [
        DataEdgeAttr,
        DataTensorAttr,
        GlobalStorage,
        # The split files were pickled by NumPy 1, under the old module name.
        (core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        _codecs.encode,
        *sorted(dtypes, key=lambda cls: cls.__name__),
    ]


@contextmanager
def _without_weights_only() -> Iterator[None]:
    """Let ``torch.load`` unpickle anything, for the duration of the block only."""
    previous = os.environ.get(_FORCE_VARIABLE)
    os.environ[_FORCE_VARIABLE] = "1"
    try:
        if os.environ.get(_OVERRIDE_VARIABLE, "0") not in ("0", ""):
            raise RuntimeError(f"{_OVERRIDE_VARIABLE} is set; unset it to use this fallback")
        yield
    finally:
        if previous is None:
            os.environ.pop(_FORCE_VARIABLE, None)
        else:
            os.environ[_FORCE_VARIABLE] = previous


def _read_pyg(name: str, root: Path) -> tuple[int, Any, Mapping[str, Any]]:
    """Return node count, node features and the split, through the PyG dataset."""
    from ogb.linkproppred import PygLinkPropPredDataset

    dataset = PygLinkPropPredDataset(name=name, root=str(root))
    graph = dataset[0]
    return int(graph.num_nodes), graph.x, dataset.get_edge_split()


def _read_numpy(name: str, root: Path) -> tuple[int, Any, Mapping[str, Any]]:
    """Return the same through OGB's NumPy dataset."""
    from ogb.linkproppred import LinkPropPredDataset

    dataset = LinkPropPredDataset(name=name, root=str(root))
    graph = dataset[0]
    return int(graph["num_nodes"]), graph["node_feat"], dataset.get_edge_split()


def _read_with_fallbacks(name: str, root: Path) -> tuple[str, tuple[int, Any, Mapping[str, Any]]]:
    """Try the three ways in order and return the name of the first that works."""

    def safe() -> Any:
        with torch.serialization.safe_globals(_allowed_globals()):
            return _read_pyg(name, root)

    def unrestricted() -> Any:
        with _without_weights_only():
            return _read_pyg(name, root)

    def plain() -> Any:
        with _without_weights_only():
            return _read_numpy(name, root)

    attempts: list[tuple[str, Callable[[], Any]]] = [
        (SAFE_GLOBALS, safe),
        (NO_WEIGHTS_ONLY, unrestricted),
        (NUMPY, plain),
    ]
    for number, (label, attempt) in enumerate(attempts, start=1):
        try:
            return label, attempt()
        except OSError:
            raise  # a download or disk problem: another way of loading wouldn't help
        except Exception as error:
            if number == len(attempts):
                raise
            logger.warning(
                "Loading %s with %s failed (%s: %s); trying %s",
                name,
                label,
                type(error).__name__,
                str(error).split("\n")[0][:200],
                attempts[number][0],
            )
    raise AssertionError("unreachable")


def _edges(part: Mapping[str, Any], key: str) -> torch.Tensor:
    """Return an OGB ``[E, 2]`` edge array as a ``[2, E]`` int64 tensor."""
    edges = torch.as_tensor(np.asarray(part[key]), dtype=torch.int64)
    if edges.ndim != 2 or edges.size(1) != 2:
        raise ValueError(f"Expected [E, 2] edges under {key!r}, got {tuple(edges.shape)}")
    return edges.t().contiguous()


def _values(part: Mapping[str, Any], key: str, size: int) -> torch.Tensor:
    values = torch.as_tensor(np.asarray(part[key])).reshape(-1).to(torch.int64)
    if values.numel() != size:
        raise ValueError(f"{key!r} holds {values.numel()} values for {size} edges")
    return values


def load_ogb(name: str, root: str | Path) -> RawLinkData:
    """Load a weighted, time-split OGB link dataset, downloading it on the first call.

    Args:
        name: For example ``"ogbl-collab"``.
        root: Folder the dataset lives in, normally ``data/ogb``.

    Returns:
        The node features and the official split.

    Raises:
        ValueError: If the dataset doesn't have the expected shape.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    load_path, (num_nodes, x, split) = _read_with_fallbacks(name, root)
    logger.info("Loaded %s with the %s path", name, load_path)

    train, valid, test = split["train"], split["valid"], split["test"]
    train_edge = _edges(train, "edge")
    valid_pos = _edges(valid, "edge")
    features = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    if features.ndim != 2 or features.size(0) != num_nodes:
        raise ValueError(f"Expected node features for {num_nodes} nodes, got {features.shape}")
    return RawLinkData(
        name=name,
        num_nodes=num_nodes,
        x=features,
        train_edge=train_edge,
        train_weight=_values(train, "weight", train_edge.size(1)),
        train_year=_values(train, "year", train_edge.size(1)),
        valid_pos=valid_pos,
        valid_neg=_edges(valid, "edge_neg"),
        valid_weight=_values(valid, "weight", valid_pos.size(1)),
        valid_year=_values(valid, "year", valid_pos.size(1)),
        test_pos=_edges(test, "edge"),
        test_neg=_edges(test, "edge_neg"),
        test_year=_values(test, "year", _edges(test, "edge").size(1)),
        load_path=load_path,
    )


# --- preprocessing ---------------------------------------------------------------


def check_supervision(cfg: DictConfig) -> None:
    """Refuse a model that supervision on all edges would leak into.

    With ``data.ogb.train_supervision=all`` every training positive is also an edge of the
    training graph. Link heuristics computed there would see the edge they have to predict,
    so only a GNN without heuristics may train this way (an approved exception to the leakage
    rules, for one comparison row).

    Args:
        cfg: A composed config. Facebook configs pass.

    Raises:
        ValueError: On an unknown mode, or ``all`` with heuristics or a non-GNN model.
    """
    if cfg.data.get("dataset") != "ogb":
        return
    mode = cfg.data.ogb.train_supervision
    if mode not in SUPERVISION_MODES:
        raise ValueError(
            f"Unknown data.ogb.train_supervision {mode!r}; use one of {SUPERVISION_MODES}"
        )
    if mode == ALL and ("conv" not in cfg.model or cfg.use_heuristics):
        raise ValueError(
            "data.ogb.train_supervision=all is only for a GNN without heuristics "
            "(model=graphsage use_heuristics=false): the training positives are in the graph, "
            "so features computed on it would leak them"
        )


def coalesce_pairs(
    edges: torch.Tensor, weight: torch.Tensor, year: torch.Tensor, num_nodes: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge the rows of every unordered pair, dropping self-loops.

    Args:
        edges: ``[2, E]`` edges in any direction, possibly repeated.
        weight, year: One value per row.
        num_nodes: Number of nodes.

    Returns:
        ``[2, U]`` distinct pairs, lower node ID first and sorted, with the summed weight and
        the latest year of each.
    """
    src, dst = edges.numpy()
    keep = src != dst
    low, high = np.minimum(src, dst)[keep], np.maximum(src, dst)[keep]
    keys, group = np.unique(pair_keys(low, high, num_nodes), return_inverse=True)
    summed = np.zeros(keys.size, dtype=np.int64)
    np.add.at(summed, group, weight.numpy()[keep])
    latest = np.full(keys.size, np.iinfo(np.int64).min)
    np.maximum.at(latest, group, year.numpy()[keep])
    pairs = np.stack([keys // num_nodes, keys % num_nodes])
    return torch.from_numpy(pairs), torch.from_numpy(summed), torch.from_numpy(latest)


def both_directions(pairs: torch.Tensor) -> torch.Tensor:
    """Return the edge set of distinct pairs: every pair forwards, then every pair reversed."""
    return torch.cat([pairs, pairs.flip(0)], dim=1)


def _distinct_pairs(num_nodes: int, *edge_sets: torch.Tensor) -> torch.Tensor:
    """Return the distinct unordered pairs of several edge sets, without self-loops."""
    edges = torch.cat(edge_sets, dim=1)
    unused = torch.zeros(edges.size(1), dtype=torch.int64)
    return coalesce_pairs(edges, unused, unused, num_nodes)[0]


def make_ogb_splits(
    raw: RawLinkData, data_cfg: DictConfig
) -> tuple[LinkSplits, pd.DataFrame, dict[str, np.ndarray]]:
    """Turn the official time split into message-passing graphs, supervision and negatives.

    ========== ============================================================
    ``disjoint`` a random ``disjoint_ratio`` of the distinct training pairs is the
               supervision (``train_pos``); the others are ``train_mp``
    ``all``    every training pair is both
    ========== ============================================================

    ``val_mp`` holds all training pairs and ``test_mp`` adds the validation positives
    (``use_valid_as_input``). The validation and test sets are the official ones.

    Args:
        raw: From :func:`load_ogb`.
        data_cfg: ``cfg.data``: ``ogb``, ``train_neg_pool_ratio`` and ``seed``.

    Returns:
        The splits without ranking sets or bucket tables; a table of the training pairs
        (``src, dst, weight, year, supervision``); and for ``val`` and ``test`` a mask of the
        official negatives that are known edges or self-loops.

    Raises:
        ValueError: On an invalid setting, or if a split would be empty.
    """
    settings = data_cfg.ogb
    mode = settings.train_supervision
    if mode not in SUPERVISION_MODES:
        raise ValueError(
            f"Unknown data.ogb.train_supervision {mode!r}; use one of {SUPERVISION_MODES}"
        )
    if mode == DISJOINT and not 0 < settings.disjoint_ratio < 1:
        raise ValueError(
            f"data.ogb.disjoint_ratio must be in (0, 1), got {settings.disjoint_ratio}"
        )
    if data_cfg.train_neg_pool_ratio <= 0:
        raise ValueError("data.train_neg_pool_ratio must be positive")
    n = raw.num_nodes

    recent = torch.ones(raw.train_edge.size(1), dtype=torch.bool)
    if settings.min_year is not None:
        recent = raw.train_year >= settings.min_year
    pairs, weight, year = coalesce_pairs(
        raw.train_edge[:, recent], raw.train_weight[recent], raw.train_year[recent], n
    )
    n_pairs = pairs.size(1)
    n_supervision = n_pairs if mode == ALL else round(settings.disjoint_ratio * n_pairs)
    if not 0 < n_supervision <= n_pairs or (mode == DISJOINT and n_supervision == n_pairs):
        raise ValueError(f"{n_pairs} training pairs are too few to split in {mode} mode")

    rng = np.random.default_rng([settings.seed, _RNG_STREAM])
    supervision = np.ones(n_pairs, dtype=bool)
    if mode == DISJOINT:
        supervision[:] = False
        supervision[rng.choice(n_pairs, size=n_supervision, replace=False)] = True
    chosen = torch.from_numpy(supervision)
    train_mp = both_directions(pairs if mode == ALL else pairs[:, ~chosen])
    # A random end comes first, as in the sampled negatives, so order tells nothing.
    train_pos = pairs[:, chosen].clone()
    swap = torch.from_numpy(rng.random(train_pos.size(1)) < 0.5)
    train_pos[:, swap] = train_pos[:, swap].flip(0)

    val_mp = both_directions(pairs)
    test_mp = val_mp
    if settings.use_valid_as_input:
        training = raw.train_edge[:, recent]
        test_mp = both_directions(_distinct_pairs(n, training, raw.valid_pos))
    full = both_directions(_distinct_pairs(n, raw.train_edge, raw.valid_pos, raw.test_pos))

    n_pool = round(data_cfg.train_neg_pool_ratio * train_pos.size(1))
    splits = LinkSplits(
        num_nodes=n,
        full=full,
        train_mp=train_mp,
        train_pos=train_pos,
        train_neg_pool=sample_random_negatives(n, full, n_pool, data_cfg.seed),
        val_mp=val_mp,
        val_pos=raw.valid_pos,
        val_neg=raw.valid_neg,
        test_mp=test_mp,
        test_pos=raw.test_pos,
        test_neg=raw.test_neg,
        node_attr=raw.x,
        directed=False,
        supervision=mode,
    )
    full_keys = edge_keys(full, n)
    invalid = {
        split: invalid_negatives(splits.neg(split), full_keys, n) for split in ("val", "test")
    }
    for split, mask in invalid.items():
        if mask.any():
            logger.info(
                "%d official %s negatives are known edges or self-loops: the binary protocol "
                "leaves them out, the official one keeps them",
                int(mask.sum()),
                split,
            )
    validate_ogb_splits(splits, raw)
    table = pd.DataFrame(
        {
            "src": pairs[0].numpy(),
            "dst": pairs[1].numpy(),
            "weight": weight.numpy(),
            "year": year.numpy(),
            "supervision": supervision,
        }
    )
    return splits, table, invalid


def validate_ogb_splits(splits: LinkSplits, raw: RawLinkData) -> None:
    """Check the leakage rules of a time split and raise on the first violation.

    Raises:
        ValueError: If a graph isn't symmetric or holds an edge from a later period, a
            supervision pair is in its own graph (``disjoint`` mode), or a training negative is
            a self-loop or a known edge.
    """
    n = splits.num_nodes
    keys = {split: edge_keys(splits.mp(split), n) for split in ("train", "val", "test")}
    for split in keys:
        if not np.array_equal(keys[split], edge_keys(splits.mp(split).flip(0), n)):
            raise ValueError(f"{split}_mp isn't undirected")
    for earlier, later in (("train", "val"), ("val", "test")):
        if not contains(keys[later], keys[earlier]).all():
            raise ValueError(f"{earlier}_mp holds an edge that {later}_mp lacks")
    training = edge_keys(both_directions(raw.train_edge), n)
    if not contains(training, keys["val"]).all():
        raise ValueError("Leakage: val_mp holds an edge that isn't a training edge")
    known = edge_keys(both_directions(torch.cat([raw.train_edge, raw.valid_pos], dim=1)), n)
    if not contains(known, keys["test"]).all():
        raise ValueError("Leakage: test_mp holds an edge that is neither training nor validation")

    supervision = pair_keys(*splits.train_pos.numpy(), n)
    in_graph = contains(keys["train"], supervision)
    if splits.supervision == DISJOINT and in_graph.any():
        raise ValueError("Leakage: train_pos overlaps train_mp")
    if splits.supervision == ALL and not in_graph.all():
        raise ValueError("In all mode every training positive must be in train_mp")
    if invalid_negatives(splits.train_neg_pool, edge_keys(splits.full, n), n).any():
        raise ValueError("Invalid train negatives: self-loops or known edges")


def _graph_row(edge_index: torch.Tensor, num_nodes: int) -> dict[str, float | int]:
    """Describe an undirected graph: nodes, pairs, neighbours per node and isolated nodes."""
    degree = np.bincount(edge_index[0].numpy(), minlength=num_nodes)
    return {
        "num_nodes": int(num_nodes),
        "num_pairs": int(edge_index.size(1)) // 2,
        "mean_degree": float(degree.mean()),
        "median_degree": float(np.median(degree)),
        "max_degree": int(degree.max()),
        "isolated_share": float((degree == 0).mean()),
    }


def _year_counts(year: torch.Tensor) -> dict[str, int]:
    values, counts = np.unique(year.numpy(), return_counts=True)
    return {str(v): int(c) for v, c in zip(values, counts, strict=True)}


def ogb_statistics(raw: RawLinkData, splits: LinkSplits) -> dict[str, Any]:
    """Return what the split cache records about the dataset.

    Returns:
        ``raw`` (official sizes), ``graph`` (one row per graph), ``years`` (edge rows per year
        and split) and ``unseen_nodes``: nodes of each evaluation split's pairs that have no
        training edge.
    """
    n = splits.num_nodes
    trained = np.bincount(splits.val_mp[0].numpy(), minlength=n) > 0
    unseen = {}
    for split in ("val", "test"):
        for name, pairs in (("pos", splits.pos(split)), ("neg", splits.neg(split))):
            nodes = np.unique(pairs.numpy())
            unseen[f"{split}_{name}"] = int((~trained[nodes]).sum())
    return {
        "raw": {
            "num_nodes": n,
            "num_attributes": int(raw.x.size(1)),
            "train_rows": int(raw.train_edge.size(1)),
            "valid_positives": int(raw.valid_pos.size(1)),
            "valid_negatives": int(raw.valid_neg.size(1)),
            "test_positives": int(raw.test_pos.size(1)),
            "test_negatives": int(raw.test_neg.size(1)),
        },
        "graph": {
            name: _graph_row(getattr(splits, field), n)
            for name, field in (
                ("train", "train_mp"),
                ("val", "val_mp"),
                ("test", "test_mp"),
                ("full", "full"),
            )
        },
        "years": {
            "train": _year_counts(raw.train_year),
            "valid": _year_counts(raw.valid_year),
            "test": _year_counts(raw.test_year),
        },
        "unseen_nodes": unseen,
    }
