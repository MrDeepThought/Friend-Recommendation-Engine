"""Leakage-safe edge split around PyG ``RandomLinkSplit``, shared by every model.

Rule used everywhere downstream: features for a pair from split X are computed on ``X_mp``
only.
"""

import logging
import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.transforms import RandomLinkSplit

from fblp.data.negatives import (
    contains,
    edge_keys,
    invalid_negatives,
    sample_random_negatives,
)

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
EVAL_SPLITS = ("val", "test")
EDGE_FIELDS = (
    "full",
    "train_mp",
    "train_pos",
    "train_neg_pool",
    "val_mp",
    "val_pos",
    "val_neg",
    "test_mp",
    "test_pos",
    "test_neg",
)
_RNG_STREAM = 2


@dataclass
class LinkSplits:
    """Message-passing graphs, supervision edges and evaluation sets. Edges are ``[2, E]``.

    Attributes:
        num_nodes: Number of nodes in the (sampled) graph.
        full: The (sampled) graph. Used **only** to exclude known edges from negatives.
        train_mp: Message-passing / feature graph for training.
        train_pos: Training supervision edges, after the label cap.
        train_neg_pool: Fixed pool of training negatives shared by every model.
        val_mp: Feature graph for validation (``train_mp`` plus all training supervision).
        val_pos, val_neg: The validation binary set.
        test_mp: Feature graph for test (``val_mp`` plus all validation edges).
        test_pos, test_neg: The test binary set.
        ranking: ``{"val" | "test": table}`` of hard ranking candidates.
        buckets: ``{"val_binary" | "test_binary" | "val_rank" | "test_rank": table}``.
            Binary tables follow the order positives then negatives.
        raw_ids: Raw node ID of every node, ``raw_ids[new_id]``.
        meta: Sizes, bucket counts, timings and the data config.
        cache_dir: Folder the splits were loaded from.
        node_attr: ``[N, A]`` node features that come with the dataset; ``None`` if it has none.
        directed: ``False`` if every message-passing graph holds each edge in both directions.
        supervision: ``disjoint``, or ``all`` (spec 07 only): the training positives are also
            in ``train_mp``.
    """

    num_nodes: int
    full: torch.Tensor
    train_mp: torch.Tensor
    train_pos: torch.Tensor
    train_neg_pool: torch.Tensor
    val_mp: torch.Tensor
    val_pos: torch.Tensor
    val_neg: torch.Tensor
    test_mp: torch.Tensor
    test_pos: torch.Tensor
    test_neg: torch.Tensor
    ranking: dict[str, pd.DataFrame] = field(default_factory=dict)
    buckets: dict[str, pd.DataFrame] = field(default_factory=dict)
    raw_ids: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    cache_dir: Path | None = None
    node_attr: torch.Tensor | None = None
    directed: bool = True
    supervision: str = "disjoint"

    def mp(self, split: str) -> torch.Tensor:
        """Return the message-passing graph of ``"train"``, ``"val"`` or ``"test"``."""
        return getattr(self, f"{_check_split(split)}_mp")

    def pos(self, split: str) -> torch.Tensor:
        """Return the supervision (positive) edges of a split."""
        return getattr(self, f"{_check_split(split)}_pos")

    def neg(self, split: str) -> torch.Tensor:
        """Return the negatives of a split: the pool for train, the binary set otherwise."""
        split = _check_split(split)
        return self.train_neg_pool if split == "train" else getattr(self, f"{split}_neg")


def _check_split(split: str) -> str:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; use one of {SPLITS}")
    return split


@contextmanager
def _seeded(seed: int) -> Iterator[None]:
    """Seed the two generators ``RandomLinkSplit`` uses, then restore their old states."""
    python_state = random.getstate()
    with torch.random.fork_rng(devices=[]):
        random.seed(seed)  # negative sampling
        torch.default_generator.manual_seed(seed)  # edge permutation
        try:
            yield
        finally:
            random.setstate(python_state)


def _subsample(edges: torch.Tensor, size: int, rng: np.random.Generator) -> torch.Tensor:
    """Keep ``size`` random columns, preserving their order."""
    if size >= edges.size(1):
        return edges.clone()
    keep = np.sort(rng.choice(edges.size(1), size=size, replace=False))
    return edges[:, torch.from_numpy(keep)]


def _cap_eval(
    pos: torch.Tensor, neg: torch.Tensor, cap: int | None, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cap evaluation positives and scale the negatives by the same factor."""
    if cap is None or cap >= pos.size(1):
        return pos.clone(), neg.clone()
    n_neg = round(neg.size(1) * cap / pos.size(1))
    return _subsample(pos, cap, rng), _subsample(neg, n_neg, rng)


def make_link_splits(
    data: Data,
    split_cfg: Any,
    label_caps: Any,
    train_neg_pool_ratio: float,
    seed: int,
) -> LinkSplits:
    """Split a directed graph into message-passing graphs, supervision edges and negatives.

    Args:
        data: The (sampled) graph, without duplicate edges or self-loops.
        split_cfg: ``num_val``, ``num_test``, ``disjoint_train_ratio`` and ``seed``.
        label_caps: ``train_pos``, ``val_pos`` and ``test_pos`` limits; ``None`` is no cap.
        train_neg_pool_ratio: Size of the training negative pool per training positive.
        seed: Seed for label caps and training negatives.

    Returns:
        The splits, without ranking sets or bucket tables.

    Raises:
        ValueError: If the ratios would leak supervision edges or empty a split.
    """
    ratio = split_cfg.disjoint_train_ratio
    if not 0 < ratio < 1:
        # At 0, RandomLinkSplit reuses the message-passing edges as supervision edges.
        raise ValueError(f"data.split.disjoint_train_ratio must be in (0, 1), got {ratio}")
    if train_neg_pool_ratio <= 0:
        raise ValueError("data.train_neg_pool_ratio must be positive")
    for name in ("train_pos", "val_pos", "test_pos"):
        if label_caps[name] is not None and label_caps[name] < 1:
            raise ValueError(f"data.label_caps.{name} must be positive or null")

    transform = RandomLinkSplit(
        num_val=split_cfg.num_val,
        num_test=split_cfg.num_test,
        is_undirected=False,
        disjoint_train_ratio=float(ratio),
        add_negative_train_samples=False,  # training negatives come from the fixed pool
        neg_sampling_ratio=1.0,
        split_labels=True,
    )
    graph = Data(edge_index=data.edge_index, num_nodes=data.num_nodes)
    with _seeded(split_cfg.seed):
        train_data, val_data, test_data = transform(graph)

    num_nodes = int(data.num_nodes)
    full = data.edge_index
    full_keys = edge_keys(full, num_nodes)
    rng = np.random.default_rng([seed, _RNG_STREAM])

    train_pos = train_data.pos_edge_label_index
    if label_caps["train_pos"] is not None:
        train_pos = _subsample(train_pos, label_caps["train_pos"], rng)

    evaluation: dict[str, torch.Tensor] = {}
    for name, part in (("val", val_data), ("test", test_data)):
        pos = part.pos_edge_label_index
        neg = part.neg_edge_label_index
        bad = torch.from_numpy(invalid_negatives(neg, full_keys, num_nodes))
        if bad.any():
            logger.warning("Dropping %d invalid %s negatives", int(bad.sum()), name)
            neg = neg[:, ~bad]
        pos, neg = _cap_eval(pos, neg, label_caps[f"{name}_pos"], rng)
        evaluation[f"{name}_pos"], evaluation[f"{name}_neg"] = pos, neg

    n_pool = round(train_neg_pool_ratio * train_pos.size(1))
    train_neg_pool = sample_random_negatives(num_nodes, full, n_pool, seed)

    splits = LinkSplits(
        num_nodes=num_nodes,
        full=full.clone(),
        train_mp=train_data.edge_index.clone(),
        train_pos=train_pos.clone(),
        train_neg_pool=train_neg_pool,
        val_mp=val_data.edge_index.clone(),
        test_mp=test_data.edge_index.clone(),
        **evaluation,
    )
    empty = [name for name in EDGE_FIELDS if getattr(splits, name).size(1) == 0]
    if empty:
        raise ValueError(f"The graph is too small for these split ratios; empty: {empty}")
    validate_splits(splits)
    return splits


def validate_splits(splits: LinkSplits) -> None:
    """Check the leakage invariants of spec 02 and raise on the first violation.

    Raises:
        ValueError: If a supervision edge is in its own feature graph, positives overlap
            across splits, or a negative is a self-loop or a known edge.
    """
    n = splits.num_nodes
    positives = {split: edge_keys(splits.pos(split), n) for split in SPLITS}
    for split in SPLITS:
        if contains(edge_keys(splits.mp(split), n), positives[split]).any():
            raise ValueError(f"Leakage: {split}_pos overlaps {split}_mp")
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        if contains(positives[first], positives[second]).any():
            raise ValueError(f"Leakage: {first}_pos overlaps {second}_pos")
    full_keys = edge_keys(splits.full, n)
    for split in SPLITS:
        if invalid_negatives(splits.neg(split), full_keys, n).any():
            raise ValueError(f"Invalid {split} negatives: self-loops or known edges")
