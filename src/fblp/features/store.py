"""Cached, per-split feature tables for every model (spec 03, section 4.4).

The cache lives in ``<data cache>/features/<features_key>/``:

* ``node_{split}.pt``: standardised node features, with the training statistics;
* ``link_{split}_{setname}.parquet``: link features, one row per pair;
* ``meta.json``: what the files were computed from, and the time each feature family took.
"""

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from fblp.data.split import SPLITS, LinkSplits
from fblp.features.graph_ops import GraphParams, SplitGraph
from fblp.features.link import LinkParams, as_pair_array, build_registry, compute_link_features
from fblp.features.node import (
    AnchorParams,
    choose_anchors,
    compute_node_features,
    node_feature_names,
)
from fblp.utils import cache

logger = logging.getLogger(__name__)

# Bump when a feature definition changes, so that old caches are recomputed.
FEATURE_VERSION = 1
# Cached pair sets and the split whose graph features them.
SET_SPLITS = {
    "train_pool": "train",
    "val_binary": "val",
    "test_binary": "test",
    "val_rank": "val",
    "test_rank": "test",
}


def constant_columns(table: pd.DataFrame) -> list[str]:
    """Return the columns that hold a single value (including all-zero columns)."""
    values = table.to_numpy()
    if not len(values):
        return list(table.columns)
    same = (values == values[0]).all(axis=0)
    return [name for name, constant in zip(table.columns, same, strict=True) if constant]


def set_split(setname: str) -> str:
    """Return the split whose graph features a named pair set.

    Raises:
        ValueError: If the set name is unknown.
    """
    if setname not in SET_SPLITS:
        raise ValueError(f"Unknown set {setname!r}; use one of {tuple(SET_SPLITS)}")
    return SET_SPLITS[setname]


def set_pairs(splits: LinkSplits, setname: str) -> np.ndarray:
    """Return the ``[P, 2]`` pairs of a named set, in the order of its feature table.

    * ``train_pool``: the training positives, then the training negative pool;
    * ``val_binary``, ``test_binary``: positives, then negatives (the order of the binary
      bucket table);
    * ``val_rank``, ``test_rank``: ``(src, cand)`` of the ranking table, row by row.

    Raises:
        ValueError: If the set name is unknown.
    """
    split = set_split(setname)
    if setname.endswith("_rank"):
        return splits.ranking[split][["src", "cand"]].to_numpy(dtype=np.int64)
    edges = torch.cat([splits.pos(split), splits.neg(split)], dim=1)
    return edges.numpy().T.copy()


def _digest(array: np.ndarray) -> str:
    header = f"{array.dtype}{array.shape}".encode()
    return hashlib.sha1(header + np.ascontiguousarray(array).tobytes()).hexdigest()


class FeatureStore:
    """Node and link features of every split, computed on that split's graph and cached.

    Statistics that must agree across splits come from the training graph: the node feature
    mean and standard deviation, the anchor nodes, the orientation of the singular vectors
    and the starting Katz ``alpha``.

    Undirected splits (spec 07) take only features that ignore direction, and every pair is
    oriented lower node ID first before featurising, so that a pair and its reverse are
    described alike. With ``node_features.attributes`` the dataset's own node features, as
    given, come before the structural ones; ``node_features.structural=false`` leaves those
    out.

    Args:
        cfg: A composed config with ``node_features`` and ``link_features``.
        splits: The splits to featurise. Without ``splits.cache_dir`` nothing is written.

    Raises:
        ValueError: If the config names an unknown feature, asks for node attributes the
            dataset doesn't have, or lists a directed feature for undirected splits.
    """

    def __init__(self, cfg: DictConfig, splits: LinkSplits) -> None:
        self.splits = splits
        node = OmegaConf.to_container(cfg.node_features, resolve=True)
        link = OmegaConf.to_container(cfg.link_features, resolve=True)
        runtime = link.pop("runtime")
        self._force_rebuild = bool(runtime.pop("force_rebuild"))

        self._anchor_params = AnchorParams(**node["anchor_ppr"])
        self._graph_params = GraphParams(
            damping=node["pagerank"]["damping"],
            pagerank_tol=float(node["pagerank"]["tol"]),
            pagerank_max_iter=node["pagerank"]["max_iter"],
            katz_alpha=float(node["katz"]["alpha"]),
            katz_beta=float(node["katz"]["beta"]),
            katz_tol=float(node["katz"]["tol"]),
            katz_max_iter=node["katz"]["max_iter"],
            svd_k=link["svd"]["k"],
        )
        self._link_params = LinkParams(
            ppr_alpha=link["ppr"]["alpha"],
            ppr_max_iter=link["ppr"]["max_iter"],
            path_limit=link["shortest_path"]["limit"],
            **runtime,
        )
        self._node_enabled = list(node["features"])
        self._attributes = bool(node.get("attributes", False))
        self._structural = bool(node.get("structural", True))
        if not (self._attributes or self._structural):
            raise ValueError("The node features need attributes, structural features or both")
        if self._attributes and splits.node_attr is None:
            raise ValueError("node_features.attributes needs a dataset with node features")
        n_attributes = splits.node_attr.size(1) if self._attributes else 0
        self.node_feature_names = [f"attr_{i}" for i in range(1, n_attributes + 1)]
        if self._structural:
            self.node_feature_names += node_feature_names(
                self._node_enabled, self._anchor_params.n_anchors
            )
        self._registry = build_registry(self._graph_params.svd_k)
        listed = [f.name for f in self._registry.select(list(link["features"]))]
        excluded = set(link.get("exclude", []))
        if unlisted := excluded - set(listed):
            raise ValueError(f"Excluded link features aren't listed: {sorted(unlisted)}")
        self.link_feature_names = [name for name in listed if name not in excluded]
        if not splits.directed:
            if directed := [n for n in self.link_feature_names if self._registry[n].directed_only]:
                raise ValueError(
                    f"These link features need a directed graph: {directed}; "
                    "use features@link_features=link_undirected"
                )

        # Runtime settings don't change any value, so they aren't part of the key.
        keyed = {"node": node, "link": link}
        self.features_key = cache.cache_key(keyed)
        self.folder: Path | None = None
        if splits.cache_dir is not None:
            self.folder = Path(splits.cache_dir) / "features" / self.features_key

        self._graphs: dict[str, SplitGraph] = {}
        self._nodes: dict[str, dict[str, Any]] = {}
        self._inputs: dict[str, torch.Tensor] = {}
        self.meta = self._load_meta(keyed)

    # --- metadata ----------------------------------------------------------------

    def _load_meta(self, keyed: dict[str, Any]) -> dict[str, Any]:
        """Return the stored metadata if it matches these graphs, else an empty record."""
        fingerprint = {s: _digest(self.splits.mp(s).numpy()) for s in SPLITS}
        fresh = {
            "feature_version": FEATURE_VERSION,
            "data_key": self.splits.meta.get("data_key"),
            "features_key": self.features_key,
            "config": keyed,
            "num_nodes": self.splits.num_nodes,
            "graph_fingerprint": fingerprint,
            "node_feature_names": self.node_feature_names,
            "link_feature_names": self.link_feature_names,
            "anchors": None,
            "katz_alpha": {},
            "files": {},
        }
        if self.folder is None or self._force_rebuild:
            return fresh
        path = self.folder / "meta.json"
        if not path.is_file():
            return fresh
        stored = json.loads(path.read_text())
        for field in ("feature_version", "graph_fingerprint", "num_nodes"):
            if stored.get(field) != fresh[field]:
                logger.warning("%s changed since %s was written; recomputing", field, self.folder)
                return fresh
        return stored

    def _record(self, split: str, filename: str, entry: dict[str, Any]) -> None:
        """Add a finished file to ``meta.json``."""
        self.meta["files"][filename] = entry
        graph = self._graphs[split]
        if "_katz_result" in vars(graph):  # only if Katz was computed
            self.meta["katz_alpha"][split] = graph.katz_alpha
        if self.folder is not None:
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / "meta.json").write_text(json.dumps(self.meta, indent=2) + "\n")

    def _cached(self, filename: str) -> Path | None:
        """Return the path of a finished cache file, or ``None``."""
        if self.folder is None or filename not in self.meta["files"]:
            return None
        path = self.folder / filename
        return path if path.is_file() else None

    @property
    def link_params(self) -> LinkParams:
        """The pair-level parameters of :func:`fblp.features.link.compute_link_features`."""
        return self._link_params

    def graph_for(self, edge_index: torch.Tensor) -> SplitGraph:
        """Return a graph of the same nodes, featurised as a later split's graph is.

        Its singular vectors are oriented like the training graph's and its Katz ``alpha``
        starts from the training value, so its columns mean what the model learned. Serving
        uses this for graphs that aren't a split.
        """
        return SplitGraph(
            edge_index, self.splits.num_nodes, self._graph_params, reference=self._graph("train")
        )

    def node_features_for(self, graph: SplitGraph) -> torch.Tensor:
        """Return the node features of any graph, standardised with the training statistics.

        For a split's graph the result equals :meth:`node_features` of that split.
        """
        parts = [self.splits.node_attr.float()] if self._attributes else []
        if self._structural:
            statistics = self.node_statistics()
            table, _ = compute_node_features(
                graph, self._node_enabled, statistics["anchors"].numpy(), self._anchor_params
            )
            raw = torch.from_numpy(table.to_numpy(dtype=np.float64).copy())
            parts.append(((raw - statistics["mean"]) / statistics["std"]).float())
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

    def _graph(self, split: str) -> SplitGraph:
        if split not in self._graphs:
            self._graphs[split] = SplitGraph(
                self.splits.mp(split),
                self.splits.num_nodes,
                self._graph_params,
                reference=None if split == "train" else self._graph("train"),
            )
        return self._graphs[split]

    # --- node features -----------------------------------------------------------

    def node_features(self, split: str) -> torch.Tensor:
        """Return the ``[N, F]`` node features of a split.

        Structural features are standardised with train statistics; the dataset's own
        attributes, if used, are as given. Columns follow ``node_feature_names``.

        Args:
            split: ``"train"``, ``"val"`` or ``"test"``.
        """
        if not self._attributes:
            return self._node_payload(split)["x"]
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; use one of {SPLITS}")
        if split not in self._inputs:
            parts = [self.splits.node_attr.float()]
            if self._structural:
                parts.append(self._node_payload(split)["x"])
            self._inputs[split] = torch.cat(parts, dim=1)
        return self._inputs[split]

    def node_statistics(self) -> dict[str, torch.Tensor]:
        """Return what standardises the node features of any graph, taken from training.

        ``mean`` and ``std`` per structural feature and the ``anchors`` of the anchor
        PageRank, all empty without structural features. A saved model needs them to
        featurise new graphs.
        """
        if not self._structural:
            empty = torch.empty(0, dtype=torch.float64)
            return {"mean": empty, "std": empty, "anchors": torch.empty(0, dtype=torch.int64)}
        payload = self._node_payload("train")
        return {name: payload[name] for name in ("mean", "std", "anchors")}

    def _node_payload(self, split: str) -> dict[str, Any]:
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; use one of {SPLITS}")
        if split in self._nodes:
            return self._nodes[split]
        filename = f"node_{split}.pt"
        path = self._cached(filename)
        if path is not None:
            self._nodes[split] = cache.load_tensors(path)
            return self._nodes[split]

        train = None if split == "train" else self._node_payload("train")
        start = time.perf_counter()
        graph = self._graph(split)
        if train is None:
            anchors = choose_anchors(graph, self._anchor_params)
        else:
            anchors = train["anchors"].numpy()
        table, timings = compute_node_features(
            graph, self._node_enabled, anchors, self._anchor_params
        )
        raw = table.to_numpy(dtype=np.float64)
        if train is None:
            mean = torch.from_numpy(raw.mean(axis=0))
            std = torch.from_numpy(raw.std(axis=0))
            std[std < 1e-12] = 1.0  # a constant column becomes zero, not NaN
        else:
            mean, std = train["mean"], train["std"]
        payload = {
            "x": ((torch.from_numpy(raw.copy()) - mean) / std).float(),
            "mean": mean,
            "std": std,
            "anchors": torch.from_numpy(np.array(anchors, dtype=np.int64)),
            "names": node_feature_names(self._node_enabled, self._anchor_params.n_anchors),
        }
        total = round(time.perf_counter() - start, 3)
        if self.folder is not None:
            cache.save_tensors(payload, self.folder / filename)
        self.meta["anchors"] = payload["anchors"].tolist()
        self._record(
            split, filename, {"rows": len(raw), "seconds": timings, "total_seconds": total}
        )
        logger.info("Node features for %s took %.1f s", split, total)
        self._nodes[split] = payload
        return payload

    # --- link features -----------------------------------------------------------

    def set_pairs(self, setname: str) -> np.ndarray:
        """Return the pairs of a named set; see :func:`set_pairs`."""
        return set_pairs(self.splits, setname)

    def link_features(self, split: str, pairs: np.ndarray, setname: str) -> pd.DataFrame:
        """Return the ``[P, K]`` link features of ``pairs``, computed on the split's graph.

        The table is cached under the set name and reused while the pairs are identical.

        Args:
            split: ``"train"``, ``"val"`` or ``"test"``.
            pairs: ``[P, 2]`` pairs ``(source, destination)``, e.g. from :meth:`set_pairs`.
            setname: The set the pairs belong to; it must be one of this split's sets.

        Raises:
            ValueError: If the set doesn't belong to the split, the pairs are malformed, or
                the training positives are part of the training graph
                (``data.ogb.train_supervision=all``).
        """
        if set_split(setname) != split:
            # Featurising a set on another split's graph would leak edges.
            raise ValueError(f"Set {setname!r} belongs to {SET_SPLITS[setname]!r}, not {split!r}")
        if split == "train" and self.splits.supervision == "all":
            raise ValueError(
                "The training positives are in train_mp (train_supervision=all), so link "
                "features computed on it would leak them"
            )
        pairs = as_pair_array(pairs, self.splits.num_nodes)
        if not self.splits.directed:
            pairs = np.sort(pairs, axis=1)  # one description per unordered pair
        digest = _digest(pairs)
        filename = f"link_{split}_{setname}.parquet"
        path = self._cached(filename)
        if path is not None:
            if self.meta["files"][filename]["pairs_sha1"] == digest:
                return cache.load_parquet(path)
            logger.warning("The pairs of %s changed; recomputing %s", setname, filename)

        start = time.perf_counter()
        table, timings = compute_link_features(
            self._graph(split), pairs, self.link_feature_names, self._registry, self._link_params
        )
        total = round(time.perf_counter() - start, 3)
        if self.folder is not None:
            self.meta["files"].pop(filename, None)  # unfinished until recorded again
            cache.save_parquet(table, self.folder / filename)
        self._record(
            split,
            filename,
            {"rows": len(table), "pairs_sha1": digest, "seconds": timings, "total_seconds": total},
        )
        logger.info("%d link feature rows for %s took %.1f s", len(table), setname, total)
        return table
