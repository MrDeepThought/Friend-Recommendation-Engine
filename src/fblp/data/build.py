"""Build the Facebook link splits, cache them, and load them back.

Usage: uv run python -m fblp.data.build data=fb_sample
"""

import json
import logging
import shutil
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from fblp.config import load_cfg
from fblp.data.buckets import binary_buckets, log_bucket_counts, node_degrees, ranking_buckets
from fblp.data.load_fb import load_fb, make_id_map
from fblp.data.ranking import build_ranking_set, ranking_stats, validate_ranking_set
from fblp.data.sample import graph_stats, sample_graph
from fblp.data.split import EDGE_FIELDS, EVAL_SPLITS, LinkSplits, make_link_splits
from fblp.utils import cache
from fblp.utils.env import get_versions

logger = logging.getLogger(__name__)

# Bump when the pipeline changes what it produces, so that old caches are rebuilt.
CACHE_VERSION = 1
# Config fields that control the cache itself and so aren't part of its key.
UNKEYED_FIELDS = ("force_rebuild",)
BUCKET_SETS = ("val_binary", "test_binary", "val_rank", "test_rank")


def _keyed_config(data_cfg: DictConfig) -> dict[str, Any]:
    container = OmegaConf.to_container(data_cfg, resolve=True)
    return {key: value for key, value in container.items() if key not in UNKEYED_FIELDS}


def data_cache_key(data_cfg: DictConfig) -> str:
    """Return the cache key of a data config, ignoring ``force_rebuild``."""
    return cache.cache_key(_keyed_config(data_cfg))


@contextmanager
def _timed(timings: dict[str, float], stage: str) -> Iterator[None]:
    start = time.perf_counter()
    yield
    timings[stage] = round(time.perf_counter() - start, 3)
    logger.info("%s took %.1f s", stage, timings[stage])


def _is_current(folder: Path, raw_path: Path) -> bool:
    """Tell whether ``folder`` holds a complete cache for this code and raw file."""
    meta_path = folder / "meta.json"
    if not meta_path.is_file():  # meta.json is written last, so it marks completion
        return False
    meta = json.loads(meta_path.read_text())
    if meta.get("cache_version") != CACHE_VERSION:
        logger.warning("Cache %s was built by an older pipeline version; rebuilding", folder)
        return False
    if raw_path.is_file() and raw_path.stat().st_size != meta["raw"]["size_bytes"]:
        logger.warning("%s changed since %s was built; rebuilding", raw_path, folder)
        return False
    return True


def _build(cfg: DictConfig, folder: Path, key: str) -> None:
    """Run the whole pipeline and write every cache file into ``folder``."""
    data_cfg = cfg.data
    raw_path = Path(cfg.paths.raw_edges)
    timings: dict[str, float] = {}
    started = time.perf_counter()
    (folder / "meta.json").unlink(missing_ok=True)

    with _timed(timings, "load"):
        loaded = load_fb(raw_path)
    with _timed(timings, "sample"):
        graph, nodes = sample_graph(loaded.data, data_cfg.graph_sample)
        raw_ids = loaded.inv_map[nodes]
    with _timed(timings, "split_and_negatives"):
        splits = make_link_splits(
            graph,
            data_cfg.split,
            data_cfg.label_caps,
            data_cfg.train_neg_pool_ratio,
            data_cfg.seed,
        )

    ranking_cfg = data_cfg.ranking
    min_positives = data_cfg.buckets.min_positives
    bucket_tables = {}
    stats = {}
    with _timed(timings, "ranking_and_buckets"):
        for offset, split in enumerate(EVAL_SPLITS):
            table, queries = build_ranking_set(
                splits.pos(split),
                splits.mp(split),
                splits.full,
                splits.num_nodes,
                n_queries=ranking_cfg.n_queries,
                n_neg=ranking_cfg.n_neg,
                hard_frac=ranking_cfg.hard_frac,
                two_hop_mode=ranking_cfg.two_hop_mode,
                walks_per_hard=ranking_cfg.walks_per_hard,
                seed=ranking_cfg.seed + offset,  # a separate stream for each split
            )
            validate_ranking_set(table, splits.full, splits.num_nodes, ranking_cfg.n_neg)
            cache.save_parquet(table, folder / f"ranking_{split}.parquet")
            stats[split] = ranking_stats(queries, ranking_cfg.n_neg, ranking_cfg.hard_frac)
            logger.info("%s ranking set: %s", split, stats[split])

            degrees = node_degrees(splits.mp(split), splits.num_nodes)
            bucket_tables[f"{split}_binary"] = binary_buckets(
                splits.pos(split), splits.neg(split), degrees
            )
            bucket_tables[f"{split}_rank"] = ranking_buckets(queries, degrees)

    counts = {}
    for name, table in bucket_tables.items():
        counts[name] = log_bucket_counts(name, table, min_positives)
        cache.save_parquet(table, folder / f"buckets_{name}.parquet")

    with _timed(timings, "save"):
        tensors = {name: getattr(splits, name) for name in EDGE_FIELDS}
        cache.save_tensors({"num_nodes": splits.num_nodes, **tensors}, folder / "splits.pt")
        np.save(folder / "inv_map.npy", raw_ids)
        np.save(folder / "id_map.npy", make_id_map(raw_ids))
    timings["total"] = round(time.perf_counter() - started, 3)

    meta = {
        "cache_version": CACHE_VERSION,
        "data_key": key,
        "config": _keyed_config(data_cfg),
        "versions": get_versions(),
        "raw": {
            "path": str(raw_path),
            "size_bytes": raw_path.stat().st_size,
            "self_loops_dropped": loaded.n_self_loops,
            "duplicates_dropped": loaded.n_duplicates,
        },
        "graph": {
            "full": graph_stats(loaded.data.edge_index, loaded.data.num_nodes),
            "sampled": graph_stats(graph.edge_index, graph.num_nodes),
        },
        "sizes": {name: int(tensor.size(1)) for name, tensor in tensors.items()},
        "ranking": stats,
        "bucket_positives": counts,
        "build_seconds": timings,
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def load_link_splits(folder: str | Path) -> LinkSplits:
    """Load a cache folder written by :func:`build_link_splits`."""
    folder = Path(folder)
    stored = cache.load_tensors(folder / "splits.pt")
    return LinkSplits(
        **stored,
        ranking={s: cache.load_parquet(folder / f"ranking_{s}.parquet") for s in EVAL_SPLITS},
        buckets={s: cache.load_parquet(folder / f"buckets_{s}.parquet") for s in BUCKET_SETS},
        raw_ids=np.load(folder / "inv_map.npy"),
        meta=json.loads((folder / "meta.json").read_text()),
        cache_dir=folder,
    )


def save_id_map(folder: str | Path, splits: LinkSplits) -> None:
    """Write ``id_map.npy`` (raw node ID to node number, -1 if absent) into ``folder``.

    Saved models carry it, so that serving can translate raw IDs.
    """
    target = Path(folder) / "id_map.npy"
    cached = None if splits.cache_dir is None else Path(splits.cache_dir) / "id_map.npy"
    if cached is not None and cached.is_file():
        shutil.copyfile(cached, target)
    elif splits.raw_ids is not None:
        np.save(target, make_id_map(splits.raw_ids))


def build_link_splits(cfg: DictConfig) -> LinkSplits:
    """Return the splits for ``cfg.data``, building and caching them on the first call.

    The cache lives in ``<paths.processed>/<data.dataset>/<key>/``, where the key is a hash
    of ``cfg.data``. Set ``data.force_rebuild=true`` to recompute.

    Args:
        cfg: A composed config, e.g. ``load_cfg(["data=fb_sample"])``.

    Returns:
        The splits, ranking sets, bucket tables, raw node IDs and build metadata.

    Raises:
        ValueError: If ``cfg.data`` isn't a Facebook data config.
    """
    if cfg.data.get("dataset") != "fb":
        raise ValueError(
            f"data={cfg.data.name} isn't a Facebook config; OGB loading belongs to spec 07"
        )
    key = data_cache_key(cfg.data)
    folder = cache.cache_dir(cfg.paths.processed, cfg.data.dataset, key)
    if not cfg.data.force_rebuild and _is_current(folder, Path(cfg.paths.raw_edges)):
        logger.info("Cache hit: %s", folder)
    else:
        logger.info("Building %s into %s", cfg.data.name, folder)
        _build(cfg, folder, key)
    return load_link_splits(folder)


def meta_tables(meta: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Lay out the main parts of a split cache's ``meta.json`` as tables, for display.

    Returns:
        ``graph`` (full and sampled graph), ``sizes`` (edges per set), ``buckets`` (positives
        per cold-start bucket) and ``ranking`` (queries and hard negatives per split).
    """
    return {
        "graph": pd.DataFrame(meta["graph"]),
        "sizes": pd.DataFrame({"edges": meta["sizes"]}),
        "buckets": pd.DataFrame(meta["bucket_positives"]).T,
        "ranking": pd.DataFrame(meta["ranking"]),
    }


def main(argv: list[str] | None = None) -> None:
    """Build the splits for the given Hydra overrides and print ``meta.json``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_cfg(sys.argv[1:] if argv is None else argv)
    splits = build_link_splits(cfg)
    print(json.dumps(splits.meta, indent=2))
    print(f"Cache folder: {splits.cache_dir}")


if __name__ == "__main__":
    main()
