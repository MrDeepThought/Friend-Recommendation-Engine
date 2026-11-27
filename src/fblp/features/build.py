"""Build and cache every feature table from the terminal, and check the result.

Usage: uv run python -m fblp.features.build data=fb_sample
"""

import logging
import sys
import time

from omegaconf import DictConfig

from fblp.config import load_cfg
from fblp.data.build import build_link_splits
from fblp.data.split import SPLITS
from fblp.features.link import cold_destination_report
from fblp.features.store import SET_SPLITS, FeatureStore, constant_columns
from fblp.utils.seed import seed_everything

logger = logging.getLogger(__name__)


def build_features(cfg: DictConfig) -> tuple[FeatureStore, dict[str, list[str]]]:
    """Compute (or load) the node features of every split and the link features of every set.

    Args:
        cfg: A composed config, e.g. ``load_cfg(["data=fb_sample"])``.

    Returns:
        The feature store, and the constant columns of every table that has any.
    """
    store = FeatureStore(cfg, build_link_splits(cfg))
    constant: dict[str, list[str]] = {}
    for split in SPLITS:
        values = store.node_features(split)
        same = (values == values[0]).all(dim=0).tolist()
        names = [n for n, flag in zip(store.node_feature_names, same, strict=True) if flag]
        if names:
            constant[f"node_{split}"] = names
    for setname, split in SET_SPLITS.items():
        table = store.link_features(split, store.set_pairs(setname), setname)
        if names := constant_columns(table):
            constant[f"link_{setname}"] = names
    return store, constant


def format_timings(store: FeatureStore) -> str:
    """Return the seconds spent on every cache file and feature family, as text."""
    lines = []
    totals = {"node": 0.0, "link": 0.0}
    for filename, entry in store.meta["files"].items():
        totals[filename.split("_")[0]] += entry["total_seconds"]
        lines.append(f"{filename}: {entry['rows']} rows, {entry['total_seconds']:.1f} s")
        slowest = sorted(entry["seconds"].items(), key=lambda item: -item[1])
        lines += [f"    {family:<24}{seconds:>9.2f} s" for family, seconds in slowest]
    lines += [f"Total {kind} features: {seconds:.1f} s" for kind, seconds in totals.items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Build all features for the given Hydra overrides and print timings and checks."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_cfg(sys.argv[1:] if argv is None else argv)
    seed_everything(cfg.seed)
    start = time.perf_counter()
    store, constant = build_features(cfg)
    elapsed = time.perf_counter() - start

    splits = store.splits
    shares = cold_destination_report(
        splits.train_mp,
        splits.train_pos,
        splits.test_mp,
        splits.test_pos,
        splits.num_nodes,
        cfg.seed,
    )
    print(format_timings(store))
    print(f"This run took {elapsed:.1f} s (cached files are loaded, not recomputed)")
    print(
        f"{len(store.node_feature_names)} node features, "
        f"{len(store.link_feature_names)} link features, Katz alpha {store.meta['katz_alpha']}"
    )
    print(
        "Positives whose destination has no followers: "
        f"train {shares['train']:.2%}, test {shares['test']:.2%}, "
        f"test at train density {shares['test_matched']:.2%}"
    )
    print(f"Constant columns: {constant or 'none'}")
    print(f"Cache folder: {store.folder}")


if __name__ == "__main__":
    main()
