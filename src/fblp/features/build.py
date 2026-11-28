"""Build and cache every feature table from the terminal, and check the result.

Usage: uv run python -m fblp.features.build data=fb_sample
"""

import logging
import sys
import time

import pandas as pd
from omegaconf import DictConfig

from fblp.config import load_cfg
from fblp.data.build import build_link_splits
from fblp.data.split import SPLITS, LinkSplits
from fblp.features.link import cold_destination_report
from fblp.features.store import SET_SPLITS, FeatureStore, constant_columns
from fblp.utils.seed import seed_everything

logger = logging.getLogger(__name__)


def _link_sets(splits: LinkSplits) -> dict[str, str]:
    """Return the pair sets that get link features, with their splits.

    With ``train_supervision=all`` the training pairs get none: they would leak.
    """
    leaking = "train" if splits.supervision == "all" else None
    return {setname: split for setname, split in SET_SPLITS.items() if split != leaking}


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
    for setname, split in _link_sets(store.splits).items():
        table = store.link_features(split, store.set_pairs(setname), setname)
        if names := constant_columns(table):
            constant[f"link_{setname}"] = names
    return store, constant


def build_link_tables(store: FeatureStore) -> pd.DataFrame:
    """Compute (or load) the link features of every cached pair set.

    Returns:
        One row per set: its split graph, size, the seconds this call took and the seconds the
        computation took when the cached file was written.
    """
    rows = []
    for setname, split in _link_sets(store.splits).items():
        start = time.perf_counter()
        table = store.link_features(split, store.set_pairs(setname), setname)
        elapsed = time.perf_counter() - start
        entry = store.meta["files"][f"link_{split}_{setname}.parquet"]
        rows.append(
            {
                "set": setname,
                "graph": f"{split}_mp",
                "pairs": len(table),
                "features": table.shape[1],
                "seconds_now": round(elapsed, 2),
                "seconds_computing": entry["total_seconds"],
            }
        )
    return pd.DataFrame(rows).set_index("set")


def leakage_table(splits: LinkSplits, seed: int) -> pd.DataFrame:
    """Show :func:`fblp.features.link.cold_destination_report` as a table.

    Training and test positives should have a similar share of destinations without followers
    once the test graph is thinned to the training graph's density.
    """
    shares = cold_destination_report(
        splits.train_mp,
        splits.train_pos,
        splits.test_mp,
        splits.test_pos,
        splits.num_nodes,
        seed,
    )
    labels = {
        "train": "train positives on train_mp",
        "test": "test positives on test_mp",
        "test_matched": "test positives on test_mp thinned to train_mp's size",
    }
    table = pd.DataFrame(
        {"share with num_followers_d == 0": {labels[k]: v for k, v in shares.items()}}
    )
    return table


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

    print(format_timings(store))
    print(f"This run took {elapsed:.1f} s (cached files are loaded, not recomputed)")
    print(
        f"{len(store.node_feature_names)} node features, "
        f"{len(store.link_feature_names)} link features, Katz alpha {store.meta['katz_alpha']}"
    )
    if store.splits.directed:  # the leakage check of spec 03 counts followers
        shares = leakage_table(store.splits, cfg.seed).iloc[:, 0]
        print("Positives whose destination has no followers:")
        print(shares.map("{:.2%}".format).to_string())
    print(f"Constant columns: {constant or 'none'}")
    print(f"Cache folder: {store.folder}")


if __name__ == "__main__":
    main()
