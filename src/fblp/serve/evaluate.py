"""Offline retrieval evaluation: can the service *find* the accounts, among all of them?

Usage::

    uv run python -m fblp.serve.evaluate run_id=<run_id>
    uv run python -m fblp.serve.evaluate run_id=<run_id> serve.retrieval.split=val \
        serve.cand.popular_policy=fill

The protocols of spec 04 score fixed candidate lists. Here a bundle is built on the split's
feature graph (``serve.retrieval.split``: ``test_mp`` hides the test edges, ``val_mp`` the
validation and test edges) and every sampled source runs through candidate generation and
re-ranking. All the split's positives of a source count as hits:

===================  ==================================================================
``candidate_recall`` share of the sources' test positives among the stage-1 candidates
``recall@K``         per source, the share of its positives in the top K; averaged
``mrr``              per source, 1 / rank of its first positive among all re-ranked
                     candidates (0 if none is a candidate); averaged
``top3_share@10``    over the top 10 lists of the sources the model served: the share of all
                     places taken by the three accounts that appear most often
``distinct@10``      the number of distinct accounts in those lists
===================  ==================================================================

Slices by the source's degree in the serving graph: ``all``, ``warm`` (it has an edge) and
``lowdeg`` (at most ``eval.lowdeg_threshold`` edges). A source without edges gets the
popularity fallback, which counts as it is. Rows are appended to the results CSV with the
split and ``protocol=retrieval`` (``retrieval_fill`` under the ``fill`` popularity policy);
``n`` is the positives for candidate recall, the sources the model served for the two list
metrics, and otherwise the sources.

Choose settings with ``split=val``; run ``split=test`` only for a final configuration.
"""

import copy
import json
import logging
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from fblp.config import load_cfg
from fblp.data.build import build_link_splits
from fblp.eval.results import add_context, append_results, run_context
from fblp.serve.bundle import GNN_MODELS, MANIFEST, build_bundle, run_config, split_arguments
from fblp.serve.candidates import ALWAYS
from fblp.serve.engine import STRATEGY_MODEL, Recommender
from fblp.utils.seed import seed_everything

logger = logging.getLogger(__name__)

PROTOCOL = "retrieval"
SPLITS = ("val", "test")
SLICES = ("all", "warm", "lowdeg")
LIST_LENGTH = 10  # of the lists the repetition metrics look at
TOP_ITEMS = 3


def retrieval_queries(
    recommender: Recommender, positives: np.ndarray, n_queries: int, seed: int
) -> pd.DataFrame:
    """Run sampled sources through the whole pipeline.

    Args:
        recommender: Serves a graph without the positives.
        positives: ``[2, P]`` held-out edges as node numbers.
        n_queries: Sources sampled without replacement (all if there are fewer).
        seed: Seed of the sample.

    Returns:
        One row per source: ``source``, ``degree``, ``strategy``, ``n_positives``,
        ``n_candidates``, ``found`` (positives among the candidates), ``ranks`` (their
        1-based ranks), ``top`` (the first 10 candidates) and ``seconds``.
    """
    if n_queries < 1:
        raise ValueError("serve.retrieval.n_queries must be positive")
    src, dst = positives
    sources = np.unique(src)
    rng = np.random.default_rng(seed)
    if n_queries < sources.size:
        sources = np.sort(rng.choice(sources, size=n_queries, replace=False))
    order = np.argsort(src, kind="stable")
    grouped_src, grouped_dst = src[order], dst[order]
    rows = []
    for number, source in enumerate(sources.tolist(), start=1):
        low, high = np.searchsorted(grouped_src, [source, source + 1])
        wanted = np.unique(grouped_dst[low:high])
        began = time.perf_counter()
        ranking = recommender.rank(source, exclude_existing=True)
        seconds = time.perf_counter() - began
        ranks = np.flatnonzero(np.isin(ranking.nodes, wanted)) + 1
        rows.append(
            {
                "source": source,
                "degree": int(recommender.graph.total_degree[source]),
                "strategy": ranking.strategy,
                "n_positives": int(wanted.size),
                "n_candidates": int(ranking.nodes.size),
                "found": int(ranks.size),
                "ranks": ranks.tolist(),
                "top": ranking.nodes[:LIST_LENGTH].tolist(),
                "seconds": seconds,
            }
        )
        if number % 100 == 0:
            logger.info("%d of %d sources", number, sources.size)
    return pd.DataFrame(rows)


def repetition(lists: Sequence[Sequence[int]]) -> list[tuple[str, float]]:
    """Say how alike recommendation lists are.

    Returns:
        ``top3_share@10``, the share of all places taken by the three most frequent
        accounts, and ``distinct@10``, the number of different accounts. Empty if the lists
        hold nothing.
    """
    counts = Counter(node for found in lists for node in found[:LIST_LENGTH])
    if not counts:
        return []
    top = sum(count for _, count in counts.most_common(TOP_ITEMS))
    return [
        (f"top{TOP_ITEMS}_share@{LIST_LENGTH}", top / sum(counts.values())),
        (f"distinct@{LIST_LENGTH}", float(len(counts))),
    ]


def retrieval_rows(
    queries: pd.DataFrame,
    recall_k: Sequence[int],
    lowdeg_threshold: int,
    split: str = "test",
    protocol: str = PROTOCOL,
) -> list[dict[str, Any]]:
    """Return result rows (without run context) for every slice of the queries.

    Slices without any source are left out.
    """
    masks = {
        "all": np.ones(len(queries), dtype=bool),
        "warm": queries["degree"].to_numpy() > 0,
        "lowdeg": queries["degree"].to_numpy() <= lowdeg_threshold,
    }
    rows = []
    for bucket in SLICES:
        part = queries[masks[bucket]]
        if part.empty:
            continue
        positives = int(part["n_positives"].sum())
        values: list[tuple[str, float, int]] = [
            ("candidate_recall", part["found"].sum() / positives, positives)
        ]
        for k in recall_k:
            recall = [
                sum(rank <= k for rank in ranks) / n
                for ranks, n in zip(part["ranks"], part["n_positives"], strict=True)
            ]
            values.append((f"recall@{k}", float(np.mean(recall)), len(part)))
        reciprocal = [1 / min(ranks) if len(ranks) else 0.0 for ranks in part["ranks"]]
        values.append(("mrr", float(np.mean(reciprocal)), len(part)))
        served = part[part["strategy"] == STRATEGY_MODEL]
        values += [(name, value, len(served)) for name, value in repetition(served["top"])]
        rows += [
            {
                "split": split,
                "protocol": protocol,
                "bucket": bucket,
                "metric": metric,
                "value": float(value),
                "n": int(n),
            }
            for metric, value, n in values
        ]
    return rows


def evaluate_retrieval(cfg: DictConfig, run_id: str) -> dict[str, Any]:
    """Build a run's bundle without the split's edges, evaluate retrieval and record rows.

    Args:
        cfg: A composed config: ``paths`` and ``serve``.
        run_id: The run to evaluate.

    Returns:
        ``rows`` (as appended, with run context), ``queries``, ``bundle`` and
        ``results_file``.
    """
    seed_everything(cfg.seed)
    cfg = copy.deepcopy(cfg)
    split = cfg.serve.retrieval.split
    if split not in SPLITS:
        raise ValueError(f"Unknown serve.retrieval.split {split!r}; use one of {SPLITS}")
    cfg.serve.graph = f"{split}_mp"
    policy = cfg.serve.cand.popular_policy
    protocol = PROTOCOL if policy == ALWAYS else f"{PROTOCOL}_{policy}"
    folder = Path(cfg.serve.output_dir) / f"{run_id}-{split}_mp"
    build_bundle(cfg, run_id, folder)
    manifest = json.loads((folder / MANIFEST).read_text())
    run_cfg = run_config(cfg, Path(cfg.paths.artifacts) / run_id)
    splits = build_link_splits(run_cfg)
    recommender = Recommender.load(folder)
    settings = cfg.serve.retrieval
    queries = retrieval_queries(
        recommender, splits.pos(split).numpy(), settings.n_queries, settings.seed
    )
    rows = retrieval_rows(queries, settings.recall_k, manifest["lowdeg_threshold"], split, protocol)
    context = run_context(
        run_cfg,
        model=manifest["model"],
        classifier=manifest["classifier"],
        use_node_features=manifest["model"] in GNN_MODELS,
        data_key=manifest["data_key"],
        features_key=manifest["features_key"],
        run_id=run_id,
    )
    context["use_heuristics"] = manifest["use_heuristics"]
    rows = add_context(rows, context)
    path = append_results(rows, run_cfg.eval.results_file)
    logger.info("Appended %d %s %s rows of %s to %s", len(rows), split, protocol, run_id, path)
    return {"rows": rows, "queries": queries, "bundle": folder, "results_file": path}


def main(argv: list[str] | None = None) -> None:
    """Evaluate from the command line and print the table."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_id, overrides = split_arguments(sys.argv[1:] if argv is None else argv)
    outcome = evaluate_retrieval(load_cfg(overrides), run_id)
    queries = outcome["queries"]
    table = pd.DataFrame(outcome["rows"])[["bucket", "metric", "value", "n"]]
    print(table.to_string(index=False))
    print(
        f"\n{len(queries)} sources, {(queries['strategy'] != 'model').sum()} served by the "
        f"popularity fallback; median {1000 * queries['seconds'].median():.0f} ms per source"
    )
    print(f"Results appended to {outcome['results_file']}")


if __name__ == "__main__":
    main()
