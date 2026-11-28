"""Compare recorded runs, and choose the model to serve (spec 06, section 3.6).

Every table is built from the results CSV. Where a configuration was run more than once, only
its latest run counts. Cold-start comparisons use the binary metrics only; ranking metrics
exist overall only.
"""

import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from fblp.data.split import LinkSplits
from fblp.eval.protocols import BINARY_BUCKETS
from fblp.features.store import set_pairs

# What tells two configurations apart. A rerun of the same one supersedes the earlier run.
CONFIG = ["dataset", "data_key", "seed", "model", "classifier", "use_heuristics"]
MODEL = ["model", "classifier", "use_heuristics"]
_RANKING = ("mrr", "hits@1", "hits@10")
_BUCKET_METRICS = ("roc_auc", "avg_precision", "f1")


def filter_results(
    results: pd.DataFrame,
    *,
    dataset: str | None = None,
    data_key: str | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Keep the rows of one dataset, data split or seed; ``None`` keeps every value."""
    for name, value in (("dataset", dataset), ("data_key", data_key), ("seed", seed)):
        if value is not None:
            results = results[results[name] == value]
    return results


def latest_runs(results: pd.DataFrame) -> pd.DataFrame:
    """Keep the rows of the latest run of every configuration."""
    runs = results.drop_duplicates("run_id")[[*CONFIG, "run_id", "timestamp"]]
    # Compare real times: text order breaks across time zones. Ties keep file order.
    order = pd.to_datetime(runs["timestamp"], utc=True).argsort(kind="stable")
    latest = runs.iloc[order].drop_duplicates(CONFIG, keep="last")
    return results[results["run_id"].isin(latest["run_id"])]


def _one_split(results: pd.DataFrame) -> pd.DataFrame:
    """Return the latest runs, insisting that they share one data split and seed."""
    results = latest_runs(results)
    found = results[["dataset", "data_key", "seed"]].drop_duplicates()
    if len(found) > 1:
        raise ValueError(
            "The results mix several data splits or seeds; filter them to one first:\n"
            f"{found.to_string(index=False)}"
        )
    if results.empty:
        raise ValueError("There are no result rows to compare")
    return results


def _values(
    results: pd.DataFrame, split: str, protocol: str, bucket: str, metric: str, column: str
) -> pd.Series:
    """Return ``column`` of one metric, indexed by model, classifier and heuristics."""
    chosen = results[
        (results["split"] == split)
        & (results["protocol"] == protocol)
        & (results["bucket"] == bucket)
        & (results["metric"] == metric)
    ]
    return chosen.set_index(MODEL)[column]


def comparison_table(results: pd.DataFrame, *, split: str = "test") -> pd.DataFrame:
    """Compare every model overall, without and with link heuristics.

    Args:
        results: Rows of one data split and seed.
        split: ``"val"`` or ``"test"``.

    Returns:
        Indexed by model and classifier. Columns are ``(metric, use_heuristics)``: MRR,
        Hits@1 and Hits@10 over ``n_queries``, binary ROC-AUC over ``n_pairs``.

    Raises:
        ValueError: If there is nothing to compare, or several data splits or seeds.
    """
    results = _one_split(results)
    columns = {name: _values(results, split, "ranking", "all", name, "value") for name in _RANKING}
    columns["roc_auc"] = _values(results, split, "binary", "all", "roc_auc", "value")
    columns["n_queries"] = _values(results, split, "ranking", "all", "mrr", "n")
    columns["n_pairs"] = _values(results, split, "binary", "all", "roc_auc", "n")
    table = pd.DataFrame(columns).unstack("use_heuristics").sort_index()
    table.columns.names = ["metric", "use_heuristics"]
    return table


def bucket_table(results: pd.DataFrame, bucket: str, *, split: str = "test") -> pd.DataFrame:
    """Return the binary metrics of every model on one cold-start bucket.

    Returns:
        Indexed by model, classifier and heuristics, with ``n`` pairs first, then ROC-AUC
        (and its bootstrap interval for small buckets), average precision and F1 at the
        validation threshold.

    Raises:
        ValueError: On an unknown bucket, nothing to compare, or several data splits or seeds.
    """
    if bucket not in BINARY_BUCKETS:
        raise ValueError(f"Unknown bucket {bucket!r}; use one of {BINARY_BUCKETS}")
    results = _one_split(results)
    names = ["roc_auc", "roc_auc_ci_low", "roc_auc_ci_high", *_BUCKET_METRICS[1:]]
    columns = {"n": _values(results, split, "binary", bucket, "roc_auc", "n")}
    for name in names:
        values = _values(results, split, "binary", bucket, name, "value")
        if len(values):
            columns[name] = values
    return pd.DataFrame(columns).sort_index()


def degradation_table(results: pd.DataFrame, *, split: str = "test") -> pd.DataFrame:
    """Show how much ROC-AUC each model loses outside the warm bucket.

    Returns:
        Indexed by model, classifier and heuristics: ``roc_auc`` on warm, mixed, cold and
        low-degree pairs with their ``n``, and ``drop_*``, the warm value minus the bucket's.
    """
    results = _one_split(results)
    buckets = [name for name in BINARY_BUCKETS if name != "all"]
    columns: dict[str, pd.Series] = {}
    for bucket in buckets:
        columns[f"n_{bucket}"] = _values(results, split, "binary", bucket, "roc_auc", "n")
        columns[f"auc_{bucket}"] = _values(results, split, "binary", bucket, "roc_auc", "value")
    table = pd.DataFrame(columns)
    for bucket in buckets:
        if bucket != "warm":
            table[f"drop_{bucket}"] = table["auc_warm"] - table[f"auc_{bucket}"]
    return table.sort_index()


def selection_table(
    results: pd.DataFrame,
    *,
    latency_ms: Mapping[str, float] | None = None,
    mrr_tolerance: float = 0.005,
) -> pd.DataFrame:
    """Rank the models for serving, using **validation results only**.

    The highest validation MRR wins. Models within ``mrr_tolerance`` of it count as tied and
    are ordered by validation ROC-AUC on mixed pairs, then on cold pairs, then by latency.
    A missing value ranks last in its tie-breaker.

    Args:
        results: Rows of one data split and seed.
        latency_ms: ``{run_id: milliseconds per query}``, where measured.
        mrr_tolerance: Largest MRR gap that still counts as a tie.

    Returns:
        One row per model, the chosen one first, with ``selected`` and ``tied``.

    Raises:
        ValueError: If there is nothing to compare, or several data splits or seeds.
    """
    if mrr_tolerance < 0:
        raise ValueError("eval.selection.mrr_tolerance must not be negative")
    validation = _one_split(results[results["split"] == "val"])
    table = pd.DataFrame(
        {
            "run_id": _values(validation, "val", "ranking", "all", "mrr", "run_id"),
            "val_mrr": _values(validation, "val", "ranking", "all", "mrr", "value"),
            "val_mixed_auc": _values(validation, "val", "binary", "mixed", "roc_auc", "value"),
            "n_mixed": _values(validation, "val", "binary", "mixed", "roc_auc", "n"),
            "val_cold_auc": _values(validation, "val", "binary", "cold", "roc_auc", "value"),
            "n_cold": _values(validation, "val", "binary", "cold", "roc_auc", "n"),
        }
    )
    table["latency_ms"] = table["run_id"].map(dict(latency_ms or {})).astype(float)
    table["tied"] = table["val_mrr"] >= table["val_mrr"].max() - mrr_tolerance
    tied = table[table["tied"]].sort_values(
        ["val_mixed_auc", "val_cold_auc", "latency_ms", "val_mrr"],
        ascending=[False, False, True, False],
        na_position="last",
        kind="stable",
    )
    rest = table[~table["tied"]].sort_values("val_mrr", ascending=False, kind="stable")
    ranked = pd.concat([tied, rest])
    ranked.insert(0, "selected", np.arange(len(ranked)) == 0)
    return ranked.reset_index()


def seed_summary(
    results: pd.DataFrame, models: Sequence[tuple[str, str, bool]], *, seeds: Sequence[int]
) -> pd.DataFrame:
    """Report mean and standard deviation over seeds, for chosen models.

    Args:
        results: Rows of one data split, any seeds.
        models: ``(model, classifier, use_heuristics)`` of each configuration.
        seeds: The seeds to average over.

    Returns:
        One row per model, split and metric: ``mean``, ``std`` (sample standard deviation),
        ``n_seeds`` and ``n``, the pairs or queries behind each value.

    Raises:
        ValueError: If the rows hold several data splits, or a model misses one of the seeds.
    """
    results = latest_runs(results[results["seed"].isin(list(seeds))])
    if results["data_key"].nunique() > 1:
        raise ValueError("The seed runs must share one data split; see fblp.config.seed_overrides")
    wanted = {("ranking", "mrr"), ("ranking", "hits@10"), ("binary", "roc_auc")}
    rows = []
    for model in models:
        mine = results[(results[MODEL] == pd.Series(model, index=MODEL)).all(axis=1)]
        if missing := sorted(set(seeds) - set(mine["seed"])):
            raise ValueError(f"{model} has no results for seeds {missing}")
        mine = mine[mine["bucket"] == "all"]
        mine = mine[[key in wanted for key in zip(mine["protocol"], mine["metric"], strict=True)]]
        for (split, metric), group in mine.groupby(["split", "metric"], sort=False):
            rows.append(
                {
                    **dict(zip(MODEL, model, strict=True)),
                    "split": split,
                    "metric": metric,
                    "mean": group["value"].mean(),
                    "std": group["value"].std(ddof=1),
                    "n_seeds": len(group),
                    "n": int(group["n"].max()),
                }
            )
    return pd.DataFrame(rows).set_index([*MODEL, "split", "metric"]).sort_index()


def scoring_latency(scorer: Any, splits: LinkSplits, n_queries: int = 50) -> float:
    """Return the median time to score one validation ranking query, in milliseconds.

    Features and embeddings are prepared first, so this is the time of the predictor alone:
    one query's candidates, scored on their own as a server would.

    Args:
        scorer: Has ``query_scorer(split, pairs, setname)``, as the project's models do.
        splits: The splits; only validation is read.
        n_queries: Queries timed.
    """
    if n_queries < 1:
        raise ValueError("eval.latency_queries must be positive")
    pairs = set_pairs(splits, "val_rank")
    query_ids = splits.ranking["val"]["query_id"].to_numpy()
    score = scorer.query_scorer("val", pairs, "val_rank")
    queries = [np.flatnonzero(query_ids == q) for q in np.unique(query_ids)[:n_queries]]
    score(queries[0])  # warm-up: the first call pays one-off costs
    times = []
    for rows in queries:
        start = time.perf_counter()
        score(rows)
        times.append(time.perf_counter() - start)
    return float(1000 * np.median(times))
