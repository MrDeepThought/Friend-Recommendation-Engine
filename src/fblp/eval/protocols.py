"""Protocol B (binary, with cold-start buckets) and Protocol R (ranking), spec 04, and the
official OGB protocol (spec 07).

Every model is a :class:`LinkScorer`, so the protocols don't care what is behind it. The
protocol runners return result rows without run context; add it with
:func:`fblp.eval.results.add_context` before writing them.

Model selection and early stopping use validation ranking MRR. Evaluate test once, for the
final configuration only.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd
import torch

from fblp.data.buckets import BUCKETS
from fblp.data.negatives import contains, edge_keys, pair_keys
from fblp.data.split import EVAL_SPLITS, LinkSplits
from fblp.eval import metrics

PROTOCOLS = ("binary", "ranking", "ogb_official")
# Validation metrics a model can be selected on, as "val/<protocol>/<metric>".
RANKING_MRR = "val/ranking/mrr"
_OFFICIAL_HITS = "val/ogb_official/hits@"
# The slices of Protocol B. "lowdeg" overlaps the others.
BINARY_BUCKETS = ("all", *BUCKETS, "lowdeg")


class LinkScorer(Protocol):
    """What every model exposes to the evaluation protocols."""

    def score(self, split: str, pairs: np.ndarray, setname: str) -> np.ndarray:
        """Return one score per pair, higher meaning more likely an edge.

        Args:
            split: ``"val"`` or ``"test"``: whose message-passing graph to use.
            pairs: ``[P, 2]`` pairs ``(source, destination)``.
            setname: The pair set (``"val_binary"``, ``"test_rank"``, ...), which names the
                cached heuristic table of :class:`fblp.features.store.FeatureStore`.
        """
        ...


@dataclass(frozen=True)
class CIParams:
    """Bootstrap intervals, reported for results over fewer than ``below_n`` pairs or queries."""

    below_n: int = 500
    n_boot: int = 1000
    level: float = 0.95
    seed: int = 42


def _interval_rows(
    split: str, protocol: str, bucket: str, metric: str, bounds: tuple[float, float], n: int
) -> list[dict]:
    return [
        _row(split, protocol, bucket, f"{metric}_ci_{end}", value, n)
        for end, value in zip(("low", "high"), bounds, strict=True)
    ]


def _check_split(split: str) -> None:
    if split not in EVAL_SPLITS:
        raise ValueError(f"Only {EVAL_SPLITS} can be evaluated, not {split!r}")


def _score(scorer: LinkScorer, split: str, table: pd.DataFrame, dst: str, setname: str):
    pairs = table[["src", dst]].to_numpy(dtype=np.int64, copy=True)
    return metrics.as_scores(scorer.score(split, pairs, setname), len(pairs))


def _row(split: str, protocol: str, bucket: str, metric: str, value: float, n: int) -> dict:
    return {
        "split": split,
        "protocol": protocol,
        "bucket": bucket,
        "metric": metric,
        "value": float(value),
        "n": int(n),
    }


# --- Protocol B ------------------------------------------------------------------


def _check_binary_table(table: pd.DataFrame, split: str, splits: LinkSplits) -> None:
    """Make sure a bucket table lists this split's positives, then its negatives."""
    pos, neg = splits.pos(split), splits.neg(split)
    pairs = torch.cat([pos, neg], dim=1).numpy()
    labels = np.repeat([1, 0], [pos.size(1), neg.size(1)])
    columns = ("src", "dst", "label")
    expected = (pairs[0], pairs[1], labels)
    if len(table) != len(labels) or not all(
        np.array_equal(table[name].to_numpy(), values)
        for name, values in zip(columns, expected, strict=True)
    ):
        raise ValueError(f"The bucket table doesn't match the {split} positives and negatives")


def binary_scores(
    scorer: LinkScorer, split: str, splits: LinkSplits, buckets: pd.DataFrame | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Score the binary set of a split.

    Args:
        scorer: The model.
        split: ``"val"`` or ``"test"``.
        splits: The splits the set belongs to.
        buckets: The split's bucket table; taken from ``splits`` if omitted.

    Returns:
        Labels and scores, in the order positives then negatives. Pairs the binary protocol
        leaves out (see :func:`binary_included`) are still here.

    Raises:
        ValueError: If the table belongs to another set, or the scores are malformed.
    """
    _check_split(split)
    setname = f"{split}_binary"
    table = splits.buckets[setname] if buckets is None else buckets
    _check_binary_table(table, split, splits)
    return table["label"].to_numpy(dtype=np.int64), _score(scorer, split, table, "dst", setname)


def binary_included(table: pd.DataFrame) -> np.ndarray:
    """Return the rows of a binary bucket table that Protocol B measures.

    Every row, except those a table marks ``excluded``: on OGB, the official negatives that
    are known edges or self-loops (spec 07, 3.5).
    """
    if "excluded" not in table:
        return np.ones(len(table), dtype=bool)
    return ~table["excluded"].to_numpy(dtype=bool)


def bucket_masks(table: pd.DataFrame, lowdeg_threshold: int) -> dict[str, np.ndarray]:
    """Return the rows of every reported slice of a binary bucket table.

    ``lowdeg`` holds the pairs whose less connected endpoint has at most
    ``lowdeg_threshold`` edges.
    """
    bucket = table["bucket"].to_numpy()
    return {
        "all": np.ones(len(table), dtype=bool),
        **{name: bucket == name for name in BUCKETS},
        "lowdeg": table["min_deg"].to_numpy() <= lowdeg_threshold,
    }


def evaluate_binary(
    scorer: LinkScorer,
    split: str,
    splits: LinkSplits,
    buckets: pd.DataFrame,
    *,
    lowdeg_threshold: int = 2,
    ci: CIParams = CIParams(),
) -> list[dict[str, Any]]:
    """Run Protocol B on one split, overall and per bucket.

    The decision threshold is always the F1-maximising one on the validation binary set,
    and is applied unchanged to every bucket and to test.

    Args:
        scorer: The model.
        split: ``"val"`` or ``"test"``.
        splits: The splits.
        buckets: The split's bucket table, ``splits.buckets[f"{split}_binary"]``.
        lowdeg_threshold: Largest minimum degree in the ``lowdeg`` slice.
        ci: Which buckets get a bootstrap interval, and how it is computed.

    Returns:
        One row per bucket and metric (``roc_auc``, ``avg_precision``, ``f1``,
        ``precision``, ``recall``), plus the ``threshold`` used, on bucket ``all``.
        Buckets under ``ci.below_n`` pairs also get ``roc_auc_ci_low`` and
        ``roc_auc_ci_high``. ``n`` is the number of pairs in the bucket.
    """
    labels, scores = binary_scores(scorer, split, splits, buckets)
    included = binary_included(buckets)
    if split == "val":
        threshold = metrics.best_f1_threshold(labels[included], scores[included])
    else:
        val_labels, val_scores = binary_scores(scorer, "val", splits)
        kept = binary_included(splits.buckets["val_binary"])
        threshold = metrics.best_f1_threshold(val_labels[kept], val_scores[kept])

    rows = []
    for bucket, mask in bucket_masks(buckets, lowdeg_threshold).items():
        mask = mask & included
        y, s = labels[mask], scores[mask]
        values = {
            "roc_auc": metrics.roc_auc(y, s),
            "avg_precision": metrics.avg_precision(y, s),
            **metrics.threshold_metrics(y, s, threshold),
        }
        rows += [_row(split, "binary", bucket, name, v, len(y)) for name, v in values.items()]
        if len(y) < ci.below_n:
            bounds = metrics.roc_auc_interval(y, s, ci.n_boot, ci.level, ci.seed)
            rows += _interval_rows(split, "binary", bucket, "roc_auc", bounds, len(y))
    rows.append(_row(split, "binary", "all", "threshold", threshold, int(included.sum())))
    return rows


# --- Protocol R ------------------------------------------------------------------


def ranking_ranks(
    scorer: LinkScorer, split: str, ranking_table: pd.DataFrame
) -> dict[str, np.ndarray]:
    """Score a ranking table once and rank every positive.

    Args:
        scorer: The model.
        split: ``"val"`` or ``"test"``.
        ranking_table: ``query_id, src, cand, label, neg_type`` (spec 02).

    Returns:
        ``all``: ranks against every negative. ``hard`` and ``random``: ranks against only
        the negatives of that type, for the queries that have at least one.
    """
    _check_split(split)
    scores = _score(scorer, split, ranking_table, "cand", f"{split}_rank")
    query_ids = ranking_table["query_id"].to_numpy()
    labels = ranking_table["label"].to_numpy()
    neg_type = ranking_table["neg_type"].to_numpy()
    ranks = {}
    for name in ("all", "hard", "random"):
        negatives = None if name == "all" else neg_type == name
        rank, n_negatives = metrics.query_ranks(query_ids, scores, labels, negatives)
        if name == "all" and not (n_negatives > 0).all():
            raise ValueError("Every ranking query needs at least one negative")
        ranks[name] = rank[n_negatives > 0]
    return ranks


def evaluate_ranking(
    scorer: LinkScorer,
    split: str,
    ranking_table: pd.DataFrame,
    *,
    hits_k: Sequence[int] = (1, 3, 10),
    ci: CIParams = CIParams(),
) -> list[dict[str, Any]]:
    """Run Protocol R on one split. Ties count against the model.

    ``mrr_vs_hard`` and ``mrr_vs_random`` rank each positive against one kind of negative
    only. A query then has fewer negatives (how many varies), so these are diagnostics, not
    comparable with ``mrr``.

    Args:
        scorer: The model.
        split: ``"val"`` or ``"test"``.
        ranking_table: ``splits.ranking[split]``.
        hits_k: The ``k`` of each ``hits@k``.
        ci: When and how to bootstrap an interval for ``mrr``.

    Returns:
        One row per metric, bucket ``all``; under ``ci.below_n`` queries also
        ``mrr_ci_low`` and ``mrr_ci_high``. ``n`` is the number of queries.
    """
    ranks = ranking_ranks(scorer, split, ranking_table)
    n = len(ranks["all"])
    rows = [_row(split, "ranking", "all", "mrr", metrics.mrr(ranks["all"]), n)]
    rows += [
        _row(split, "ranking", "all", f"hits@{k}", metrics.hits_at_k(ranks["all"], k), n)
        for k in hits_k
    ]
    rows += [
        _row(split, "ranking", "all", f"mrr_vs_{t}", metrics.mrr(ranks[t]), len(ranks[t]))
        for t in ("hard", "random")
    ]
    if n < ci.below_n:
        bounds = metrics.mrr_interval(ranks["all"], ci.n_boot, ci.level, ci.seed)
        rows += _interval_rows(split, "ranking", "all", "mrr", bounds, n)
    return rows


# --- the official OGB protocol ---------------------------------------------------


def official_hits(
    positives: np.ndarray, negatives: np.ndarray, hits_k: Sequence[int], name: str = "ogbl-collab"
) -> dict[int, float]:
    """Return OGB's Hits@K: the share of positives scored above the K-th best negative.

    Every positive is compared with the same negatives, and a tie with the K-th negative
    counts against the model. The computation is ``ogb.linkproppred.Evaluator``'s.

    Args:
        positives, negatives: ``[P]`` and ``[M]`` scores.
        hits_k: The ``K`` values.
        name: The OGB dataset whose evaluator is used.
    """
    from ogb.linkproppred import Evaluator  # imported here: only the OGB runs need it

    evaluator = Evaluator(name=name)
    inputs = {"y_pred_pos": np.asarray(positives), "y_pred_neg": np.asarray(negatives)}
    values = {}
    for k in hits_k:
        evaluator.K = int(k)
        values[int(k)] = float(evaluator.eval(inputs)[f"hits@{int(k)}"])
    return values


def evaluate_ogb_official(
    scorer: LinkScorer,
    split: str,
    splits: LinkSplits,
    *,
    hits_k: Sequence[int] = (20, 50, 100),
    name: str = "ogbl-collab",
) -> list[dict[str, Any]]:
    """Run the official OGB protocol on one split: Hits@K against its official negatives.

    The negatives are the official set, unchanged.

    Returns:
        One row per ``K``, bucket ``all``; ``n`` is the number of positives.
    """
    labels, scores = binary_scores(scorer, split, splits)
    positives, negatives = scores[labels == 1], scores[labels == 0]
    values = official_hits(positives, negatives, hits_k, name)
    return [
        _row(split, "ogb_official", "all", f"hits@{k}", value, len(positives))
        for k, value in values.items()
    ]


def connected_report(
    splits: LinkSplits, hits_k: Sequence[int] = (20, 50, 100), name: str = "ogbl-collab"
) -> pd.DataFrame:
    """Show how often evaluation pairs are already edges of the graph they are scored on.

    On a time split a pair can collaborate again, so a positive may already be connected.
    ``hits@K`` is what the single bit "already connected" scores in the official protocol, a
    floor to read model results against.

    Returns:
        Per split: positives, negatives, the connected ones of each and their shares, and the
        Hits@K of that bit.
    """
    rows = {}
    for split in EVAL_SPLITS:
        graph = edge_keys(splits.mp(split), splits.num_nodes)
        found = {}
        for kind, pairs in (("pos", splits.pos(split)), ("neg", splits.neg(split))):
            found[kind] = contains(graph, pair_keys(*pairs.numpy(), splits.num_nodes))
        record: dict[str, float | int] = {}
        for kind, mask in found.items():
            record[f"n_{kind}"] = len(mask)
            record[f"{kind}_connected"] = int(mask.sum())
            record[f"{kind}_connected_share"] = float(mask.mean())
        bit = official_hits(found["pos"].astype(float), found["neg"].astype(float), hits_k, name)
        record |= {f"hits@{k} of 'connected'": value for k, value in bit.items()}
        rows[split] = record
    return pd.DataFrame(rows)


# --- selection -------------------------------------------------------------------


def selection_k(select_metric: str) -> int | None:
    """Return the ``K`` of a Hits@K selection metric, or ``None`` for ranking MRR.

    Raises:
        ValueError: If models can't be selected on the metric.
    """
    if select_metric == RANKING_MRR:
        return None
    k = select_metric.removeprefix(_OFFICIAL_HITS)
    if k != select_metric and k.isdigit() and int(k) > 0:
        return int(k)
    raise ValueError(
        f"Models are selected on {RANKING_MRR} or {_OFFICIAL_HITS}<K>, not on "
        f"eval.select_metric={select_metric}"
    )


def selection_value(scorer: LinkScorer, splits: LinkSplits, eval_cfg: Any) -> float:
    """Return the validation value of ``eval_cfg.select_metric`` for a model."""
    k = selection_k(eval_cfg["select_metric"])
    if k is None:
        return metrics.mrr(ranking_ranks(scorer, "val", splits.ranking["val"])["all"])
    rows = evaluate_ogb_official(scorer, "val", splits, hits_k=[k], name=eval_cfg["ogb"]["name"])
    return rows[0]["value"]


def evaluate(
    scorer: LinkScorer, split: str, splits: LinkSplits, eval_cfg: Any
) -> list[dict[str, Any]]:
    """Run the protocols listed in the eval config (``cfg.eval``) on one split.

    Raises:
        ValueError: If a protocol is unknown or the split can't be evaluated.
    """
    _check_split(split)
    chosen = list(eval_cfg["protocols"])
    if unknown := [name for name in chosen if name not in PROTOCOLS]:
        raise ValueError(f"Unknown protocols {unknown}; choose from {PROTOCOLS}")
    ci = CIParams(**eval_cfg["ci"])
    rows = []
    if "binary" in chosen:
        rows += evaluate_binary(
            scorer,
            split,
            splits,
            splits.buckets[f"{split}_binary"],
            lowdeg_threshold=eval_cfg["lowdeg_threshold"],
            ci=ci,
        )
    if "ogb_official" in chosen:
        ogb = eval_cfg["ogb"]
        rows += evaluate_ogb_official(scorer, split, splits, hits_k=ogb["hits_k"], name=ogb["name"])
    if "ranking" in chosen:
        ranking = splits.ranking[split]
        rows += evaluate_ranking(scorer, split, ranking, hits_k=eval_cfg["hits_k"], ci=ci)
    return rows
