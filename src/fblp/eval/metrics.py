"""Ranking and binary metrics as pure NumPy functions (spec 04, sections 3.2 and 3.3).

Scores are "higher means more likely an edge". A metric that is undefined for its input is
NaN, never a placeholder such as 0.5.
"""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def as_scores(scores: np.ndarray, n: int) -> np.ndarray:
    """Return scores as a finite float vector of length ``n``.

    Raises:
        ValueError: On the wrong shape, or on NaN or infinite scores. A NaN would otherwise
            rank first, because no comparison with it is true.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (n,):
        raise ValueError(f"Expected {n} scores in one dimension, got shape {scores.shape}")
    if not np.isfinite(scores).all():
        raise ValueError(f"{int((~np.isfinite(scores)).sum())} scores are NaN or infinite")
    return scores


def _as_labels(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.isin(labels, (0, 1)).all():
        raise ValueError("Labels must be a vector of 0s and 1s")
    return labels.astype(np.int64)


# --- ranking ---------------------------------------------------------------------


def query_ranks(
    query_ids: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    negatives: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rank the positive of every query among its negatives, counting ties against it.

    ``rank = 1 + number of negatives scoring at least as high as the positive``.

    Args:
        query_ids: Query of every candidate. Rows may be in any order.
        scores: Score of every candidate.
        labels: 1 for the positive of a query, 0 for a negative.
        negatives: Optional mask choosing which negatives take part.

    Returns:
        The rank of every query and the number of negatives it was ranked against, both
        ordered by ``query_id``.

    Raises:
        ValueError: If a query doesn't have exactly one positive, or the inputs are
            malformed.
    """
    query_ids = np.asarray(query_ids)
    labels = _as_labels(labels)
    scores = as_scores(scores, len(labels))
    if query_ids.shape != labels.shape:
        raise ValueError("query_ids, scores and labels must have the same length")
    ids, query = np.unique(query_ids, return_inverse=True)
    positive = labels == 1
    if not (np.bincount(query[positive], minlength=len(ids)) == 1).all():
        raise ValueError("Every query needs exactly one positive")

    positive_score = np.empty(len(ids))
    positive_score[query[positive]] = scores[positive]
    counted = ~positive
    if negatives is not None:
        counted &= np.asarray(negatives, dtype=bool)
    above = counted & (scores >= positive_score[query])
    ranks = 1 + np.bincount(query[above], minlength=len(ids))
    return ranks, np.bincount(query[counted], minlength=len(ids))


def mrr(ranks: np.ndarray) -> float:
    """Return the mean of ``1 / rank``, or NaN without queries."""
    ranks = np.asarray(ranks, dtype=np.float64)
    return float(np.mean(1.0 / ranks)) if ranks.size else float("nan")


def hits_at_k(ranks: np.ndarray, k: int) -> float:
    """Return the share of queries with ``rank <= k``, or NaN without queries."""
    ranks = np.asarray(ranks)
    return float(np.mean(ranks <= k)) if ranks.size else float("nan")


def mrr_interval(ranks: np.ndarray, n_boot: int, level: float, seed: int) -> tuple[float, float]:
    """Return a percentile bootstrap interval for MRR, resampling queries.

    NaN for fewer than two queries.
    """
    reciprocal = 1.0 / np.asarray(ranks, dtype=np.float64)
    if reciprocal.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, reciprocal.size, size=(n_boot, reciprocal.size))
    return _percentiles(reciprocal[drawn].mean(axis=1), level)


def _percentiles(estimates: np.ndarray, level: float) -> tuple[float, float]:
    if not 0 < level < 1:
        raise ValueError(f"The interval level must be in (0, 1), got {level}")
    low, high = np.quantile(estimates, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


# --- binary ----------------------------------------------------------------------


def _both_classes(labels: np.ndarray) -> bool:
    return bool(labels.size) and 0 < labels.sum() < labels.size


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Return the area under the ROC curve, or NaN unless both classes are present."""
    labels = _as_labels(labels)
    scores = as_scores(scores, len(labels))
    return float(roc_auc_score(labels, scores)) if _both_classes(labels) else float("nan")


def avg_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Return the average precision, or NaN unless both classes are present."""
    labels = _as_labels(labels)
    scores = as_scores(scores, len(labels))
    if not _both_classes(labels):
        return float("nan")
    return float(average_precision_score(labels, scores))


def roc_auc_interval(
    labels: np.ndarray, scores: np.ndarray, n_boot: int, level: float, seed: int
) -> tuple[float, float]:
    """Return a percentile bootstrap interval for ROC-AUC.

    Positives and negatives are resampled separately, so every resample has both. NaN with
    fewer than two of either: resampling one pair would hide its uncertainty. Memory grows
    with positives times negatives, so this is meant for small sets.
    """
    labels = _as_labels(labels)
    scores = as_scores(scores, len(labels))
    positive, negative = scores[labels == 1], scores[labels == 0]
    if min(positive.size, negative.size) < 2:
        return float("nan"), float("nan")
    # AUC is the share of (positive, negative) pairs in the right order, ties counting half.
    difference = positive[:, None] - negative[None, :]
    wins = (difference > 0) + 0.5 * (difference == 0)
    rng = np.random.default_rng(seed)
    # How often each pair is drawn in each resample.
    weight_pos, weight_neg = (
        rng.multinomial(size, np.full(size, 1 / size), size=n_boot)
        for size in (positive.size, negative.size)
    )
    estimates = ((weight_pos @ wins) * weight_neg).sum(axis=1) / (positive.size * negative.size)
    return _percentiles(estimates, level)


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Return the threshold ``t`` that maximises F1 when predicting ``score >= t``.

    The threshold is one of the scores. Among equally good thresholds the highest wins.

    Raises:
        ValueError: If there are no positives.
    """
    labels = _as_labels(labels)
    scores = as_scores(scores, len(labels))
    n_positive = labels.sum()
    if n_positive == 0:
        raise ValueError("A threshold can't be chosen without positives")
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    true_positive = np.cumsum(labels[order])
    f1 = 2 * true_positive / (np.arange(1, len(ranked) + 1) + n_positive)
    # Equal scores can't be separated, so only the end of each tied group is a choice.
    ends = np.flatnonzero(np.append(ranked[1:] != ranked[:-1], True))
    return float(ranked[ends[np.argmax(f1[ends])]])


def threshold_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """Return F1, precision and recall when predicting ``score >= threshold``.

    With a single class all but recall are NaN: precision would be 1 or 0 whatever the
    model does. Recall is NaN without positives, precision without predicted positives.
    """
    labels = _as_labels(labels)
    scores = as_scores(scores, len(labels))
    predicted = scores >= threshold
    true_positive = int((predicted & (labels == 1)).sum())
    n_predicted, n_positive = int(predicted.sum()), int(labels.sum())
    nan = float("nan")
    recall = true_positive / n_positive if n_positive else nan
    if not _both_classes(labels):
        return {"f1": nan, "precision": nan, "recall": recall}
    return {
        "f1": 2 * true_positive / (n_predicted + n_positive),
        "precision": true_positive / n_predicted if n_predicted else nan,
        "recall": recall,
    }
