"""Random forest, XGBoost and MLP on pair features (specs 05 and 06).

The search tunes on the real validation split: every sampled parameter set is fitted on the
balanced training pairs and compared on **validation ranking MRR**, or on the metric of
``eval.select_metric`` (OGB: validation Hits@50). It is a custom loop, because scikit-learn
scorers can't see the ranking table. Nothing in this module reads test data;
:class:`ClassicalScorer` featurises whatever split the evaluation protocols ask it for.

What describes a pair is a :class:`PairFeatures`. A feature store stands for the link
heuristics; Node2Vec (spec 06) brings its own.
"""

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import ParameterSampler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from fblp.data.negatives import draw_training_rows
from fblp.data.split import LinkSplits
from fblp.eval import metrics
from fblp.eval.protocols import RANKING_MRR, binary_included, official_hits, selection_k
from fblp.features.store import FeatureStore, set_pairs
from fblp.utils.openmp import import_xgboost

logger = logging.getLogger(__name__)

CLASSIFIERS = ("rf", "xgb", "mlp")
SELECTION_METRIC = "val_mrr"
_MODEL_FILE = "model.joblib"
# A forest's threads add up the trees in varying order, so equal probabilities can differ in
# the last bits. Rounding keeps ties exact and rankings repeatable.
_FOREST_DECIMALS = 12
# Rows per forward pass of the MLP, which bounds its memory on large sets.
_MLP_CHUNK = 100_000


def _check_classifier(classifier: str) -> None:
    if classifier not in CLASSIFIERS:
        raise ValueError(f"Unknown classifier {classifier!r}; use one of {CLASSIFIERS}")


# --- data ------------------------------------------------------------------------


def feature_matrix(store: FeatureStore, split: str, pairs: np.ndarray, setname: str) -> np.ndarray:
    """Return the ``[P, K]`` link features of ``pairs`` as a float64 matrix.

    Columns follow ``store.link_feature_names``. The tables come from the feature cache.
    """
    table = store.link_features(split, pairs, setname)
    return table[store.link_feature_names].to_numpy(dtype=np.float64)


class PairFeatures(Protocol):
    """What describes a pair of nodes to a classifier."""

    feature_names: list[str]

    def matrix(
        self, split: str, pairs: np.ndarray, setname: str, rows: np.ndarray | None = None
    ) -> np.ndarray:
        """Return one row of features per pair of the named set, on the split's graph.

        With ``rows``, only those rows of the set are returned.
        """
        ...


class HeuristicFeatures:
    """The link heuristics of a feature store as :class:`PairFeatures`."""

    def __init__(self, store: FeatureStore) -> None:
        self.store = store
        self.feature_names = store.link_feature_names

    def matrix(
        self, split: str, pairs: np.ndarray, setname: str, rows: np.ndarray | None = None
    ) -> np.ndarray:
        """Return the ``[P, K]`` heuristics of the set's pairs (or of its ``rows``)."""
        if rows is None:
            return feature_matrix(self.store, split, pairs, setname)
        table = self.store.link_features(split, pairs, setname)
        # Rows are chosen before the conversion, so the whole table isn't copied.
        return table[self.feature_names].iloc[rows].to_numpy(dtype=np.float64)


def as_pair_features(source: FeatureStore | PairFeatures) -> PairFeatures:
    """Return ``source`` as pair features; a feature store gives its link heuristics."""
    return HeuristicFeatures(source) if isinstance(source, FeatureStore) else source


def training_data(
    splits: LinkSplits, source: FeatureStore | PairFeatures, seed: int
) -> tuple[np.ndarray, ...]:
    """Return features and labels of the balanced training set.

    The pairs are chosen by :func:`fblp.data.negatives.draw_training_rows`: every training
    positive and as many negatives from the fixed pool.
    """
    rows, labels = draw_training_rows(splits.train_pos.size(1), splits.train_neg_pool.size(1), seed)
    pool = set_pairs(splits, "train_pool")
    return as_pair_features(source).matrix("train", pool, "train_pool", rows), labels


@dataclass(frozen=True)
class ValidationData:
    """The two validation sets, featurised: all a search needs to compare models.

    Attributes:
        x_binary, y_binary: ``val_binary``: used for AUC, XGBoost early stopping and
            permutation importance.
        x_rank: ``val_rank`` features, one row per candidate.
        query_ids, rank_labels: Query and label of every ranking row.
        included: Rows of ``x_binary`` that binary metrics measure; ``None`` for all.
        hits_k: Select on Hits@K of ``x_binary`` (positives against all its negatives, as
            OGB measures it) instead of ranking MRR.
        ogb_name: Whose evaluator computes Hits@K.
    """

    x_binary: np.ndarray
    y_binary: np.ndarray
    x_rank: np.ndarray
    query_ids: np.ndarray
    rank_labels: np.ndarray
    included: np.ndarray | None = None
    hits_k: int | None = None
    ogb_name: str = "ogbl-collab"

    @property
    def metric(self) -> str:
        """The metric a search selects on."""
        return SELECTION_METRIC if self.hits_k is None else f"val_hits@{self.hits_k}"

    def binary(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the features and labels that binary metrics measure."""
        if self.included is None:
            return self.x_binary, self.y_binary
        return self.x_binary[self.included], self.y_binary[self.included]

    def evaluate(self, estimator: Any) -> dict[str, float]:
        """Return the selection metric, ``val_mrr`` and ``val_auc`` of a fitted model."""
        ranks, _ = metrics.query_ranks(
            self.query_ids, predict_scores(estimator, self.x_rank), self.rank_labels
        )
        scores = predict_scores(estimator, self.x_binary)
        kept = slice(None) if self.included is None else self.included
        found = {
            SELECTION_METRIC: metrics.mrr(ranks),
            "val_auc": metrics.roc_auc(self.y_binary[kept], scores[kept]),
        }
        if self.hits_k is not None:
            positive = self.y_binary == 1
            hits = official_hits(scores[positive], scores[~positive], [self.hits_k], self.ogb_name)
            found = {self.metric: hits[self.hits_k], **found}
        return found


def validation_data(
    splits: LinkSplits, source: FeatureStore | PairFeatures, eval_cfg: Any | None = None
) -> ValidationData:
    """Featurise the validation binary and ranking sets.

    Args:
        splits: The splits.
        source: What describes a pair.
        eval_cfg: ``cfg.eval``, whose ``select_metric`` a search selects on; ranking MRR if
            omitted.
    """
    select = RANKING_MRR if eval_cfg is None else eval_cfg["select_metric"]
    k = selection_k(select)
    table = splits.buckets.get("val_binary")
    included = None
    if table is not None and "excluded" in table:
        included = binary_included(table)
    features = as_pair_features(source)
    ranking = splits.ranking["val"]
    n_pos, n_neg = splits.val_pos.size(1), splits.val_neg.size(1)
    return ValidationData(
        x_binary=features.matrix("val", set_pairs(splits, "val_binary"), "val_binary"),
        y_binary=np.repeat(np.array([1, 0], dtype=np.int64), [n_pos, n_neg]),
        x_rank=features.matrix("val", set_pairs(splits, "val_rank"), "val_rank"),
        query_ids=ranking["query_id"].to_numpy(),
        rank_labels=ranking["label"].to_numpy(),
        included=included,
        hits_k=k,
        ogb_name="ogbl-collab" if k is None else eval_cfg["ogb"]["name"],
    )


# --- estimators ------------------------------------------------------------------


def build_estimator(
    classifier: str, params: Mapping[str, Any], fixed: Mapping[str, Any], seed: int
) -> Any:
    """Return an unfitted model.

    Args:
        classifier: ``"rf"``, ``"xgb"`` or ``"mlp"`` (standardisation followed by an MLP).
        params: The sampled parameters, which override ``fixed``.
        fixed: Parameters shared by every trial.
        seed: Random state of the model.

    Raises:
        ValueError: If the classifier is unknown.
    """
    _check_classifier(classifier)
    options = {"random_state": seed, **fixed, **params}
    if classifier == "rf":
        return RandomForestClassifier(**options)
    if classifier == "xgb":
        return import_xgboost().XGBClassifier(**options)
    return make_pipeline(StandardScaler(), MLPClassifier(**options))


def fit_estimator(
    classifier: str,
    estimator: Any,
    train: tuple[np.ndarray, np.ndarray],
    valid: tuple[np.ndarray, np.ndarray],
) -> Any:
    """Fit a model on the training pairs. Only XGBoost looks at ``valid``, to stop early."""
    if classifier == "xgb":
        estimator.fit(*train, eval_set=[valid], verbose=False)
    else:
        estimator.fit(*train)
    return estimator


def _mlp_log_odds(pipeline: Pipeline, x: np.ndarray) -> np.ndarray:
    """Return the value of the MLP's output unit before the sigmoid."""
    preprocess, mlp = pipeline[:-1], pipeline[-1]
    if mlp.activation != "relu" or mlp.out_activation_ != "logistic":
        raise ValueError("Log-odds are implemented for a binary MLP with ReLU hidden layers")
    chunks = []
    for start in range(0, len(x), _MLP_CHUNK):
        values = preprocess.transform(x[start : start + _MLP_CHUNK])
        for weights, bias in zip(mlp.coefs_[:-1], mlp.intercepts_[:-1], strict=True):
            values = np.maximum(values @ weights + bias, 0.0)
        chunks.append((values @ mlp.coefs_[-1] + mlp.intercepts_[-1]).ravel())
    return np.concatenate(chunks) if chunks else np.empty(0)


def predict_scores(estimator: Any, x: np.ndarray) -> np.ndarray:
    """Return one score per row, higher meaning more likely an edge.

    Tree models give ``predict_proba[:, 1]`` (a forest's rounded to 12 decimals, so that
    equal votes stay exact ties). An MLP gives its log-odds: the same order, but
    confident probabilities would round to exactly 1 and tie, which Protocol R counts against
    the model.
    """
    if isinstance(estimator, Pipeline) and isinstance(estimator[-1], MLPClassifier):
        return _mlp_log_odds(estimator, x)
    probabilities = estimator.predict_proba(x)[:, 1]
    if isinstance(estimator, RandomForestClassifier):
        return np.round(probabilities, _FOREST_DECIMALS)
    return probabilities


class ClassicalScorer:
    """A fitted classifier as a :class:`fblp.eval.protocols.LinkScorer`.

    Args:
        estimator: A model fitted on these features, in their order.
        source: Pair features, or a feature store for its link heuristics. Either features
            pairs on the right split graph.
    """

    def __init__(self, estimator: Any, source: FeatureStore | PairFeatures) -> None:
        self.estimator = estimator
        self.features = as_pair_features(source)

    def score(self, split: str, pairs: np.ndarray, setname: str) -> np.ndarray:
        """Return one score per pair of the named set, higher meaning more likely an edge."""
        return predict_scores(self.estimator, self.features.matrix(split, pairs, setname))

    def query_scorer(
        self, split: str, pairs: np.ndarray, setname: str
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Prepare a set and return a function that scores any of its rows.

        The features are ready when it returns, so timing the function measures the model
        alone.
        """
        matrix = self.features.matrix(split, pairs, setname)
        return lambda rows: predict_scores(self.estimator, matrix[rows])


# --- search ----------------------------------------------------------------------


def _distribution(name: str, spec: Mapping[str, Any]) -> Any:
    kind = spec["type"]
    if kind == "choice":
        # YAML lists (hidden layer sizes) become the tuples scikit-learn expects.
        return [tuple(v) if isinstance(v, list) else v for v in spec["values"]]
    low, high = spec["low"], spec["high"]
    if not low < high:
        raise ValueError(f"Search space {name!r} needs low < high, got {low} and {high}")
    if kind == "int":
        return stats.randint(int(low), int(high) + 1)
    if kind == "uniform":
        return stats.uniform(float(low), float(high) - float(low))
    if kind == "loguniform":
        return stats.loguniform(float(low), float(high))
    raise ValueError(f"Search space {name!r} has unknown type {kind!r}")


def sample_params(
    space: Mapping[str, Mapping[str, Any]], n_iter: int, seed: int
) -> list[dict[str, Any]]:
    """Draw ``n_iter`` parameter sets from a search space; the same seed gives the same sets.

    Args:
        space: ``{parameter: {"type": "int" | "uniform" | "loguniform" | "choice", ...}}``,
            with ``low`` and ``high`` (both reachable) or ``values``.
        n_iter: Number of sets. A space of choices only can't give more than it holds.
        seed: Random seed.

    Raises:
        ValueError: If ``n_iter`` isn't positive or the space is malformed.
    """
    if n_iter < 1:
        raise ValueError(f"n_iter must be positive, got {n_iter}")
    distributions = {name: _distribution(name, spec) for name, spec in sorted(space.items())}
    drawn = ParameterSampler(distributions, n_iter=n_iter, random_state=seed)
    # NumPy scalars become plain Python values, which print and serialise cleanly.
    return [
        {name: v.item() if isinstance(v, np.generic) else v for name, v in params.items()}
        for params in drawn
    ]


@dataclass(frozen=True)
class Trial:
    """One parameter set of a search and what it scored on validation."""

    params: dict[str, Any]
    metrics: dict[str, float]
    seconds: float


def select_best(
    candidates: Sequence[Mapping[str, Any]],
    fit: Callable[[dict[str, Any]], Any],
    evaluate: Callable[[Any], Mapping[str, float]],
    metric: str = SELECTION_METRIC,
) -> tuple[int, Any, list[Trial]]:
    """Fit every candidate and keep the one with the highest validation ``metric``.

    Only the best model so far is held in memory. Ties go to the earlier candidate, and a
    NaN score never wins.

    Args:
        candidates: Parameter sets.
        fit: Returns a fitted model for a parameter set.
        evaluate: Returns a model's validation metrics, including ``metric``.
        metric: The selection metric.

    Returns:
        The index of the best candidate, its fitted model and every trial in order.

    Raises:
        ValueError: If there are no candidates or none has a finite ``metric``.
    """
    trials: list[Trial] = []
    best, best_model, best_score = None, None, -np.inf
    for number, params in enumerate(candidates):
        start = time.perf_counter()
        model = fit(dict(params))
        scored = dict(evaluate(model))
        trial = Trial(dict(params), scored, round(time.perf_counter() - start, 3))
        trials.append(trial)
        score = scored[metric]
        if score > best_score:
            best, best_model, best_score = number, model, score
        logger.info(
            "Trial %d/%d: %s %.4f in %.1f s %s",
            number + 1,
            len(candidates),
            metric,
            score,
            trial.seconds,
            params,
        )
    if best is None:
        raise ValueError(f"No candidate produced a finite {metric}")
    return best, best_model, trials


@dataclass
class SearchResult:
    """The outcome of one classifier's search.

    Attributes:
        classifier: ``"rf"``, ``"xgb"`` or ``"mlp"``.
        estimator: The best trial's model, fitted on the training pairs only.
        best_index: Position of that trial in ``trials``.
        trials: Every trial, in the order tried.
        feature_names: Columns of the feature matrix the model was fitted on.
        metric: The validation metric the search selected on.
    """

    classifier: str
    estimator: Any
    best_index: int
    trials: list[Trial]
    feature_names: list[str]
    metric: str = SELECTION_METRIC

    @property
    def best(self) -> Trial:
        """The selected trial."""
        return self.trials[self.best_index]

    def table(self) -> pd.DataFrame:
        """Return one row per trial, best validation ``metric`` first."""
        rows = [
            {
                "trial": number,
                "selected": number == self.best_index,
                **trial.metrics,
                "seconds": trial.seconds,
                **trial.params,
            }
            for number, trial in enumerate(self.trials)
        ]
        table = pd.DataFrame(rows)
        return table.sort_values(self.metric, ascending=False, kind="stable", ignore_index=True)


def search(
    classifier: str,
    model_cfg: DictConfig,
    train: tuple[np.ndarray, np.ndarray],
    validation: ValidationData,
    feature_names: Sequence[str],
    seed: int,
) -> SearchResult:
    """Random search for one classifier, selected on ``validation.metric``.

    Args:
        classifier: ``"rf"``, ``"xgb"`` or ``"mlp"``.
        model_cfg: ``cfg.model``: ``n_iter`` and, per classifier, ``fixed`` and ``search``.
        train: Features and labels of the training pairs.
        validation: The featurised validation sets.
        feature_names: Column names of the feature matrices.
        seed: Seeds both the parameter draw and the models.

    Raises:
        ValueError: If the classifier is unknown or the config is malformed.
    """
    _check_classifier(classifier)
    settings = OmegaConf.to_container(model_cfg[classifier], resolve=True)
    candidates = sample_params(settings["search"], model_cfg["n_iter"], seed)
    valid = validation.binary()

    def fit(params: dict[str, Any]) -> Any:
        estimator = build_estimator(classifier, params, settings["fixed"], seed)
        return fit_estimator(classifier, estimator, train, valid)

    def evaluate(estimator: Any) -> dict[str, float]:
        scored = validation.evaluate(estimator)
        if classifier == "xgb":
            scored["n_trees"] = estimator.best_iteration + 1
        if classifier == "mlp":
            scored["epochs"] = estimator[-1].n_iter_
        return scored

    logger.info("Searching %d parameter sets for %s", len(candidates), classifier)
    best, estimator, trials = select_best(candidates, fit, evaluate, validation.metric)
    return SearchResult(classifier, estimator, best, trials, list(feature_names), validation.metric)


# --- importances -----------------------------------------------------------------


def native_importance(classifier: str, estimator: Any, n_features: int) -> np.ndarray | None:
    """Return a tree model's own feature importances, summing to 1.

    ``rf``: mean impurity decrease. ``xgb``: average gain per split, over the trees used for
    prediction. ``None`` for the MLP, which has none.
    """
    _check_classifier(classifier)
    if classifier == "rf":
        return np.asarray(estimator.feature_importances_, dtype=np.float64)
    if classifier == "mlp":
        return None
    booster = estimator.get_booster()[: estimator.best_iteration + 1]
    gains = np.zeros(n_features)
    # Features are called f0, f1, ... after fitting on a matrix; unused ones are absent.
    for name, gain in booster.get_score(importance_type="gain").items():
        gains[int(name[1:])] = gain
    return gains / gains.sum() if gains.sum() > 0 else gains


def importance_table(
    result: SearchResult,
    validation: ValidationData,
    *,
    n_repeats: int,
    max_rows: int | None,
    seed: int,
) -> pd.DataFrame:
    """Return native and permutation importances of the selected model.

    The permutation importance of a feature is the drop in validation ROC-AUC when its values
    are shuffled, on a random subset of ``val_binary``.

    Args:
        result: A finished search.
        validation: The validation sets of that search.
        n_repeats: Shuffles per feature.
        max_rows: Validation pairs used; ``None`` uses all.
        seed: Seeds the subset and the shuffles.

    Returns:
        ``feature``, ``native`` (NaN for the MLP), ``permutation`` and ``permutation_std``,
        sorted by ``permutation``.
    """
    x, y = validation.binary()
    if max_rows is not None and max_rows < len(y):
        rows = np.random.default_rng(seed).choice(len(y), size=max_rows, replace=False)
        x, y = x[rows], y[rows]

    def auc(estimator: Any, features: np.ndarray, labels: np.ndarray) -> float:
        return metrics.roc_auc(labels, predict_scores(estimator, features))

    permuted = permutation_importance(
        result.estimator, x, y, scoring=auc, n_repeats=n_repeats, random_state=seed
    )
    native = native_importance(result.classifier, result.estimator, len(result.feature_names))
    table = pd.DataFrame(
        {
            "feature": result.feature_names,
            "native": np.nan if native is None else native,
            "permutation": permuted.importances_mean,
            "permutation_std": permuted.importances_std,
        }
    )
    return table.sort_values("permutation", ascending=False, kind="stable", ignore_index=True)


# --- saved models ----------------------------------------------------------------


def save_model(folder: str | Path, result: SearchResult) -> Path:
    """Save the selected model with its feature names to ``<folder>/model.joblib``."""
    path = Path(folder) / _MODEL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "classifier": result.classifier,
        "estimator": result.estimator,
        "params": result.best.params,
        "feature_names": result.feature_names,
    }
    joblib.dump(payload, path, compress=3)
    return path


def load_model(folder: str | Path) -> dict[str, Any]:
    """Load a model written by :func:`save_model`.

    The file is a pickle: only load models this project wrote itself.
    """
    import_xgboost()  # unpickling an XGBoost model would otherwise import it unprotected
    return joblib.load(Path(folder) / _MODEL_FILE)
