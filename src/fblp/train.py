"""Run an experiment from the terminal or a notebook; both call the same code.

Usage::

    uv run python -m fblp.train model=heuristic model.classifier=xgb data=fb_sample
    uv run python -m fblp.train -m model=graphsage,gatv2 use_heuristics=false,true
    uv run python -m fblp.train -m model=node2vec model.classifier=rf,xgb,mlp \
        use_heuristics=false,true

:func:`run` trains and records one configuration. It is made of three steps, so that a
notebook can also show each one:

1. ``prepare_*`` builds or loads the splits and features (and the Node2Vec embeddings);
2. ``fit_*`` trains and selects a model **on train and validation only**;
3. ``report_*`` evaluates the selected model on test, once, and saves the results.

The models are the heuristic baseline (spec 05), and Node2Vec, GraphSAGE and GATv2, each
without and with link heuristics (spec 06). With ``data=ogb_collab`` the same code runs the
benchmark of spec 07, selecting on validation Hits@50.
"""

import copy
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from fblp.config import find_repo_root, resolve_paths
from fblp.data.build import build_link_splits, save_id_map
from fblp.data.load_ogb import check_supervision
from fblp.data.split import LinkSplits
from fblp.eval.compare import scoring_latency
from fblp.eval.protocols import RANKING_MRR, LinkScorer, evaluate
from fblp.eval.results import add_context, append_results, metric_table, new_run_id, run_context
from fblp.features.store import FeatureStore
from fblp.models import classical, node2vec, train_gnn
from fblp.utils import cache
from fblp.utils.logging import init_run, log_epoch, log_results, log_table, run_url
from fblp.utils.seed import seed_everything

logger = logging.getLogger(__name__)

HEURISTIC = "heuristic"
NODE2VEC = "node2vec"
GNN_MODELS = ("graphsage", "gatv2")
MODELS = (HEURISTIC, NODE2VEC, *GNN_MODELS)


def _prepared(cfg: DictConfig, *models: str) -> tuple[DictConfig, LinkSplits]:
    """Check the model, copy the config, seed the run and build (or load) the splits."""
    if cfg.model.name not in models:
        expected = " or ".join(f"model={name}" for name in models)
        raise ValueError(f"Expected {expected}, got model={cfg.model.name}")
    check_supervision(cfg)  # before anything is built: some choices would leak
    cfg = copy.deepcopy(cfg)
    seed_everything(cfg.seed)
    return cfg, build_link_splits(cfg)


# --- classical classifiers: the heuristic baseline and Node2Vec ------------------


@dataclass
class HeuristicExperiment:
    """What every classifier of one data config shares.

    The training and validation matrices are featurised on first use and then kept.
    """

    cfg: DictConfig
    splits: LinkSplits
    store: FeatureStore

    @cached_property
    def features(self) -> classical.PairFeatures:
        """What describes a pair to the classifiers."""
        return classical.HeuristicFeatures(self.store)

    @cached_property
    def training(self) -> tuple[np.ndarray, np.ndarray]:
        """Features and labels of the balanced training pairs."""
        return classical.training_data(self.splits, self.features, self.cfg.seed)

    @cached_property
    def validation(self) -> classical.ValidationData:
        """The featurised validation sets."""
        return classical.validation_data(self.splits, self.features, self.cfg.eval)


@dataclass
class Node2VecExperiment(HeuristicExperiment):
    """Node2Vec embeddings and the pair features built on them.

    ``store`` is ``None`` unless ``use_heuristics`` adds the link heuristics.
    """

    store: FeatureStore | None
    embeddings: node2vec.Embeddings

    @cached_property
    def features(self) -> classical.PairFeatures:
        return node2vec.Node2VecFeatures(
            self.embeddings.z, self.store, directed=self.splits.directed
        )


@dataclass
class ClassicalFit:
    """A selected classifier with its validation results.

    Attributes:
        run_id: Names the result rows, the W&B run and the artifact folder.
        search: The search, holding the selected model.
        scorer: The model behind the :class:`fblp.eval.protocols.LinkScorer` interface.
        val_rows: Validation results of both protocols, without run context.
        rows: Every saved result row; empty until the model has been reported.
        latency_ms: Time to score one ranking query, set when the model is reported.
    """

    run_id: str
    search: classical.SearchResult
    scorer: classical.ClassicalScorer
    val_rows: list[dict[str, Any]]
    rows: list[dict[str, Any]]
    latency_ms: float | None = None

    @property
    def classifier(self) -> str:
        return self.search.classifier


def prepare_heuristic(cfg: DictConfig) -> HeuristicExperiment:
    """Seed the run and build (or load) the splits and the feature store.

    Args:
        cfg: A config composed with ``model=heuristic``. It isn't modified; the experiment
            holds a copy with ``use_heuristics`` set, since heuristics are this model's input.

    Raises:
        ValueError: If the config is for another model.
    """
    cfg, splits = _prepared(cfg, HEURISTIC)
    cfg.use_heuristics = True
    return HeuristicExperiment(cfg, splits, FeatureStore(cfg, splits))


def prepare_node2vec(cfg: DictConfig) -> Node2VecExperiment:
    """Seed the run, build (or load) the splits, features and Node2Vec embeddings.

    The embeddings are trained once per settings and seed and then reused, so the classifiers
    of one config share them.

    Raises:
        ValueError: If the config is for another model.
    """
    cfg, splits = _prepared(cfg, NODE2VEC)
    store = FeatureStore(cfg, splits) if cfg.use_heuristics else None
    return Node2VecExperiment(cfg, splits, store, node2vec.build_embeddings(cfg, splits))


def _fit_classical(
    experiment: HeuristicExperiment, classifier: str | None, model: str
) -> ClassicalFit:
    cfg = experiment.cfg
    result = classical.search(
        classifier or cfg.model.classifier,
        cfg.model,
        experiment.training,
        experiment.validation,
        experiment.features.feature_names,
        cfg.seed,
    )
    scorer = classical.ClassicalScorer(result.estimator, experiment.features)
    val_rows = evaluate(scorer, "val", experiment.splits, cfg.eval)
    run_id = new_run_id(model, cfg.use_heuristics)
    return ClassicalFit(run_id, result, scorer, val_rows, rows=[])


def fit_heuristic(experiment: HeuristicExperiment, classifier: str | None = None) -> ClassicalFit:
    """Search one classifier on ``cfg.eval.select_metric`` (Facebook: validation MRR) and
    evaluate the winner on validation.

    Test data isn't read.

    Args:
        experiment: From :func:`prepare_heuristic`.
        classifier: ``"rf"``, ``"xgb"`` or ``"mlp"``; ``cfg.model.classifier`` if omitted.
    """
    return _fit_classical(experiment, classifier, HEURISTIC)


def fit_node2vec(experiment: Node2VecExperiment, classifier: str | None = None) -> ClassicalFit:
    """Like :func:`fit_heuristic`, on the Node2Vec pair features. Test data isn't read."""
    return _fit_classical(experiment, classifier, NODE2VEC)


def importances(experiment: HeuristicExperiment, fit: ClassicalFit) -> Any:
    """Return :func:`fblp.models.classical.importance_table` with the configured settings."""
    settings = experiment.cfg.model.permutation
    return classical.importance_table(
        fit.search,
        experiment.validation,
        n_repeats=settings.n_repeats,
        max_rows=settings.max_rows,
        seed=experiment.cfg.seed,
    )


# --- GNNs ------------------------------------------------------------------------


@dataclass
class GNNExperiment:
    """What the GNN runs of one data config share: the splits and the features."""

    cfg: DictConfig
    splits: LinkSplits
    store: FeatureStore


@dataclass
class GNNFit:
    """A trained GNN with its validation results; fields as in :class:`ClassicalFit`."""

    run_id: str
    result: train_gnn.GNNResult
    val_rows: list[dict[str, Any]]
    rows: list[dict[str, Any]]
    latency_ms: float | None = None

    @property
    def scorer(self) -> train_gnn.GNNScorer:
        return self.result.scorer

    @property
    def classifier(self) -> str:
        return train_gnn.CLASSIFIER


def prepare_gnn(cfg: DictConfig) -> GNNExperiment:
    """Seed the run and build (or load) the splits and the feature store.

    Raises:
        ValueError: If the config isn't for a GNN.
    """
    cfg, splits = _prepared(cfg, *GNN_MODELS)
    return GNNExperiment(cfg, splits, FeatureStore(cfg, splits))


def fit_gnn(
    experiment: GNNExperiment, on_epoch: Callable[[dict[str, float]], None] | None = None
) -> GNNFit:
    """Train the GNN with early stopping on ``cfg.eval.select_metric`` (Facebook: validation
    MRR) and evaluate it on validation.

    Test data isn't read. The seed is set again here, so that a fit doesn't depend on what
    ran before it.
    """
    cfg = experiment.cfg
    seed_everything(cfg.seed)
    result = train_gnn.train_gnn(cfg, experiment.splits, experiment.store, on_epoch)
    val_rows = evaluate(result.scorer, "val", experiment.splits, cfg.eval)
    run_id = new_run_id(cfg.model.name, cfg.use_heuristics)
    return GNNFit(run_id, result, val_rows, rows=[])


# --- reporting -------------------------------------------------------------------


def _report(
    cfg: DictConfig,
    splits: LinkSplits,
    fit: ClassicalFit | GNNFit,
    *,
    use_node_features: bool,
    features_key: str,
    group: str | None,
    tags: list[str],
    log_extra: Callable[[Any], None],
    save: Callable[[Path], None],
) -> list[dict[str, Any]]:
    """Evaluate on test, append the rows, log the run and save the model."""
    scorer: LinkScorer = fit.scorer
    test_rows = evaluate(scorer, "test", splits, cfg.eval)
    fit.latency_ms = scoring_latency(scorer, splits, cfg.eval.latency_queries)
    run = init_run(cfg, tags=tags, group=group)
    try:
        context = run_context(
            cfg,
            model=cfg.model.name,
            classifier=fit.classifier,
            use_node_features=use_node_features,
            data_key=splits.meta["data_key"],
            features_key=features_key,
            run_id=fit.run_id,
            wandb_url=run_url(run),
        )
        rows = add_context([*fit.val_rows, *test_rows], context)
        path = append_results(rows, cfg.eval.results_file)
        fit.rows = rows
        logger.info("Appended %d result rows of %s to %s", len(rows), fit.run_id, path)
        log_extra(run)
        log_results(run, rows)
        run.summary.update({"latency_ms_per_query": fit.latency_ms})
        if cfg.model.save_model:
            folder = Path(cfg.paths.artifacts) / fit.run_id
            save(folder)
            OmegaConf.save(cfg, folder / "config.yaml", resolve=True)
            logger.info("Saved the model to %s", folder)
    finally:
        run.finish()
    return rows


def _already_reported(fit: ClassicalFit | GNNFit) -> bool:
    if fit.rows:
        logger.warning("Run %s is already recorded; not evaluating test again", fit.run_id)
    return bool(fit.rows)


def report_heuristic(
    experiment: HeuristicExperiment, fit: ClassicalFit, *, group: str | None = None
) -> list[dict[str, Any]]:
    """Evaluate a selected model on test and record the run.

    Appends the validation and test rows to ``cfg.eval.results_file``, logs the run to
    Weights & Biases and, if ``cfg.model.save_model``, saves the model with its config to
    ``<paths.artifacts>/<run_id>/``.

    Args:
        experiment: The experiment the model was fitted in.
        fit: From :func:`fit_heuristic`.
        group: W&B run group, normally the notebook name.

    Returns:
        The rows written. Calling again for the same fit returns them without evaluating or
        writing anything: test is evaluated once per final model.
    """
    if _already_reported(fit):
        return fit.rows
    cfg = copy.deepcopy(experiment.cfg)
    cfg.model.classifier = fit.classifier
    return _report(
        cfg,
        experiment.splits,
        fit,
        use_node_features=False,
        features_key=experiment.store.features_key,
        group=group,
        tags=[fit.classifier],
        log_extra=lambda run: log_table(run, "search", fit.search.table()),
        save=lambda folder: classical.save_model(folder, fit.search),
    )


def report_node2vec(
    experiment: Node2VecExperiment, fit: ClassicalFit, *, group: str | None = None
) -> list[dict[str, Any]]:
    """Like :func:`report_heuristic`; the saved folder also holds the embeddings.

    The recorded config names the backend that trained them.
    """
    if _already_reported(fit):
        return fit.rows
    cfg = copy.deepcopy(experiment.cfg)
    cfg.model.classifier = fit.classifier
    embeddings = experiment.embeddings
    cfg.model.backend = embeddings.backend

    def log_extra(run: Any) -> None:
        log_table(run, "search", fit.search.table())
        run.summary.update(
            {"node2vec/backend": embeddings.backend, "node2vec/seconds": embeddings.seconds}
        )

    def save(folder: Path) -> None:
        classical.save_model(folder, fit.search)
        cache.save_tensors(embeddings.z, folder / "embeddings.pt")
        save_id_map(folder, experiment.splits)

    store = experiment.store
    return _report(
        cfg,
        experiment.splits,
        fit,
        use_node_features=False,
        features_key="" if store is None else store.features_key,
        group=group,
        tags=[fit.classifier, embeddings.backend],
        log_extra=log_extra,
        save=save,
    )


def report_gnn(
    experiment: GNNExperiment, fit: GNNFit, *, group: str | None = None
) -> list[dict[str, Any]]:
    """Like :func:`report_heuristic`; logs the training curve and saves a checkpoint."""
    if _already_reported(fit):
        return fit.rows
    result = fit.result

    def log_extra(run: Any) -> None:
        for record in result.history.to_dict("records"):
            log_epoch(run, int(record.pop("epoch")), record)
        run.summary.update(
            {
                "best_epoch": result.best_epoch,
                "device": result.device,
                "train_seconds": result.seconds,
                **{f"memory/{name}": value for name, value in result.memory.items()},
            }
        )

    return _report(
        experiment.cfg,
        experiment.splits,
        fit,
        use_node_features=True,
        features_key=experiment.store.features_key,
        group=group,
        tags=[result.mode],
        log_extra=log_extra,
        save=lambda folder: train_gnn.save_checkpoint(folder, result, experiment.store),
    )


# --- one run ---------------------------------------------------------------------


def _val_value(rows: list[dict[str, Any]], select_metric: str) -> float:
    """Return the overall validation value of ``val/<protocol>/<metric>`` from result rows."""
    split, protocol, metric = select_metric.split("/")
    wanted = (split, protocol, "all", metric)
    for row in rows:
        if (row["split"], row["protocol"], row["bucket"], row["metric"]) == wanted:
            return row["value"]
    return float("nan")


def run(cfg: DictConfig, *, group: str = "cli") -> dict[str, Any]:
    """Train the configured model, evaluate validation and test, and record the run.

    Args:
        cfg: A composed config with absolute paths.
        group: W&B run group, normally the notebook name.

    Returns:
        ``run_id``, ``model``, ``classifier``, ``use_heuristics``, ``seed``, the ``params``
        used, ``val_mrr``, ``select_metric`` and its validation value ``val_score``,
        ``latency_ms`` (per ranking query), ``seconds`` (the whole run),
        the result ``rows``, the ``results_file`` they were appended to and the ``artifacts``
        folder (``None`` if models aren't saved). Node2Vec adds ``backend``; the GNNs add
        ``history``, the training curve.

    Raises:
        ValueError: If the model is unknown.
    """
    name = cfg.model.name
    if name not in MODELS:
        raise ValueError(f"Unknown model={name}; use one of {MODELS}")
    start = time.perf_counter()
    extra: dict[str, Any] = {}
    if name == HEURISTIC:
        experiment = prepare_heuristic(cfg)
        fit = fit_heuristic(experiment)
        rows = report_heuristic(experiment, fit, group=group)
        params = fit.search.best.params
    elif name == NODE2VEC:
        experiment = prepare_node2vec(cfg)
        fit = fit_node2vec(experiment)
        rows = report_node2vec(experiment, fit, group=group)
        params = fit.search.best.params
        extra["backend"] = experiment.embeddings.backend
    else:
        experiment = prepare_gnn(cfg)
        fit = fit_gnn(experiment)
        rows = report_gnn(experiment, fit, group=group)
        params = fit.result.params()
        extra["history"] = fit.result.history
    seconds = round(time.perf_counter() - start, 1)
    logger.info("Run %s took %.1f min", fit.run_id, seconds / 60)
    saved = experiment.cfg.model.save_model
    return {
        "run_id": fit.run_id,
        "model": name,
        "classifier": fit.classifier,
        "use_heuristics": bool(experiment.cfg.use_heuristics),
        "seed": int(experiment.cfg.seed),
        "params": params,
        "val_mrr": _val_value(rows, RANKING_MRR),
        "select_metric": experiment.cfg.eval.select_metric,
        "val_score": _val_value(rows, experiment.cfg.eval.select_metric),
        "latency_ms": fit.latency_ms,
        "seconds": seconds,
        "rows": rows,
        "results_file": experiment.cfg.eval.results_file,
        "artifacts": str(Path(experiment.cfg.paths.artifacts) / fit.run_id) if saved else None,
        **extra,
    }


@hydra.main(version_base="1.3", config_path=str(find_repo_root() / "configs"), config_name="config")
def main(cfg: DictConfig) -> None:
    """Entry point of ``python -m fblp.train``; supports Hydra's ``-m`` sweeps."""
    outcome = run(resolve_paths(cfg))
    print(f"Run {outcome['run_id']} ({outcome['classifier']}): {outcome['params']}")
    for protocol in ("ogb_official", "binary", "ranking"):
        if any(row["protocol"] == protocol for row in outcome["rows"]):
            print(f"\n{protocol}")
            print(metric_table(outcome["rows"], protocol).to_string())
    print(f"\nResults appended to {outcome['results_file']}")
    print(f"Took {outcome['seconds'] / 60:.1f} min; model saved to {outcome['artifacts']}")


if __name__ == "__main__":
    main()
