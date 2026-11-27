"""Run an experiment from the terminal or a notebook; both call the same code.

Usage: uv run python -m fblp.train model=heuristic model.classifier=xgb data=fb_sample

The heuristic experiment (spec 05) is split in steps, so that a notebook can show each one:

1. :func:`prepare_heuristic` builds or loads the splits and the features;
2. :func:`fit_heuristic` searches one classifier **on train and validation only**;
3. :func:`report_heuristic` evaluates the selected model on test, once, and saves results.

The other models are added by spec 06.
"""

import copy
import logging
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from fblp.config import find_repo_root, resolve_paths
from fblp.data.build import build_link_splits
from fblp.data.split import LinkSplits
from fblp.eval.protocols import evaluate
from fblp.eval.results import add_context, append_results, metric_table, new_run_id, run_context
from fblp.features.store import FeatureStore
from fblp.models import classical
from fblp.utils.logging import init_run, log_results, log_table, run_url
from fblp.utils.seed import seed_everything

logger = logging.getLogger(__name__)

HEURISTIC = "heuristic"


@dataclass
class HeuristicExperiment:
    """What every classifier of one data config shares.

    The training and validation matrices are featurised on first use and then kept.
    """

    cfg: DictConfig
    splits: LinkSplits
    store: FeatureStore

    @cached_property
    def training(self) -> tuple[np.ndarray, np.ndarray]:
        """Features and labels of the balanced training pairs."""
        return classical.training_data(self.splits, self.store, self.cfg.seed)

    @cached_property
    def validation(self) -> classical.ValidationData:
        """The featurised validation sets."""
        return classical.validation_data(self.splits, self.store)


@dataclass
class HeuristicFit:
    """A selected model with its validation results.

    Attributes:
        run_id: Names the result rows, the W&B run and the artifact folder.
        search: The search, holding the selected model.
        scorer: The model behind the :class:`fblp.eval.protocols.LinkScorer` interface.
        val_rows: Validation results of both protocols, without run context.
        rows: Every saved result row; empty until :func:`report_heuristic` has run.
    """

    run_id: str
    search: classical.SearchResult
    scorer: classical.ClassicalScorer
    val_rows: list[dict[str, Any]]
    rows: list[dict[str, Any]]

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
    if cfg.model.name != HEURISTIC:
        raise ValueError(f"Expected model={HEURISTIC}, got model={cfg.model.name}")
    cfg = copy.deepcopy(cfg)
    cfg.use_heuristics = True
    seed_everything(cfg.seed)
    splits = build_link_splits(cfg)
    return HeuristicExperiment(cfg, splits, FeatureStore(cfg, splits))


def fit_heuristic(experiment: HeuristicExperiment, classifier: str | None = None) -> HeuristicFit:
    """Search one classifier on validation MRR and evaluate the winner on validation.

    Test data isn't read.

    Args:
        experiment: From :func:`prepare_heuristic`.
        classifier: ``"rf"``, ``"xgb"`` or ``"mlp"``; ``cfg.model.classifier`` if omitted.
    """
    cfg = experiment.cfg
    result = classical.search(
        classifier or cfg.model.classifier,
        cfg.model,
        experiment.training,
        experiment.validation,
        experiment.store.link_feature_names,
        cfg.seed,
    )
    scorer = classical.ClassicalScorer(result.estimator, experiment.store)
    val_rows = evaluate(scorer, "val", experiment.splits, cfg.eval)
    return HeuristicFit(new_run_id(HEURISTIC, True), result, scorer, val_rows, rows=[])


def importances(experiment: HeuristicExperiment, fit: HeuristicFit) -> Any:
    """Return :func:`fblp.models.classical.importance_table` with the configured settings."""
    settings = experiment.cfg.model.permutation
    return classical.importance_table(
        fit.search,
        experiment.validation,
        n_repeats=settings.n_repeats,
        max_rows=settings.max_rows,
        seed=experiment.cfg.seed,
    )


def report_heuristic(
    experiment: HeuristicExperiment, fit: HeuristicFit, *, group: str | None = None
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
    if fit.rows:
        logger.warning("Run %s is already recorded; not evaluating test again", fit.run_id)
        return fit.rows
    cfg = copy.deepcopy(experiment.cfg)
    cfg.model.classifier = fit.classifier

    test_rows = evaluate(fit.scorer, "test", experiment.splits, cfg.eval)
    run = init_run(cfg, tags=[fit.classifier], group=group)
    try:
        context = run_context(
            cfg,
            model=HEURISTIC,
            classifier=fit.classifier,
            use_node_features=False,
            data_key=experiment.splits.meta["data_key"],
            features_key=experiment.store.features_key,
            run_id=fit.run_id,
            wandb_url=run_url(run),
        )
        rows = add_context([*fit.val_rows, *test_rows], context)
        path = append_results(rows, cfg.eval.results_file)
        fit.rows = rows
        logger.info("Appended %d result rows of %s to %s", len(rows), fit.run_id, path)
        log_table(run, "search", fit.search.table())
        log_results(run, rows)
        if cfg.model.save_model:
            folder = Path(cfg.paths.artifacts) / fit.run_id
            classical.save_model(folder, fit.search)
            OmegaConf.save(cfg, folder / "config.yaml", resolve=True)
            logger.info("Saved the model to %s", folder)
    finally:
        run.finish()
    return rows


def run(cfg: DictConfig) -> dict[str, Any]:
    """Train and evaluate the configured model.

    Args:
        cfg: A composed config with absolute paths.

    Returns:
        ``run_id``, ``classifier``, the selected ``params``, the result ``rows`` and the
        ``results_file`` they were appended to.

    Raises:
        NotImplementedError: For models that don't exist yet (spec 06).
    """
    if cfg.model.name != HEURISTIC:
        raise NotImplementedError(
            f"model={cfg.model.name} isn't implemented yet (spec 06); use model={HEURISTIC}"
        )
    experiment = prepare_heuristic(cfg)
    fit = fit_heuristic(experiment)
    rows = report_heuristic(experiment, fit, group="cli")
    return {
        "run_id": fit.run_id,
        "classifier": fit.classifier,
        "params": fit.search.best.params,
        "rows": rows,
        "results_file": experiment.cfg.eval.results_file,
    }


@hydra.main(version_base="1.3", config_path=str(find_repo_root() / "configs"), config_name="config")
def main(cfg: DictConfig) -> None:
    """Entry point of ``python -m fblp.train``; supports Hydra's ``-m`` sweeps."""
    outcome = run(resolve_paths(cfg))
    print(f"Run {outcome['run_id']} ({outcome['classifier']}): {outcome['params']}")
    for protocol in ("binary", "ranking"):
        if any(row["protocol"] == protocol for row in outcome["rows"]):
            print(f"\n{protocol}")
            print(metric_table(outcome["rows"], protocol).to_string())
    print(f"\nResults appended to {outcome['results_file']}")


if __name__ == "__main__":
    main()
