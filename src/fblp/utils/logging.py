"""The Weights & Biases wrapper (spec 04, section 3.5).

Logging never stops a run: without a login, or if W&B fails, it falls back to ``disabled``
with a warning. Results are kept in the CSV either way.
"""

import logging
import os
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
import wandb
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)

MODES = ("online", "offline", "disabled")


def _logged_in() -> bool:
    """Tell whether W&B credentials exist, without prompting or using the network."""
    try:
        return bool(wandb.login(prompt=False, verify=False))
    except Exception as error:
        logger.warning("W&B login check failed: %s", error)
        return False


def resolve_mode(mode: str) -> str:
    """Return the W&B mode to use.

    ``WANDB_MODE=offline`` or ``disabled`` in the environment takes precedence. ``online``
    becomes ``disabled`` if there is no login.

    Raises:
        ValueError: If the mode is unknown.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown logger.wandb.mode {mode!r}; use one of {MODES}")
    environment = os.environ.get("WANDB_MODE")
    if mode != "disabled" and environment in ("offline", "disabled"):
        return environment
    if mode == "online" and not _logged_in():
        logger.warning("Not logged in to W&B; logging is disabled for this run")
        return "disabled"
    return mode


def init_run(
    cfg: DictConfig,
    tags: Sequence[str] | None = None,
    *,
    group: str | None = None,
    model: str | None = None,
) -> Any:
    """Start a W&B run for a composed config.

    Args:
        cfg: The config, logged in full. ``cfg.logger.wandb`` sets mode, project and entity.
        tags: Tags added to ``[model, "H" if use_heuristics, dataset]``.
        group: Run group, normally the notebook name.
        model: Model name for the tags; ``cfg.model.name`` if omitted.

    Returns:
        A W&B run. In ``disabled`` mode its methods do nothing.

    Raises:
        ValueError: If the configured mode is unknown.
    """
    settings = cfg.logger.wandb
    mode = resolve_mode(settings.mode)
    automatic = [model or cfg.model.name, "H" if cfg.use_heuristics else None, cfg.data.name]
    options = {
        "project": settings.project,
        "entity": settings.entity,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "group": group,
        "tags": list(dict.fromkeys(tag for tag in [*automatic, *(tags or [])] if tag)),
        "dir": cfg.paths.root,
        "reinit": "finish_previous",
    }
    try:
        return wandb.init(mode=mode, **options)
    except Exception as error:
        logger.warning("W&B couldn't start (%s); logging is disabled for this run", error)
        return wandb.init(mode="disabled", **options)


def run_url(run: Any) -> str:
    """Return the web address of a run, or ``""`` if it has none (offline or disabled)."""
    if getattr(run, "disabled", False):
        return ""
    return getattr(run, "url", None) or ""


def log_epoch(run: Any, epoch: int, metrics: Mapping[str, float]) -> None:
    """Log the losses and validation metrics of one epoch."""
    try:
        run.log({"epoch": epoch, **metrics})
    except Exception as error:
        logger.warning("W&B logging failed: %s", error)


def summary_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Name result rows ``split/protocol/metric``, with the bucket before the metric.

    Overall rows have no bucket in the name, e.g. ``val/ranking/mrr`` (the config's
    ``eval.select_metric``) and ``test/binary/cold/roc_auc``.
    """
    named = {}
    for row in rows:
        bucket = [] if row["bucket"] == "all" else [row["bucket"]]
        name = "/".join([row["split"], row["protocol"], *bucket, row["metric"]])
        named[name] = row["value"]
    return named


def log_results(run: Any, rows: Sequence[Mapping[str, Any]]) -> None:
    """Add the summary metrics and a table of the result rows to a run."""
    try:
        run.summary.update(summary_metrics(rows))
        run.log({"results": wandb.Table(dataframe=pd.DataFrame(list(rows)))})
    except Exception as error:
        logger.warning("W&B logging failed: %s", error)
