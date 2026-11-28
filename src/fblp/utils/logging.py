"""The Weights & Biases wrapper (spec 04, section 3.5).

Logging never stops a run: without a login, or if W&B fails, it falls back to ``disabled``
with a warning. Results are kept in the CSV either way.

Local folder paths hold the user name, so the logged config only has shortened ones, and
unless ``logger.wandb.share_machine_info`` is set, W&B doesn't record the machine name,
local paths, git remote or console output.
"""

import logging
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import wandb
from omegaconf import DictConfig, OmegaConf

from fblp.config import find_repo_root

logger = logging.getLogger(__name__)

MODES = ("online", "offline", "disabled")
# W&B settings that stop it recording details of the machine.
_PRIVATE_SETTINGS = {
    "host": "hidden",  # otherwise the machine's name, which often holds the owner's
    "x_disable_meta": True,  # program and Python paths, working folder
    "x_disable_machine_info": True,
    "disable_git": True,  # the results rows already hold the commit
    "disable_code": True,
    "save_code": False,
    "console": "off",  # printed warnings contain full paths
}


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


def shorten_paths(text: str, *roots: str) -> str:
    """Return ``text`` with local folders shortened.

    The project folder (and any other of ``roots``) becomes relative, ``"."`` on its own, and
    the home folder becomes ``~``.
    """
    # Longest first, in case one project folder lies inside another.
    folders = sorted({str(find_repo_root()), *roots}, key=len, reverse=True)
    prefixes = [(root, ".", "") for root in folders] + [(str(Path.home()), "~", "~" + os.sep)]
    for folder, alone, inside in prefixes:
        if len(folder) > 1:  # never rewrite the filesystem root
            text = alone if text == folder else text.replace(folder + os.sep, inside)
    return text


def shareable_config(cfg: DictConfig) -> dict[str, Any]:
    """Return the resolved config without local folder paths.

    Paths inside the project become relative to it (the project folder itself becomes
    ``"."``), and the home folder becomes ``~``.
    """

    def shorten(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: shorten(item) for key, item in value.items()}
        if isinstance(value, list):
            return [shorten(item) for item in value]
        if isinstance(value, str):
            return shorten_paths(value, str(cfg.paths.root))
        return value

    return shorten(OmegaConf.to_container(cfg, resolve=True))


def init_run(
    cfg: DictConfig,
    tags: Sequence[str] | None = None,
    *,
    group: str | None = None,
    model: str | None = None,
) -> Any:
    """Start a W&B run for a composed config.

    Args:
        cfg: The config, logged in full with shortened paths. ``cfg.logger.wandb`` sets
            mode, project, entity and ``share_machine_info``.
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
        "config": shareable_config(cfg),
        "group": group,
        "tags": list(dict.fromkeys(tag for tag in [*automatic, *(tags or [])] if tag)),
        "dir": cfg.paths.root,
        "reinit": "finish_previous",
    }
    if not settings.share_machine_info:
        options["settings"] = wandb.Settings(**_PRIVATE_SETTINGS)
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


class _ShortPaths(logging.Formatter):
    """Keep local folders, which hold the user name, out of saved notebook outputs."""

    def format(self, record: logging.LogRecord) -> str:
        return shorten_paths(super().format(record))


def show_progress(level: int = logging.INFO) -> None:
    """Print the progress messages of ``fblp`` in a notebook, e.g. one line per trial.

    Local paths in the messages are shortened (see :func:`shorten_paths`).
    """
    package = logging.getLogger("fblp")
    package.setLevel(level)
    if not any(getattr(h, "_fblp_progress", False) for h in package.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_ShortPaths("%(asctime)s %(message)s", "%H:%M:%S"))
        handler._fblp_progress = True
        package.addHandler(handler)
        package.propagate = False  # otherwise a root handler prints every line twice


def log_table(run: Any, name: str, table: pd.DataFrame) -> None:
    """Add a table to a run. Columns that aren't numbers or booleans are logged as text."""
    try:
        text = table.select_dtypes(exclude=["number", "bool"]).columns
        run.log({name: wandb.Table(dataframe=table.astype({c: str for c in text}))})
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
