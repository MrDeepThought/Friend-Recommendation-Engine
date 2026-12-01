"""The long-format results CSV: one row per metric, append-only (spec 04, section 3.4)."""

import csv
import io
import logging
import secrets
import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from omegaconf import DictConfig

from fblp.config import find_repo_root, load_cfg
from fblp.data.split import EVAL_SPLITS
from fblp.eval.protocols import BINARY_BUCKETS

logger = logging.getLogger(__name__)

COLUMNS = (
    "run_id",
    "timestamp",
    "git_sha",
    "git_dirty",
    "dataset",
    "data_key",
    "features_key",
    "model",
    "classifier",
    "use_heuristics",
    "use_node_features",
    "split",
    "protocol",
    "bucket",
    "metric",
    "value",
    "n",
    "seed",
    "wandb_url",
)
# Text columns. Without this a hex key such as "12e4567890" is read back as a number.
_TEXT_COLUMNS = (
    "run_id",
    "timestamp",
    "git_sha",
    "dataset",
    "data_key",
    "features_key",
    "model",
    "classifier",
    "split",
    "protocol",
    "bucket",
    "metric",
    "wandb_url",
)
# What tells two configurations apart. A rerun of the same one supersedes the earlier run.
_CONFIG_COLUMNS = [
    "dataset",
    "data_key",
    "seed",
    "model",
    "classifier",
    "use_node_features",
]


def retrieval_protocol(popular_policy: str = "always") -> str:
    """Name the ``protocol`` of retrieval rows measured under a popularity policy (spec 08).

    ``retrieval`` is ``always``, the policy of the first recorded rows; any other policy
    adds its name, e.g. ``retrieval_fill``.
    """
    return "retrieval" if popular_policy == "always" else f"retrieval_{popular_policy}"


def default_results_file() -> Path:
    """Return ``eval.results_file`` of the default config."""
    return Path(load_cfg().eval.results_file)


def new_run_id(model: str, use_heuristics: bool, now: datetime | None = None) -> str:
    """Return a run ID such as ``20261128-1432-gatv2-h-3f9c``."""
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M")
    heuristics = "-h" if use_heuristics else ""
    return f"{stamp}-{model}{heuristics}-{secrets.token_hex(2)}"


def git_info(root: Path | None = None) -> tuple[str, bool | None]:
    """Return the short commit SHA and whether the working tree has changes.

    Returns ``("", None)`` where git or a repository isn't available.
    """
    root = root or find_repo_root()

    def run(*args: str) -> str:
        done = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=30
        )
        return done.stdout.strip()

    try:
        return run("rev-parse", "--short", "HEAD"), bool(run("status", "--porcelain"))
    except (OSError, subprocess.SubprocessError) as error:
        logger.warning("Git state unavailable: %s", error)
        return "", None


def dataset_name(cfg: DictConfig) -> str:
    """Return the ``dataset`` column of a config's result rows.

    It is the data config's name, with each OGB variant named after it (spec 07, 3.2):
    ``+all`` (supervision on every training edge), ``+minyear<Y>``, ``+novalid`` (validation
    edges not used at test time) and ``+attrsonly`` (no structural node features). Variants
    therefore never supersede the main run in comparison tables.
    """
    name = cfg.data.name
    if cfg.data.get("dataset") != "ogb":
        return name
    settings = cfg.data.ogb
    if settings.train_supervision != "disjoint":
        name += f"+{settings.train_supervision}"
    if settings.min_year is not None:
        name += f"+minyear{settings.min_year}"
    if not settings.use_valid_as_input:
        name += "+novalid"
    if not cfg.node_features.get("structural", True):
        name += "+attrsonly"
    return name


def run_context(
    cfg: DictConfig,
    *,
    model: str,
    classifier: str,
    use_node_features: bool,
    data_key: str,
    features_key: str = "",
    run_id: str | None = None,
    wandb_url: str = "",
) -> dict[str, Any]:
    """Return the columns shared by every result row of one run.

    Args:
        cfg: The composed config; gives ``dataset``, ``use_heuristics`` and ``seed``.
        model: ``heuristic``, ``node2vec``, ``graphsage``, ``gatv2``, ...
        classifier: ``rf``, ``xgb``, ``mlp`` or ``mlp_head``.
        use_node_features: Whether the model sees node features.
        data_key: ``splits.meta["data_key"]``.
        features_key: ``FeatureStore.features_key``; empty if no features were used.
        run_id: Created from the model name if omitted.
        wandb_url: Link to the W&B run, if there is one.
    """
    sha, dirty = git_info()
    return {
        "run_id": run_id or new_run_id(model, cfg.use_heuristics),
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_sha": sha,
        "git_dirty": dirty,
        "dataset": dataset_name(cfg),
        "data_key": data_key,
        "features_key": features_key,
        "model": model,
        "classifier": classifier,
        "use_heuristics": bool(cfg.use_heuristics),
        "use_node_features": bool(use_node_features),
        "seed": int(cfg.seed),
        "wandb_url": wandb_url,
    }


def add_context(
    rows: Sequence[Mapping[str, Any]], context: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Join protocol rows with the run context, in column order."""
    joined = [{**context, **row} for row in rows]
    return [{name: row[name] for name in COLUMNS if name in row} for row in joined]


def _validate(rows: Sequence[Mapping[str, Any]]) -> None:
    for number, row in enumerate(rows):
        missing = [name for name in COLUMNS if name not in row]
        extra = [name for name in row if name not in COLUMNS]
        if missing or extra:
            raise ValueError(f"Result row {number}: missing {missing}, unexpected {extra}")
        if row["split"] not in EVAL_SPLITS:
            raise ValueError(f"Result row {number}: unknown split {row['split']!r}")
        if row["bucket"] not in BINARY_BUCKETS:
            raise ValueError(f"Result row {number}: unknown bucket {row['bucket']!r}")
        if row["protocol"] == "ranking" and row["bucket"] != "all":
            raise ValueError(f"Result row {number}: ranking metrics are reported overall only")


def append_results(rows: Sequence[Mapping[str, Any]], path: str | Path | None = None) -> Path:
    """Append result rows to the CSV, writing the header if the file is new.

    Existing rows are never changed.

    Args:
        rows: Dicts holding exactly the columns in ``COLUMNS``.
        path: The CSV file; ``eval.results_file`` of the default config if omitted.

    Returns:
        The file written.

    Raises:
        ValueError: On no rows, malformed rows, or a file with other columns.
    """
    if not rows:
        raise ValueError("There are no result rows to append")
    _validate(rows)
    path = Path(path) if path else default_results_file()
    new = not path.is_file() or path.stat().st_size == 0
    prefix = ""
    if not new:
        text = path.read_text()
        header = next(csv.reader(io.StringIO(text)))
        if tuple(header) != COLUMNS:
            raise ValueError(f"{path} has other columns than the results schema; not appending")
        if not text.endswith("\n"):
            prefix = "\n"
    table = pd.DataFrame(list(rows), columns=list(COLUMNS))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as file:
        file.write(prefix + table.to_csv(index=False, header=new, lineterminator="\n"))
    return path


def import_results(source: str | Path, path: str | Path) -> int:
    """Append the runs of another results file that ``path`` doesn't hold yet.

    For results made elsewhere, for example on Kaggle. Whole runs are added, told apart by
    ``run_id``; rows already in ``path`` are never changed.

    Args:
        source: The results CSV to take runs from.
        path: The results CSV to append to.

    Returns:
        The number of rows appended.

    Raises:
        FileNotFoundError: If there is no source file.
        ValueError: If a file has other columns than the results schema.
    """
    if not Path(source).is_file():
        raise FileNotFoundError(f"No results file at {source}")
    incoming = load_results(source)
    if tuple(incoming.columns) != COLUMNS:
        raise ValueError(f"{source} has other columns than the results schema")
    new = incoming[~incoming["run_id"].isin(load_results(path)["run_id"])]
    if new.empty:
        return 0
    append_results(new.to_dict("records"), path)
    return len(new)


def load_results(path: str | Path | None = None) -> pd.DataFrame:
    """Return the results CSV; an empty table with the same columns if there is none."""
    path = Path(path) if path else default_results_file()
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame(columns=list(COLUMNS))
    table = pd.read_csv(path, dtype={name: "string" for name in _TEXT_COLUMNS})
    table[list(_TEXT_COLUMNS)] = table[list(_TEXT_COLUMNS)].fillna("").astype(str)
    table["git_dirty"] = table["git_dirty"].astype("boolean")
    return table


def metric_table(rows: Sequence[Mapping[str, Any]], protocol: str) -> pd.DataFrame:
    """Lay out the result rows of one protocol with one column per metric, for display.

    Args:
        rows: Result rows, with or without run context, holding one run per classifier.
        protocol: ``"binary"`` or ``"ranking"``.

    Returns:
        Indexed by those of ``classifier``, ``split`` and ``bucket`` that the rows have, with
        ``n`` first. Metrics a bucket doesn't have are NaN.

    Raises:
        ValueError: If no row belongs to the protocol.
    """
    table = pd.DataFrame(list(rows))
    if table.empty or not (table["protocol"] == protocol).any():
        raise ValueError(f"There are no {protocol} result rows")
    table = table[table["protocol"] == protocol]
    keys = [name for name in ("classifier", "split", "bucket") if name in table.columns]
    wide = table.pivot(index=keys, columns="metric", values="value")
    wide = wide[list(dict.fromkeys(table["metric"]))]  # in the order they were computed
    wide.insert(0, "n", table.groupby(keys)["n"].max())
    wide.columns.name = None
    # Splits and buckets in their usual order rather than alphabetically.
    orders = {"split": EVAL_SPLITS, "bucket": BINARY_BUCKETS}
    positions = {name: {value: i for i, value in enumerate(v)} for name, v in orders.items()}
    return wide.sort_index(
        key=lambda level: level.map(positions[level.name]) if level.name in positions else level
    )


def pivot_results(
    protocol: str,
    metric: str,
    bucket: str = "all",
    *,
    split: str = "test",
    results: pd.DataFrame | None = None,
    path: str | Path | None = None,
) -> pd.DataFrame:
    """Compare configurations on one metric, without and with link heuristics.

    Only the latest run of each configuration counts. Nothing is averaged: every data split
    and seed keeps its own row. If that run saved a bootstrap interval for the metric, it
    is returned too.

    Args:
        protocol: ``"binary"`` or ``"ranking"``.
        metric: For example ``"mrr"`` or ``"roc_auc"``.
        bucket: ``"all"`` or a cold-start bucket (binary only).
        split: ``"val"`` or ``"test"``.
        results: A results table; read from ``path`` if omitted.
        path: The CSV file, as for :func:`load_results`.

    Returns:
        A table indexed by configuration, with columns ``value`` and ``n`` (and ``ci_low``
        and ``ci_high`` where there are intervals) for each value of ``use_heuristics``.
        Empty if no row matches.
    """
    table = load_results(path) if results is None else results
    table = table[
        (table["protocol"] == protocol) & (table["bucket"] == bucket) & (table["split"] == split)
    ]
    keys = [*_CONFIG_COLUMNS, "use_heuristics"]

    def latest(name: str) -> pd.DataFrame:
        found = table[table["metric"] == name]
        # Compare real times: text order breaks across time zones. Ties keep file order.
        order = pd.to_datetime(found["timestamp"], utc=True).argsort(kind="stable")
        return found.iloc[order].drop_duplicates(keys, keep="last")

    chosen = latest(metric)
    if chosen.empty:
        return pd.DataFrame()
    columns = ["value", "n"]
    for end in ("low", "high"):
        bounds = latest(f"{metric}_ci_{end}")
        # Only an interval from the same run: an older run's wouldn't belong to this value.
        bounds = bounds[[*keys, "run_id", "value"]].rename(columns={"value": f"ci_{end}"})
        chosen = chosen.merge(bounds, how="left", on=[*keys, "run_id"])
        if chosen[f"ci_{end}"].notna().any():
            columns.append(f"ci_{end}")
    return chosen.set_index(keys)[columns].unstack("use_heuristics").sort_index()
