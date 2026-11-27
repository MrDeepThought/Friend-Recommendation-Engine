"""The old pipeline's test results, read from its archived notebook (spec 05, 3.3).

The numbers are parsed from the recorded cell outputs of ``Experiments/FB_Models.ipynb``,
so none is typed in by hand. They aren't comparable with the new results: the old split
leaked edges into the features and used easier negatives.
"""

import json
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

# Names in the old notebook's output -> classifier keys. LightGBM isn't rebuilt.
LEGACY_MODELS = {"RandomForest": "rf", "XGBoost": "xgb", "MLP": "mlp"}
COMPARISON_BUCKETS = ("all", "warm", "mixed", "cold")
_NUMBER = r"[0-9]*\.?[0-9]+"
_OVERALL = re.compile(rf"\[(\w+)\] overall test f1 = ({_NUMBER})")
_BUCKET = re.compile(
    rf"\[(\w+)\] \[(warm|mixed|cold)\] n=(\d+)\s+f1=({_NUMBER})(?:\s+auc=({_NUMBER}))?"
)


def _printed_text(notebook: Path) -> str:
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    return "".join(
        "".join(output.get("text", "")) for cell in cells for output in cell.get("outputs", [])
    )


def load_legacy_results(notebook: str | Path) -> pd.DataFrame:
    """Parse the per-bucket test results the old modelling notebook printed.

    Args:
        notebook: Path of the archived notebook, ``cfg.model.legacy_results``.

    Returns:
        ``classifier, bucket, n, f1, auc``, one row per classifier and bucket. The ``all``
        row's ``n`` is the sum of its buckets and its ``auc`` is NaN (not printed).

    Raises:
        ValueError: If the notebook doesn't hold the results of every classifier.
    """
    text = _printed_text(Path(notebook))
    rows = []
    for name, bucket, n, f1, auc in _BUCKET.findall(text):
        if name in LEGACY_MODELS:
            auc_value = float(auc) if auc else np.nan
            rows.append((LEGACY_MODELS[name], bucket, int(n), float(f1), auc_value))
    for name, f1 in _OVERALL.findall(text):
        if name in LEGACY_MODELS:
            key = LEGACY_MODELS[name]
            total = sum(row[2] for row in rows if row[0] == key)
            rows.append((key, "all", total, float(f1), np.nan))
    table = pd.DataFrame(rows, columns=["classifier", "bucket", "n", "f1", "auc"])
    expected = len(LEGACY_MODELS) * len(COMPARISON_BUCKETS)
    if len(table) != expected or table.duplicated(["classifier", "bucket"]).any():
        raise ValueError(f"{notebook} doesn't hold one result per classifier and bucket")
    return table


def legacy_comparison(
    results: pd.DataFrame, legacy: pd.DataFrame, run_ids: Iterable[str]
) -> pd.DataFrame:
    """Set new test results next to the old pipeline's, per classifier and bucket.

    Args:
        results: The results CSV, from :func:`fblp.eval.results.load_results`.
        legacy: From :func:`load_legacy_results`.
        run_ids: The new runs to show, at most one per classifier.

    Returns:
        Indexed by ``(classifier, bucket)``: ``legacy_f1``, ``legacy_auc``, ``legacy_n``,
        then ``f1``, ``roc_auc`` and ``n`` of the new binary test results.

    Raises:
        ValueError: If the runs have no binary test rows, or two share a classifier.
    """
    new = results[
        results["run_id"].isin(set(run_ids))
        & (results["split"] == "test")
        & (results["protocol"] == "binary")
        & results["bucket"].isin(COMPARISON_BUCKETS)
        & results["metric"].isin(["f1", "roc_auc"])
    ]
    if new.empty:
        raise ValueError("The chosen runs have no binary test results")
    if (new.groupby("classifier")["run_id"].nunique() > 1).any():
        raise ValueError("Give at most one run per classifier")
    keys = ["classifier", "bucket"]
    values = new.pivot(index=keys, columns="metric", values="value")
    values["n"] = new.groupby(keys)["n"].first()
    old = legacy.set_index(keys).rename(
        columns={"f1": "legacy_f1", "auc": "legacy_auc", "n": "legacy_n"}
    )
    table = old.join(values, how="inner")
    order = pd.MultiIndex.from_tuples(
        [
            (classifier, bucket)
            for classifier in LEGACY_MODELS.values()
            for bucket in COMPARISON_BUCKETS
            if (classifier, bucket) in table.index
        ],
        names=keys,
    )
    table = table.reindex(order)[["legacy_f1", "legacy_auc", "legacy_n", "f1", "roc_auc", "n"]]
    table.columns.name = None
    return table.astype({"legacy_n": int, "n": int})
