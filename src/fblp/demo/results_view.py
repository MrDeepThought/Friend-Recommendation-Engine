"""The benchmark tables of the demo, built from the results CSVs.

Every number shown comes from a CSV: nothing is typed by hand or averaged here. Only the
latest run of each configuration counts (:func:`fblp.eval.results.pivot_results`).
"""

import os
from pathlib import Path

import pandas as pd

from fblp.eval.compare import official_table
from fblp.eval.results import load_results, pivot_results, retrieval_protocol

FB_RESULTS = "fb_results.csv"
OGB_RESULTS = "ogb_collab_results.csv"
DATASET = "fb_sample"
RANKING_METRICS = {"mrr": "MRR", "hits@1": "Hits@1", "hits@10": "Hits@10"}
BINARY_METRICS = {"roc_auc": "ROC-AUC", "f1": "F1"}
BINARY_BUCKETS = ("all", "warm", "mixed", "cold")
_REPOSITORY = Path(__file__).resolve().parents[3]


def results_dir() -> Path:
    """Return ``FBLP_RESULTS_DIR``, or the repository's ``results/``."""
    chosen = os.environ.get("FBLP_RESULTS_DIR", "").strip()
    return Path(chosen) if chosen else _REPOSITORY / "results"


def facebook_results(folder: str | Path, dataset: str = DATASET) -> pd.DataFrame:
    """Return the Facebook result rows of one dataset (empty if there is no file)."""
    results = load_results(Path(folder) / FB_RESULTS)
    return results[results["dataset"] == dataset]


def flatten(table: pd.DataFrame) -> pd.DataFrame:
    """Lay out a table of :func:`fblp.eval.results.pivot_results` for display.

    One row per model, classifier, seed and data split; the columns say whether the run
    used link heuristics. Columns that are the same in every row are left out.
    """
    if table.empty:
        return pd.DataFrame()
    flat = table.copy()
    names = {"value": "", "n": "n ", "ci_low": "95% CI low ", "ci_high": "95% CI high "}
    flat.columns = [
        f"{names[kind]}{'with' if heuristics else 'without'} heuristics"
        for kind, heuristics in flat.columns
    ]
    flat = flat.dropna(axis=1, how="all").reset_index()
    constant = [
        name
        for name in ("dataset", "data_key", "features_key")
        if name in flat.columns and flat[name].nunique() <= 1
    ]
    # Whether a model reads node features follows from the model itself.
    flat = flat.drop(columns=[*constant, "use_node_features"], errors="ignore")
    for name in flat.columns:
        if name.startswith("n "):
            flat[name] = flat[name].astype("Int64")
    first = [name for name in ("model", "classifier", "seed") if name in flat.columns]
    return flat[[*first, *(name for name in flat.columns if name not in first)]]


def ranking_table(results: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Return one test ranking metric of every configuration."""
    return flatten(pivot_results("ranking", metric, results=results))


def binary_table(results: pd.DataFrame, metric: str, bucket: str = "all") -> pd.DataFrame:
    """Return one test binary metric of every configuration, on one cold-start bucket."""
    return flatten(pivot_results("binary", metric, bucket, results=results))


def popular_policy(manifest: dict) -> str:
    """Return a bundle's popularity policy; a manifest without one means ``always``."""
    return manifest.get("serve", {}).get("cand", {}).get("popular_policy", "always")


def retrieval_table(results: pd.DataFrame, run_id: str, policy: str = "always") -> pd.DataFrame:
    """Return the test retrieval metrics of one run: a row per metric, a column per slice.

    Only rows measured under the popularity ``policy`` count. Empty if the run has none.
    The latest row of each slice and metric counts.
    """
    rows = results[
        (results["run_id"] == run_id)
        & (results["protocol"] == retrieval_protocol(policy))
        & (results["split"] == "test")
    ]
    if rows.empty:
        return pd.DataFrame()
    order = pd.to_datetime(rows["timestamp"], utc=True).argsort(kind="stable")
    rows = rows.iloc[order].drop_duplicates(["bucket", "metric"], keep="last")
    metrics = list(dict.fromkeys(rows["metric"]))
    slices = [name for name in ("all", "warm", "lowdeg") if name in set(rows["bucket"])]
    values = rows.pivot(index="metric", columns="bucket", values="value")
    counts = rows.pivot(index="metric", columns="bucket", values="n")
    table = pd.DataFrame(index=pd.Index(metrics, name="metric"))
    for name in slices:
        table[name] = values.loc[metrics, name]
        table[f"n {name}"] = counts.loc[metrics, name].astype("Int64")
    return table.reset_index()


def ogb_table(folder: str | Path) -> pd.DataFrame:
    """Return the official ogbl-collab results, or an empty table if none are recorded."""
    results = load_results(Path(folder) / OGB_RESULTS)
    if results.empty or not (results["protocol"] == "ogb_official").any():
        return pd.DataFrame()
    return official_table(results).reset_index()


def figures(folder: str | Path) -> list[tuple[Path, str]]:
    """Return the saved figures with a caption made from each file name."""
    found = []
    for path in sorted((Path(folder) / "figures").glob("*.png")):
        words = path.stem.split("_")
        if words and words[0].isdigit():
            words = words[1:]
        found.append((path, " ".join(words)))
    return found
