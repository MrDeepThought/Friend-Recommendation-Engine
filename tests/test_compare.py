"""Spec 06: the comparison tables, model selection, latency, seeds and the new plots."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fblp.config import find_repo_root, load_cfg, seed_overrides
from fblp.data.build import data_cache_key
from fblp.eval import compare, plots
from fblp.eval.protocols import BINARY_BUCKETS
from fblp.eval.results import COLUMNS
from fblp.utils.logging import shorten_paths


def run_rows(
    run_id: str,
    model: str,
    *,
    classifier: str = "mlp_head",
    heuristics: bool = False,
    seed: int = 42,
    mrr: float = 0.5,
    mixed: float = 0.7,
    cold: float = 0.5,
    hour: int = 1,
    data_key: str = "abc",
) -> list[dict]:
    """Result rows of one run, with only the values a test cares about."""
    rows = []
    for split in ("val", "test"):
        shift = 0.0 if split == "val" else -0.1
        values = [("ranking", "all", m, mrr + shift, 100) for m in ("mrr", "hits@1", "hits@10")]
        for bucket in BINARY_BUCKETS:
            auc = {"mixed": mixed, "cold": cold, "warm": 0.9}.get(bucket, 0.8)
            values += [
                ("binary", bucket, m, auc + shift, 40) for m in ("roc_auc", "avg_precision", "f1")
            ]
        for protocol, bucket, metric, value, n in values:
            rows.append(
                {
                    "run_id": run_id,
                    "timestamp": f"2026-11-27T{hour:02d}:00:00+05:30",
                    "git_sha": "x",
                    "git_dirty": False,
                    "dataset": "fb_sample",
                    "data_key": data_key,
                    "features_key": "f",
                    "model": model,
                    "classifier": classifier,
                    "use_heuristics": heuristics,
                    "use_node_features": model.startswith("g"),
                    "split": split,
                    "protocol": protocol,
                    "bucket": bucket,
                    "metric": metric,
                    "value": value,
                    "n": n,
                    "seed": seed,
                    "wandb_url": "",
                }
            )
    return rows


def results(*runs: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([row for run in runs for row in run], columns=list(COLUMNS))


@pytest.fixture
def table() -> pd.DataFrame:
    return results(
        run_rows("old", "graphsage", mrr=0.9, hour=1),
        run_rows("sage", "graphsage", mrr=0.40, mixed=0.70, hour=2),
        run_rows("sage-h", "graphsage", heuristics=True, mrr=0.60, mixed=0.75),
        run_rows("gat-h", "gatv2", heuristics=True, mrr=0.598, mixed=0.80),
        run_rows("n2v", "node2vec", classifier="rf", mrr=0.30, mixed=0.55, cold=np.nan),
    )


def test_latest_run_of_each_configuration(table):
    kept = compare.latest_runs(table)

    assert set(kept["run_id"]) == {"sage", "sage-h", "gat-h", "n2v"}


def test_comparison_table(table):
    wide = compare.comparison_table(table)

    assert wide.index.names == ["model", "classifier"]
    assert wide.loc[("graphsage", "mlp_head"), ("mrr", False)] == pytest.approx(0.3)
    assert wide.loc[("graphsage", "mlp_head"), ("mrr", True)] == pytest.approx(0.5)
    assert wide.loc[("node2vec", "rf"), ("roc_auc", False)] == pytest.approx(0.7)
    assert np.isnan(wide.loc[("node2vec", "rf"), ("mrr", True)])
    assert wide.loc[("graphsage", "mlp_head"), ("n_queries", True)] == 100
    assert wide.loc[("graphsage", "mlp_head"), ("n_pairs", True)] == 40
    assert compare.comparison_table(table, split="val").loc[
        ("graphsage", "mlp_head"), ("mrr", True)
    ] == pytest.approx(0.6)


def test_bucket_and_degradation_tables(table):
    mixed = compare.bucket_table(table, "mixed")
    drop = compare.degradation_table(table)

    assert mixed.columns[:2].tolist() == ["n", "roc_auc"] and "mrr" not in mixed.columns
    assert mixed.loc[("gatv2", "mlp_head", True), "roc_auc"] == pytest.approx(0.7)
    row = drop.loc[("gatv2", "mlp_head", True)]
    assert row["drop_mixed"] == pytest.approx(0.1) and row["n_mixed"] == 40
    assert "drop_warm" not in drop.columns and not any("mrr" in c for c in drop.columns)
    with pytest.raises(ValueError, match="Unknown bucket"):
        compare.bucket_table(table, "hot")


def test_tables_refuse_mixed_data(table):
    other = pd.concat([table, results(run_rows("s", "gatv2", seed=43))])
    with pytest.raises(ValueError, match="several data splits or seeds"):
        compare.comparison_table(other)
    assert len(compare.comparison_table(compare.filter_results(other, seed=42))) == 3
    with pytest.raises(ValueError, match="no result rows"):
        compare.comparison_table(compare.filter_results(table, dataset="fb_full"))


def test_selection_breaks_near_ties_on_validation(table):
    chosen = compare.selection_table(table, mrr_tolerance=0.005)

    assert chosen["run_id"].tolist() == ["gat-h", "sage-h", "sage", "n2v"]
    assert chosen["selected"].tolist() == [True, False, False, False]
    assert chosen["tied"].tolist() == [True, True, False, False]
    assert chosen.loc[0, "val_mixed_auc"] == pytest.approx(0.8) and chosen.loc[0, "n_mixed"] == 40
    # Without a tolerance the highest validation MRR wins.
    assert compare.selection_table(table, mrr_tolerance=0).loc[0, "run_id"] == "sage-h"
    # Test results can't influence the choice.
    poisoned = table.copy()
    poisoned.loc[(poisoned["split"] == "test") & (poisoned["run_id"] == "n2v"), "value"] = 1.0
    pd.testing.assert_frame_equal(compare.selection_table(poisoned), chosen)
    with pytest.raises(ValueError, match="negative"):
        compare.selection_table(table, mrr_tolerance=-1)


def test_selection_uses_latency_last():
    table = results(
        run_rows("slow", "graphsage", mrr=0.5, cold=np.nan),
        run_rows("fast", "gatv2", mrr=0.5, cold=np.nan),
    )
    chosen = compare.selection_table(table, latency_ms={"slow": 9.0, "fast": 1.0})

    assert chosen["run_id"].tolist() == ["fast", "slow"]
    assert chosen["latency_ms"].tolist() == [1.0, 9.0]


def test_seed_summary():
    table = results(
        run_rows("a", "gatv2", seed=42, mrr=0.5),
        run_rows("b", "gatv2", seed=43, mrr=0.6),
        run_rows("c", "gatv2", seed=44, mrr=0.7),
        run_rows("d", "graphsage", seed=42),
    )
    model = ("gatv2", "mlp_head", False)
    summary = compare.seed_summary(table, [model], seeds=[42, 43, 44])
    mrr = summary.loc[(*model, "val", "mrr")]

    assert mrr["mean"] == pytest.approx(0.6) and mrr["std"] == pytest.approx(0.1)
    assert mrr["n_seeds"] == 3 and mrr["n"] == 100
    assert set(summary.index.get_level_values("metric")) == {"mrr", "hits@10", "roc_auc"}
    with pytest.raises(ValueError, match=r"seeds \[43\]"):
        compare.seed_summary(table, [("graphsage", "mlp_head", False)], seeds=[42, 43])
    mixed = pd.concat([table, results(run_rows("e", "gatv2", seed=45, data_key="zzz"))])
    with pytest.raises(ValueError, match="one data split"):
        compare.seed_summary(mixed, [model], seeds=[42, 45])


def test_seed_overrides_keep_the_data():
    base = load_cfg(["data=fb_sample"])
    rerun = load_cfg(["data=fb_sample", *seed_overrides(43, data_seed=42)])

    assert rerun.seed == 43 and rerun.eval.ci.seed == 43
    assert data_cache_key(rerun.data) == data_cache_key(base.data)
    assert data_cache_key(load_cfg(["data=fb_sample", "seed=43"]).data) != data_cache_key(base.data)


def test_scoring_latency():
    class Scorer:
        def __init__(self):
            self.calls = []

        def query_scorer(self, split, pairs, setname):
            self.asked = (split, setname)
            return self.calls.append

    class Splits:
        ranking = {"val": pd.DataFrame({"query_id": [0, 0, 1, 1, 2, 2], "src": 0, "cand": 1})}

    scorer = Scorer()
    value = compare.scoring_latency(scorer, Splits(), n_queries=2)

    assert value >= 0 and scorer.asked == ("val", "val_rank")
    assert [rows.tolist() for rows in scorer.calls] == [[0, 1], [0, 1], [2, 3]]  # warm-up first
    with pytest.raises(ValueError, match="latency_queries"):
        compare.scoring_latency(scorer, Splits(), n_queries=0)


def test_training_curves_and_histograms():
    history = pd.DataFrame(
        {"epoch": [1, 2, 3], "train/loss": [0.7, 0.5, 0.4], "val/ranking/mrr": [0.1, 0.3, 0.2]}
    )
    curves = plots.plot_training_curves({"graphsage": history, "gatv2": history})
    values = pd.DataFrame(np.random.default_rng(0).normal(size=(100, 4)), columns=list("abcd"))
    histograms = plots.plot_feature_histograms(values, ["a", "b", "c", "d"])

    assert len(curves.axes) == 2 and len(curves.axes[0].lines) == 2
    best = curves.axes[1].lines[1]
    assert best.get_xdata().tolist() == [2] and best.get_ydata().tolist() == [0.3]
    assert sum(ax.axison for ax in histograms.axes) == 4
    with pytest.raises(ValueError, match="histories"):
        plots.plot_training_curves({})
    with pytest.raises(ValueError, match="column"):
        plots.plot_feature_histograms(values, [])


def test_progress_messages_hide_local_folders():
    root = str(find_repo_root())

    assert shorten_paths(f"Saved to {root}/artifacts/run") == "Saved to artifacts/run"
    assert shorten_paths(root) == "."
    assert shorten_paths(f"{Path.home()}/elsewhere/x") == "~/elsewhere/x"
    assert shorten_paths("no folders here") == "no folders here"
