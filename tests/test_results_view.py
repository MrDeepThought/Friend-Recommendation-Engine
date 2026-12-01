"""The benchmark tables of the demo (spec 09)."""

import numpy as np
import pandas as pd
import pytest

from fblp.demo import results_view as view
from fblp.eval.results import load_results, pivot_results


@pytest.fixture
def folder(repo_root):
    return repo_root / "results"


@pytest.mark.parametrize(
    ("protocol", "metric", "bucket"),
    [("ranking", "mrr", "all"), ("ranking", "hits@10", "all"), ("binary", "roc_auc", "cold")],
)
def test_tables_equal_pivot_results(folder, protocol, metric, bucket):
    results = view.facebook_results(folder)
    if protocol == "ranking":
        shown = view.ranking_table(results, metric)
    else:
        shown = view.binary_table(results, metric, bucket)
    pivot = pivot_results(protocol, metric, bucket, path=folder / view.FB_RESULTS)
    pivot = pivot[pivot.index.get_level_values("dataset") == view.DATASET]
    assert len(shown) == len(pivot) > 0
    for heuristics, name in ((False, "without heuristics"), (True, "with heuristics")):
        np.testing.assert_array_equal(
            shown[name].to_numpy(dtype=float), pivot[("value", heuristics)].to_numpy(dtype=float)
        )
    assert list(shown.columns[:3]) == ["model", "classifier", "seed"]


def test_retrieval_table_holds_the_recorded_values(folder):
    results = view.facebook_results(folder)
    rows = results[(results["protocol"] == "retrieval") & (results["split"] == "test")]
    run_id = rows["run_id"].iloc[-1]
    rows = rows[rows["run_id"] == run_id].drop_duplicates(["bucket", "metric"], keep="last")
    table = view.retrieval_table(results, run_id, "always").set_index("metric")
    for row in rows.itertuples(index=False):
        assert table.loc[row.metric, row.bucket] == row.value
        assert table.loc[row.metric, f"n {row.bucket}"] == row.n
    assert view.retrieval_table(results, "no-such-run").empty


def test_retrieval_table_keeps_the_policies_apart(folder):
    results = view.facebook_results(folder)
    old = results[(results["protocol"] == "retrieval") & (results["split"] == "test")].head(1)
    new = old.assign(protocol="retrieval_fill", value=old["value"] + 0.5)
    both = pd.concat([old, new])
    run_id, metric, bucket = old.iloc[0][["run_id", "metric", "bucket"]]
    for policy, rows in (("always", old), ("fill", new)):
        table = view.retrieval_table(both, run_id, policy).set_index("metric")
        assert table.loc[metric, bucket] == rows["value"].iloc[0]


def test_popular_policy_of_a_manifest():
    assert view.popular_policy({"serve": {"cand": {"popular_policy": "fill"}}}) == "fill"
    assert view.popular_policy({"serve": {"cand": {}}}) == "always"  # older bundles
    assert view.popular_policy({}) == "always"


def test_missing_files(tmp_path):
    assert view.facebook_results(tmp_path).empty
    assert view.ranking_table(view.facebook_results(tmp_path), "mrr").empty
    assert view.ogb_table(tmp_path).empty
    assert view.figures(tmp_path) == []


def test_ogb_table(tmp_path, folder):
    rows = load_results(folder / view.FB_RESULTS).head(2).copy()
    rows["protocol"], rows["metric"] = "ogb_official", "hits@50"
    rows["split"], rows["dataset"] = ["val", "test"], "ogb_collab"
    pd.DataFrame(rows).to_csv(tmp_path / view.OGB_RESULTS, index=False)
    table = view.ogb_table(tmp_path)
    assert len(table) == 1
    assert table.loc[0, "test_hits@50"] == rows["value"].iloc[1]


def test_results_dir(monkeypatch, tmp_path, folder):
    monkeypatch.delenv("FBLP_RESULTS_DIR", raising=False)
    assert view.results_dir() == folder
    monkeypatch.setenv("FBLP_RESULTS_DIR", str(tmp_path))
    assert view.results_dir() == tmp_path


def test_figure_captions(tmp_path):
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "02_gnn_test_mrr.png").write_bytes(b"")
    assert view.figures(tmp_path)[0][1] == "gnn test mrr"
