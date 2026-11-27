"""Spec 04: metrics against hand-computed values, protocols, results CSV, W&B and plots."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from fblp.config import load_cfg
from fblp.data.buckets import binary_buckets
from fblp.data.split import LinkSplits
from fblp.eval import metrics, plots, protocols, results
from fblp.utils import logging as wb

NAN = float("nan")

# --- toy data ------------------------------------------------------------------------

# Three queries with 1 positive and 4 negatives: (candidate score, neg_type).
TOY_QUERIES = [
    [(0.8, "pos"), (0.95, "hard"), (0.6, "hard"), (0.4, "random"), (0.3, "random")],
    [(0.9, "pos"), (0.5, "random"), (0.4, "random"), (0.3, "random"), (0.2, "random")],
    [(0.5, "pos"), (0.7, "hard"), (0.5, "hard"), (0.5, "random"), (0.1, "random")],
]


class MockScorer:
    """Looks scores up by ``(split, setname, src, dst)`` and records the calls."""

    def __init__(self, scores: dict) -> None:
        self.scores = scores
        self.calls: list[tuple[str, str]] = []

    def score(self, split, pairs, setname):
        self.calls.append((split, setname))
        return np.array([self.scores[split, setname, s, d] for s, d in pairs.tolist()])


def toy_ranking() -> tuple[pd.DataFrame, dict]:
    rows, scores = [], {}
    for query, candidates in enumerate(TOY_QUERIES):
        for position, (score, neg_type) in enumerate(candidates):
            cand = 10 + position
            rows.append((query, query, cand, int(neg_type == "pos"), neg_type))
            scores[query, cand] = score
    table = pd.DataFrame(rows, columns=["query_id", "src", "cand", "label", "neg_type"])
    return table, scores


# (positive scores, negative scores). The best F1 threshold is 0.4 on val and 0.3 on test.
BINARY = {"val": ([0.9, 0.7, 0.4], [0.5, 0.2, 0.1]), "test": ([0.45, 0.3], [0.35, 0.05])}


@pytest.fixture
def toy():
    """Splits with val and test binary and ranking sets, and a scorer for them.

    Nodes 0-9 have degree 5, nodes 10-19 none. Test has warm positives and negatives, and
    its only cold pair is a negative.
    """
    degrees = np.r_[np.full(10, 5), np.zeros(10, dtype=int)]
    edges = {
        "val_pos": [[0, 1], [1, 2], [2, 10]],
        "val_neg": [[3, 4], [4, 11], [12, 13]],
        "test_pos": [[0, 5], [1, 14]],
        "test_neg": [[5, 6], [15, 16]],
    }
    tensors = {name: torch.tensor(pairs).T for name, pairs in edges.items()}
    empty = torch.empty((2, 0), dtype=torch.long)
    others = ("full", "train_mp", "train_pos", "train_neg_pool", "val_mp", "test_mp")
    splits = LinkSplits(num_nodes=20, **tensors, **dict.fromkeys(others, empty))
    ranking, ranking_scores = toy_ranking()
    scores = {}
    for split, (positive, negative) in BINARY.items():
        splits.buckets[f"{split}_binary"] = binary_buckets(
            splits.pos(split), splits.neg(split), degrees
        )
        pairs = edges[f"{split}_pos"] + edges[f"{split}_neg"]
        for (s, d), value in zip(pairs, positive + negative, strict=True):
            scores[split, f"{split}_binary", s, d] = value
        splits.ranking[split] = ranking
        for (s, d), value in ranking_scores.items():
            scores[split, f"{split}_rank", s, d] = value
    return splits, MockScorer(scores)


def values(rows: list[dict], bucket: str = "all") -> dict[str, float]:
    return {row["metric"]: row["value"] for row in rows if row["bucket"] == bucket}


# --- metrics -------------------------------------------------------------------------


def ranks_of(table, scores, negatives=None):
    score = np.array([scores[s, c] for s, c in zip(table["src"], table["cand"], strict=True)])
    return metrics.query_ranks(table["query_id"], score, table["label"], negatives)


def test_ranks_mrr_and_hits_match_hand_computed_values():
    table, scores = toy_ranking()
    ranks, n_negatives = ranks_of(table, scores)

    assert ranks.tolist() == [2, 1, 4]  # query 2: one higher and two tied negatives
    assert n_negatives.tolist() == [4, 4, 4]
    assert metrics.mrr(ranks) == pytest.approx((1 / 2 + 1 + 1 / 4) / 3)
    assert metrics.hits_at_k(ranks, 1) == pytest.approx(1 / 3)
    assert metrics.hits_at_k(ranks, 3) == pytest.approx(2 / 3)
    assert metrics.hits_at_k(ranks, 10) == 1.0


def test_ranks_do_not_depend_on_row_order():
    table, scores = toy_ranking()
    shuffled = table.sample(frac=1, random_state=0)

    assert ranks_of(shuffled, scores)[0].tolist() == [2, 1, 4]


def test_ties_are_pessimistic():
    labels = np.r_[1, np.zeros(99, dtype=int)]
    ranks, _ = metrics.query_ranks(np.zeros(100), np.ones(100), labels)

    assert ranks.tolist() == [100]  # a model that can't tell candidates apart ranks last


@pytest.mark.parametrize("bad", [NAN, np.inf])
def test_non_finite_scores_are_rejected(bad):
    with pytest.raises(ValueError, match="NaN or infinite"):
        metrics.query_ranks(np.zeros(2), np.array([bad, 0.0]), np.array([1, 0]))


@pytest.mark.parametrize("labels", [[0, 0], [1, 1]])
def test_a_query_needs_exactly_one_positive(labels):
    with pytest.raises(ValueError, match="exactly one positive"):
        metrics.query_ranks(np.zeros(2), np.array([0.1, 0.2]), np.array(labels))


@pytest.mark.parametrize("labels", [[1, 1, 1], [0, 0, 0], []])
def test_a_single_class_gives_nan_not_half(labels):
    scores = np.linspace(0, 1, len(labels))

    assert np.isnan(metrics.roc_auc(labels, scores))
    assert np.isnan(metrics.avg_precision(labels, scores))
    found = metrics.threshold_metrics(labels, scores, 0.5)
    assert np.isnan(found["f1"]) and np.isnan(found["precision"])
    assert np.isnan(found["recall"]) == (1 not in labels)


def test_best_f1_threshold():
    positive, negative = BINARY["val"]
    labels = np.r_[np.ones(3), np.zeros(3)]

    assert metrics.best_f1_threshold(labels, np.r_[positive, negative]) == 0.4


def test_best_f1_threshold_keeps_tied_scores_together():
    labels = np.array([1, 0, 0, 1])
    scores = np.array([0.5, 0.5, 0.5, 0.1])

    # Taking only the positive of the tied group isn't possible: F1 is 0.4 at 0.5.
    assert metrics.best_f1_threshold(labels, scores) == 0.1
    with pytest.raises(ValueError, match="without positives"):
        metrics.best_f1_threshold(np.zeros(2), np.zeros(2))


def test_threshold_metrics_without_predicted_positives():
    found = metrics.threshold_metrics([1, 0], np.array([0.1, 0.2]), 0.9)

    assert found["f1"] == 0 and found["recall"] == 0 and np.isnan(found["precision"])


def test_roc_auc_interval_matches_a_plain_bootstrap():
    rng = np.random.default_rng(0)
    labels = np.r_[np.ones(30, dtype=int), np.zeros(70, dtype=int)]
    scores = np.round(rng.random(100) + 0.4 * labels, 1)  # rounded, so there are ties
    low, high = metrics.roc_auc_interval(labels, scores, 4000, 0.95, seed=1)
    positive, negative = np.arange(30), np.arange(30, 100)
    plain = []
    for _ in range(4000):
        drawn = np.r_[rng.choice(positive, 30), rng.choice(negative, 70)]
        plain.append(metrics.roc_auc(labels[drawn], scores[drawn]))

    assert [low, high] == pytest.approx(np.quantile(plain, [0.025, 0.975]), abs=0.01)
    assert low < metrics.roc_auc(labels, scores) < high
    assert (low, high) == metrics.roc_auc_interval(labels, scores, 4000, 0.95, seed=1)


def test_mrr_interval():
    ranks = np.array([1, 2, 4, 10, 1, 3])
    low, high = metrics.mrr_interval(ranks, 2000, 0.95, seed=0)

    assert low < metrics.mrr(ranks) < high
    assert metrics.mrr_interval(np.ones(5), 100, 0.95, seed=0) == (1.0, 1.0)
    assert np.isnan(metrics.mrr_interval(ranks[:1], 100, 0.95, seed=0)).all()


@pytest.mark.parametrize("labels", [[1, 0, 0], [0, 0, 0]])
def test_roc_auc_interval_needs_two_of_each_class(labels):
    assert np.isnan(metrics.roc_auc_interval(labels, np.arange(3.0), 100, 0.95, seed=0)).all()


# --- protocols -----------------------------------------------------------------------


def test_ranking_protocol(toy):
    splits, scorer = toy
    rows = protocols.evaluate_ranking(scorer, "val", splits.ranking["val"])
    found = values(rows)

    assert found["mrr"] == pytest.approx(7 / 12)
    assert found["hits@3"] == pytest.approx(2 / 3)
    assert found["mrr_vs_hard"] == pytest.approx((1 / 2 + 1 / 3) / 2)
    assert found["mrr_vs_random"] == pytest.approx((1 + 1 + 1 / 2) / 3)
    n = {row["metric"]: row["n"] for row in rows}
    assert n["mrr"] == 3 and n["mrr_vs_hard"] == 2  # query 1 has no hard negative
    assert {(row["protocol"], row["bucket"]) for row in rows} == {("ranking", "all")}
    assert scorer.calls == [("val", "val_rank")]


def test_binary_protocol_per_bucket(toy):
    splits, scorer = toy
    rows = protocols.evaluate_binary(scorer, "test", splits, splits.buckets["test_binary"])

    assert {row["bucket"] for row in rows} == set(protocols.BINARY_BUCKETS)
    assert {row["protocol"] for row in rows} == {"binary"}
    assert values(rows)["roc_auc"] == pytest.approx(0.75)
    n = {row["bucket"]: row["n"] for row in rows}
    assert n == {"all": 4, "warm": 2, "mixed": 1, "cold": 1, "lowdeg": 2}
    for bucket in ("mixed", "cold"):  # one class each
        assert np.isnan(values(rows, bucket)["roc_auc"])
    assert values(rows, "warm")["roc_auc"] == 1.0


def test_intervals_only_below_the_size_limit(toy):
    splits, scorer = toy
    table = splits.buckets["val_binary"]
    small = protocols.evaluate_binary(
        scorer, "val", splits, table, ci=protocols.CIParams(below_n=6)
    )
    interval = {row["bucket"] for row in small if row["metric"] == "roc_auc_ci_low"}
    counts = {row["bucket"]: row["n"] for row in small}

    assert interval == {bucket for bucket, n in counts.items() if n < 6}
    assert "all" not in interval  # 6 pairs: not below the limit
    ranking = splits.ranking["val"]
    without = protocols.evaluate_ranking(scorer, "val", ranking, ci=protocols.CIParams(below_n=3))
    assert "mrr_ci_low" not in values(without)
    found = values(protocols.evaluate_ranking(scorer, "val", ranking))
    assert found["mrr_ci_low"] <= found["mrr"] <= found["mrr_ci_high"]


def test_test_threshold_is_selected_on_validation(toy):
    splits, scorer = toy
    rows = protocols.evaluate_binary(scorer, "test", splits, splits.buckets["test_binary"])
    found = values(rows)

    assert found["threshold"] == 0.4  # the test optimum would be 0.3
    assert found["precision"] == 1.0 and found["recall"] == 0.5
    assert found["f1"] == pytest.approx(2 / 3)
    assert ("val", "val_binary") in scorer.calls


def test_a_bucket_table_of_another_split_is_rejected(toy):
    splits, scorer = toy

    with pytest.raises(ValueError, match="doesn't match"):
        protocols.evaluate_binary(scorer, "test", splits, splits.buckets["val_binary"])


def test_train_cannot_be_evaluated(toy):
    splits, scorer = toy

    with pytest.raises(ValueError, match="can be evaluated"):
        protocols.evaluate(scorer, "train", splits, load_cfg().eval)


def test_evaluate_follows_the_eval_config(toy):
    splits, scorer = toy
    cfg = load_cfg(["eval.hits_k=[2]", "eval.protocols=[ranking]"])
    rows = protocols.evaluate(scorer, "val", splits, cfg.eval)

    assert [row["metric"] for row in rows] == [
        "mrr",
        "hits@2",
        "mrr_vs_hard",
        "mrr_vs_random",
        "mrr_ci_low",
        "mrr_ci_high",
    ]


def test_default_eval_config():
    cfg = load_cfg()

    assert list(cfg.eval.protocols) == ["binary", "ranking"]
    assert list(cfg.eval.hits_k) == [1, 3, 10]
    assert cfg.eval.lowdeg_threshold == 2
    assert protocols.CIParams(**cfg.eval.ci) == protocols.CIParams()
    assert cfg.eval.select_metric == "val/ranking/mrr"
    assert results.default_results_file().parts[-2:] == ("results", "fb_results.csv")
    assert cfg.logger.wandb.project == "fb-link-prediction"


# --- results CSV ---------------------------------------------------------------------


def make_rows(toy, *, model="heuristic", use_heuristics=False, split="val", **context):
    splits, scorer = toy
    cfg = load_cfg(["data=fb_tiny", f"use_heuristics={str(use_heuristics).lower()}"])
    base = results.run_context(
        cfg, model=model, classifier="rf", use_node_features=True, data_key="12e4567890"
    )
    rows = protocols.evaluate(scorer, split, splits, cfg.eval)
    return results.add_context(rows, {**base, **context})


def test_two_runs_give_one_consistent_csv(toy, tmp_path):
    path = tmp_path / "nested" / "results.csv"
    first, second = make_rows(toy), make_rows(toy, model="gatv2", use_heuristics=True)
    results.append_results(first, path)
    before = path.read_text()
    results.append_results(second, path)

    assert path.read_text().startswith(before)  # append-only
    lines = path.read_text().splitlines()
    assert lines[0] == ",".join(results.COLUMNS)
    assert sum(line.startswith("run_id") for line in lines) == 1
    table = results.load_results(path)
    assert list(table.columns) == list(results.COLUMNS)
    assert len(table) == len(first) + len(second)
    assert table["run_id"].nunique() == 2
    assert set(table["data_key"]) == {"12e4567890"}  # not read as a number
    assert set(table["features_key"]) == {""}
    assert table["value"].isna().any()  # NaN survives the round trip


def test_append_rejects_bad_rows_and_files(toy, tmp_path):
    path = tmp_path / "results.csv"
    rows = make_rows(toy)
    with pytest.raises(ValueError, match="no result rows"):
        results.append_results([], path)
    with pytest.raises(ValueError, match="missing"):
        results.append_results([{k: v for k, v in rows[0].items() if k != "n"}], path)
    with pytest.raises(ValueError, match="unexpected"):
        results.append_results([{**rows[0], "extra": 1}], path)
    ranking = next(row for row in rows if row["protocol"] == "ranking")
    with pytest.raises(ValueError, match="overall only"):
        results.append_results([{**ranking, "bucket": "cold"}], path)
    assert not path.exists()

    path.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="other columns"):
        results.append_results(rows, path)
    assert path.read_text() == "a,b\n1,2\n"


def test_missing_results_file_loads_empty(tmp_path):
    table = results.load_results(tmp_path / "none.csv")

    assert table.empty and list(table.columns) == list(results.COLUMNS)
    assert results.pivot_results("ranking", "mrr", results=table).empty


def test_run_id_format():
    run_id = results.new_run_id("gatv2", True)

    assert run_id.split("-")[2:4] == ["gatv2", "h"]
    assert len(run_id.split("-")[-1]) == 4


def test_git_info_outside_a_repository(tmp_path):
    assert results.git_info(tmp_path) == ("", None)


def test_pivot_keeps_the_latest_run_of_each_configuration(toy, tmp_path):
    path = tmp_path / "results.csv"
    old = make_rows(toy, timestamp="2026-11-27T10:00:00+05:30")
    new = make_rows(toy, timestamp="2026-11-27T09:00:00+00:00")  # later, though "smaller"
    with_h = make_rows(toy, use_heuristics=True)
    for row in new:
        row["value"] = 0.9
    for rows in (new, old, with_h):
        results.append_results(rows, path)

    table = results.pivot_results("ranking", "mrr", split="val", path=path)

    assert len(table) == 1
    assert table["value", False].item() == 0.9
    assert table["value", True].item() == pytest.approx(7 / 12)
    assert table["n", True].item() == 3
    assert results.pivot_results("ranking", "mrr", split="test", path=path).empty


def test_pivot_takes_the_interval_of_the_same_run(toy):
    older = make_rows(toy, timestamp="2026-11-27T09:00:00+00:00", run_id="older")
    newer = make_rows(toy, timestamp="2026-11-27T10:00:00+00:00", run_id="newer")
    newer_without = [row for row in newer if "_ci_" not in row["metric"]]

    def pivot(rows):
        return results.pivot_results("ranking", "mrr", split="val", results=pd.DataFrame(rows))

    assert pivot(older + newer)["ci_low", False].notna().all()
    assert "ci_low" not in pivot(older + newer_without).columns.get_level_values(0)


# --- W&B -----------------------------------------------------------------------------


@pytest.fixture
def no_wandb_env(monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)


def test_disabled_wandb_still_writes_the_csv(toy, tmp_path, no_wandb_env):
    splits, scorer = toy
    cfg = load_cfg(["data=fb_tiny", "logger.wandb.mode=disabled", f"paths.results={tmp_path}"])
    run = wb.init_run(cfg, tags=["smoke"], group="test")
    wb.log_epoch(run, 1, {"loss": 0.5})
    context = results.run_context(
        cfg,
        model="heuristic",
        classifier="rf",
        use_node_features=False,
        data_key="k",
        wandb_url=wb.run_url(run),
    )
    rows = results.add_context(protocols.evaluate(scorer, "val", splits, cfg.eval), context)
    path = results.append_results(rows, cfg.eval.results_file)
    wb.log_results(run, rows)
    run.finish()

    assert path == tmp_path / "fb_results.csv"
    table = results.load_results(path)
    assert len(table) == len(rows) and set(table["wandb_url"]) == {""}


def test_summary_metric_names(toy):
    named = wb.summary_metrics(make_rows(toy))

    assert named["val/ranking/mrr"] == pytest.approx(7 / 12)
    assert "val/binary/cold/roc_auc" in named


def test_online_without_a_login_is_disabled(monkeypatch, no_wandb_env, caplog):
    monkeypatch.setattr(wb.wandb, "login", lambda **kwargs: False)

    assert wb.resolve_mode("online") == "disabled"
    assert "Not logged in" in caplog.text


def test_a_failing_login_check_is_disabled(monkeypatch, no_wandb_env):
    def broken(**kwargs):
        raise RuntimeError("bad key")

    monkeypatch.setattr(wb.wandb, "login", broken)

    assert wb.resolve_mode("online") == "disabled"


def test_offline_needs_no_login_and_the_environment_wins(monkeypatch, no_wandb_env):
    monkeypatch.setattr(wb.wandb, "login", lambda **kwargs: pytest.fail("login checked"))

    assert wb.resolve_mode("offline") == "offline"
    monkeypatch.setenv("WANDB_MODE", "disabled")
    assert wb.resolve_mode("online") == "disabled"
    with pytest.raises(ValueError, match="Unknown"):
        wb.resolve_mode("on")


def test_a_failing_wandb_start_does_not_crash(monkeypatch, no_wandb_env):
    calls = []

    def init(**kwargs):
        calls.append(kwargs)
        if kwargs["mode"] != "disabled":
            raise RuntimeError("no network")
        return "disabled run"

    monkeypatch.setattr(wb.wandb, "init", init)
    cfg = load_cfg(["logger.wandb.mode=offline", "use_heuristics=true"])

    assert wb.init_run(cfg, tags=["extra"], group="01_notebook") == "disabled run"
    assert calls[0]["project"] == "fb-link-prediction"
    assert calls[0]["group"] == "01_notebook"
    assert calls[0]["tags"] == ["graphsage", "H", "fb_sample", "extra"]
    assert calls[0]["config"]["seed"] == 42
    private = calls[0]["settings"]
    assert private.host == "hidden" and private.console == "off"
    assert private.x_disable_meta and private.disable_git


def test_the_logged_config_has_no_local_paths(repo_root):
    outside = Path.home() / "elsewhere"
    cfg = load_cfg([f"paths.processed={outside}"])
    shared = wb.shareable_config(cfg)

    assert shared["paths"]["root"] == "."
    assert shared["paths"]["raw_edges"] == "data/train.csv"
    assert shared["paths"]["processed"] == "~/elsewhere"
    assert shared["eval"]["results_file"] == "results/fb_results.csv"
    text = json.dumps(shared)
    assert str(repo_root) not in text and str(Path.home()) not in text
    assert cfg.paths.root == str(repo_root)  # the run's own config is untouched


def test_machine_info_can_be_shared_on_request(monkeypatch, no_wandb_env):
    calls = []
    monkeypatch.setattr(wb.wandb, "init", lambda **kwargs: calls.append(kwargs))
    wb.init_run(load_cfg(["logger.wandb.mode=disabled", "logger.wandb.share_machine_info=true"]))

    assert "settings" not in calls[0]


# --- plots ---------------------------------------------------------------------------


def test_plots_are_saved_as_png(toy, tmp_path):
    splits, scorer = toy
    rows = []
    for use_heuristics in (False, True):
        rows += make_rows(toy, split="test", use_heuristics=use_heuristics)
    table = pd.DataFrame(rows)
    ranks = protocols.ranking_ranks(scorer, "test", splits.ranking["test"])["all"]
    figures = {
        "mrr": plots.plot_mrr_comparison(table),
        "auc": plots.plot_auc_by_bucket(table),
        "roc": plots.plot_roc_curves({"toy": protocols.binary_scores(scorer, "test", splits)}),
        "ranks": plots.plot_rank_histogram({"toy": ranks}, n_candidates=5),
    }

    assert len(figures["auc"].axes) == len(protocols.BINARY_BUCKETS)
    assert "n = 4 pairs" in figures["auc"].axes[0].get_title()
    assert "bootstrap CI" in figures["mrr"].get_suptitle()  # 3 queries: under the limit
    for name, figure in figures.items():
        path = plots.save_figure(figure, name, tmp_path)
        assert path == tmp_path / "figures" / f"{name}.png"
        assert path.read_bytes().startswith(b"\x89PNG")


def test_plots_refuse_to_mix_data_splits(toy):
    rows = make_rows(toy) + make_rows(toy, data_key="other")

    with pytest.raises(ValueError, match="mix 2 data splits"):
        plots.plot_mrr_comparison(pd.DataFrame(rows), split="val")
    with pytest.raises(ValueError, match="No test"):
        plots.plot_mrr_comparison(pd.DataFrame(rows))
