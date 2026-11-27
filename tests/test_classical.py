"""Spec 05: the classical models, their search and the heuristic experiment."""

import logging

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from fblp import train
from fblp.config import load_cfg
from fblp.data.build import build_link_splits, meta_tables
from fblp.data.negatives import draw_training_rows
from fblp.eval import metrics, plots
from fblp.eval.results import load_results, metric_table
from fblp.features.build import build_link_tables, leakage_table
from fblp.features.store import SET_SPLITS, FeatureStore
from fblp.models import classical
from fblp.utils.logging import show_progress

CLASSIFIERS = classical.CLASSIFIERS
# Searches small enough for a test.
SMALL_SEARCH = [
    "model.n_iter=2",
    "model.rf.search.n_estimators.low=5",
    "model.rf.search.n_estimators.high=15",
    "model.xgb.fixed.n_estimators=30",
    "model.xgb.fixed.early_stopping_rounds=5",
    "+model.mlp.fixed.max_iter=15",
    "model.permutation.n_repeats=2",
    "model.permutation.max_rows=100",
]


def random_edges(num_nodes: int, num_edges: int, seed: int = 0) -> list[tuple[int, int]]:
    """Edges with communities, so that there is something to learn."""
    rng = np.random.default_rng(seed)
    chosen: set[tuple[int, int]] = set()
    while len(chosen) < num_edges:
        u = int(rng.integers(0, num_nodes))
        if rng.random() < 0.9:  # mostly within a block of 20 nodes
            v = int(u // 20 * 20 + rng.integers(0, 20))
        else:
            v = int(rng.integers(0, num_nodes))
        if u != v and v < num_nodes:
            chosen.add((u, v))
    return sorted(chosen)


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """A config factory for a synthetic graph, writing only to a temporary folder."""
    root = tmp_path_factory.mktemp("classical")
    raw = root / "edges.csv"
    pd.DataFrame(random_edges(300, 2500), columns=["source_node", "destination_node"]).to_csv(
        raw, index=False
    )

    def make(*overrides: str, model: str = "heuristic"):
        return load_cfg(
            [
                "data=fb_tiny",
                "data.graph_sample.n_nodes=250",
                "data.graph_sample.n_seeds=5",
                "data.ranking.n_neg=10",
                "data.ranking.n_queries=40",
                f"model={model}",
                "logger.wandb.mode=disabled",
                f"paths.raw_edges='{raw}'",
                f"paths.processed='{root / 'processed'}'",
                f"paths.results='{root / 'results'}'",
                f"paths.artifacts='{root / 'artifacts'}'",
                *(SMALL_SEARCH if model == "heuristic" else []),
                *overrides,
            ]
        )

    return make


@pytest.fixture(scope="module")
def experiment(workspace):
    return train.prepare_heuristic(workspace())


@pytest.fixture(scope="module")
def fits(experiment):
    return {name: train.fit_heuristic(experiment, name) for name in CLASSIFIERS}


# --- the training pairs ----------------------------------------------------------


def test_training_draw_is_balanced_and_seeded():
    rows, labels = draw_training_rows(50, 250, seed=1)

    assert rows.shape == labels.shape == (100,)
    assert rows[:50].tolist() == list(range(50))  # every positive, in order
    assert labels.tolist() == [1] * 50 + [0] * 50
    negatives = rows[50:]
    assert len(np.unique(negatives)) == 50 and negatives.min() >= 50 and negatives.max() < 300
    assert np.array_equal(rows, draw_training_rows(50, 250, seed=1)[0])
    assert not np.array_equal(rows, draw_training_rows(50, 250, seed=2)[0])


@pytest.mark.parametrize(("n_pos", "pool"), [(0, 10), (10, 9)])
def test_training_draw_rejects_impossible_sizes(n_pos, pool):
    with pytest.raises(ValueError, match="pool"):
        draw_training_rows(n_pos, pool, seed=0)


def test_training_data_matches_the_cached_pool(experiment):
    x, y = experiment.training
    splits, store = experiment.splits, experiment.store
    n = splits.train_pos.size(1)
    pool = store.link_features("train", store.set_pairs("train_pool"), "train_pool")
    rows, _ = draw_training_rows(n, splits.train_neg_pool.size(1), experiment.cfg.seed)

    assert x.shape == (2 * n, len(store.link_feature_names)) and x.dtype == np.float64
    assert y.sum() == n
    assert np.array_equal(x, pool.to_numpy(dtype=np.float64)[rows])


# --- parameter sampling ----------------------------------------------------------


@pytest.mark.parametrize("classifier", CLASSIFIERS)
def test_sampled_parameters_stay_in_the_configured_space(classifier):
    space = load_cfg(["model=heuristic"]).model[classifier].search
    drawn = classical.sample_params(space, 50, seed=3)

    assert len(drawn) == 50
    assert drawn == classical.sample_params(space, 50, seed=3)
    assert drawn != classical.sample_params(space, 50, seed=4)
    for params in drawn:
        assert set(params) == set(space)
        for name, value in params.items():
            assert not isinstance(value, np.generic)
            spec = space[name]
            if spec.type == "choice":
                values = OmegaConf.to_container(spec)["values"]
                assert value in [tuple(v) if isinstance(v, list) else v for v in values]
            else:
                assert spec.low <= value <= spec.high
                assert isinstance(value, int) == (spec.type == "int")


def test_integer_ranges_include_both_ends():
    space = {"depth": {"type": "int", "low": 1, "high": 2}}

    assert {p["depth"] for p in classical.sample_params(space, 40, seed=0)} == {1, 2}


@pytest.mark.parametrize(
    ("space", "n_iter"),
    [
        ({"a": {"type": "int", "low": 3, "high": 3}}, 2),
        ({"a": {"type": "normal", "low": 0, "high": 1}}, 2),
        ({"a": {"type": "int", "low": 0, "high": 1}}, 0),
    ],
)
def test_bad_search_spaces_are_rejected(space, n_iter):
    with pytest.raises(ValueError):
        classical.sample_params(space, n_iter, seed=0)


# --- selection -------------------------------------------------------------------


def run_mock_search(scores: list[float]):
    candidates = [{"id": i} for i in range(len(scores))]
    return classical.select_best(
        candidates,
        fit=lambda params: f"model{params['id']}",
        evaluate=lambda model: {"val_mrr": scores[int(model[-1])], "val_auc": 1.0},
    )


def test_the_best_validation_mrr_wins():
    best, model, trials = run_mock_search([0.2, 0.7, 0.5])

    assert (best, model) == (1, "model1")
    assert [t.metrics["val_mrr"] for t in trials] == [0.2, 0.7, 0.5]
    assert [t.params["id"] for t in trials] == [0, 1, 2]


def test_ties_go_to_the_earlier_candidate_and_nan_never_wins():
    assert run_mock_search([float("nan"), 0.4, 0.4])[0] == 1
    with pytest.raises(ValueError, match="finite"):
        run_mock_search([float("nan")])
    with pytest.raises(ValueError, match="finite"):
        run_mock_search([])


# --- models and scorer -----------------------------------------------------------


def test_unknown_classifier(experiment):
    with pytest.raises(ValueError, match="Unknown classifier"):
        classical.build_estimator("lgbm", {}, {}, seed=0)
    with pytest.raises(ValueError, match="Unknown classifier"):
        train.fit_heuristic(experiment, "lgbm")


@pytest.mark.parametrize("classifier", CLASSIFIERS)
def test_scorer_returns_one_finite_score_per_pair(experiment, fits, classifier):
    for setname, split in SET_SPLITS.items():
        if split == "train":
            continue
        pairs = experiment.store.set_pairs(setname)
        scores = fits[classifier].scorer.score(split, pairs, setname)
        assert scores.shape == (len(pairs),) and np.isfinite(scores).all()


@pytest.mark.parametrize("classifier", ["rf", "xgb"])
def test_tree_scores_are_probabilities(experiment, fits, classifier):
    estimator = fits[classifier].search.estimator
    x = experiment.validation.x_binary
    scores = classical.predict_scores(estimator, x)

    assert scores == pytest.approx(estimator.predict_proba(x)[:, 1], abs=1e-11)


def test_forest_scores_repeat_exactly(experiment, fits):
    estimator = fits["rf"].search.estimator
    x = np.repeat(experiment.validation.x_rank, 5, axis=0)
    first = classical.predict_scores(estimator, x)

    for _ in range(5):
        assert np.array_equal(classical.predict_scores(estimator, x), first)


def test_mlp_scores_are_the_log_odds(experiment, fits):
    estimator = fits["mlp"].search.estimator
    x = experiment.validation.x_binary
    scores = classical.predict_scores(estimator, x)

    probabilities = 1 / (1 + np.exp(-np.clip(scores, -500, 500)))
    assert probabilities == pytest.approx(estimator.predict_proba(x)[:, 1], abs=1e-9)


def test_mlp_log_odds_do_not_depend_on_the_chunk_size(experiment, fits, monkeypatch):
    estimator = fits["mlp"].search.estimator
    x = experiment.validation.x_binary
    whole = classical.predict_scores(estimator, x)
    monkeypatch.setattr(classical, "_MLP_CHUNK", 7)

    assert classical.predict_scores(estimator, x) == pytest.approx(whole)


@pytest.mark.parametrize("classifier", CLASSIFIERS)
def test_the_same_seed_gives_the_same_model(experiment, fits, classifier):
    again = train.fit_heuristic(experiment, classifier)
    first = fits[classifier]
    x = experiment.validation.x_rank

    assert [t.params for t in again.search.trials] == [t.params for t in first.search.trials]
    assert again.search.best_index == first.search.best_index
    assert classical.predict_scores(again.search.estimator, x) == pytest.approx(
        classical.predict_scores(first.search.estimator, x)
    )


@pytest.mark.parametrize("classifier", CLASSIFIERS)
def test_selection_agrees_with_the_evaluation_protocols(fits, classifier):
    fit = fits[classifier]
    found = {(r["protocol"], r["bucket"], r["metric"]): r["value"] for r in fit.val_rows}
    best = fit.search.best.metrics

    assert best["val_mrr"] == max(t.metrics["val_mrr"] for t in fit.search.trials)
    assert found["ranking", "all", "mrr"] == pytest.approx(best["val_mrr"])
    assert found["binary", "all", "roc_auc"] == pytest.approx(best["val_auc"])
    assert {r["split"] for r in fit.val_rows} == {"val"}
    table = fit.search.table()
    assert len(table) == 2 and table["selected"].sum() == 1 and table.loc[0, "selected"]


def test_fitting_reads_no_test_data(workspace, monkeypatch):
    experiment = train.prepare_heuristic(workspace())
    asked = []
    original = FeatureStore.link_features

    def spy(self, split, pairs, setname):
        asked.append((split, setname))
        return original(self, split, pairs, setname)

    def forbidden(*args, **kwargs):
        raise AssertionError("test data was read during model selection")

    monkeypatch.setattr(FeatureStore, "link_features", spy)
    for name in ("test_pos", "test_neg", "test_mp"):
        monkeypatch.setattr(experiment.splits, name, None)
    monkeypatch.delitem(experiment.splits.ranking, "test")
    monkeypatch.delitem(experiment.splits.buckets, "test_binary")
    monkeypatch.setattr(experiment.store, "node_features", forbidden)

    for classifier in CLASSIFIERS:
        fit = train.fit_heuristic(experiment, classifier)
        train.importances(experiment, fit)

    assert {split for split, _ in asked} == {"train", "val"}


@pytest.mark.parametrize("classifier", CLASSIFIERS)
def test_importances(experiment, fits, classifier):
    table = train.importances(experiment, fits[classifier])
    names = experiment.store.link_feature_names

    assert sorted(table["feature"]) == sorted(names)
    assert table["permutation"].is_monotonic_decreasing
    assert np.isfinite(table[["permutation", "permutation_std"]].to_numpy()).all()
    if classifier == "mlp":
        assert table["native"].isna().all()
    else:
        assert (table["native"] >= 0).all() and table["native"].sum() == pytest.approx(1)
        assert plots.plot_feature_importance(table, "native", top_k=5).axes
    figure = plots.plot_feature_importance(table, "permutation", top_k=5)
    assert len(figure.axes[0].get_yticklabels()) == 5


def test_native_importances_follow_the_feature_order():
    rng = np.random.default_rng(0)
    x = rng.random((400, 4))
    y = (x[:, 2] > 0.5).astype(int)
    for classifier in ("rf", "xgb"):
        fixed = {"n_estimators": 10, "max_depth": 2}
        if classifier == "xgb":
            fixed["early_stopping_rounds"] = 3
        model = classical.build_estimator(classifier, {}, fixed, seed=0)
        classical.fit_estimator(classifier, model, (x, y), (x, y))
        found = classical.native_importance(classifier, model, 4)
        assert found.argmax() == 2, classifier


# --- the experiment --------------------------------------------------------------


def test_prepare_forces_heuristics_without_changing_the_config(workspace):
    cfg = workspace()
    experiment = train.prepare_heuristic(cfg)

    assert experiment.cfg.use_heuristics and not cfg.use_heuristics
    with pytest.raises(ValueError, match="model=heuristic"):
        train.prepare_heuristic(workspace(model="graphsage"))


@pytest.mark.parametrize("classifier", CLASSIFIERS)
def test_run_records_validation_and_test(workspace, tmp_path, classifier):
    results_file = tmp_path / "results.csv"
    cfg = workspace(f"model.classifier={classifier}", f"eval.results_file='{results_file}'")
    outcome = train.run(cfg)
    table = load_results(results_file)

    assert len(table) == len(outcome["rows"])
    assert set(table["run_id"]) == {outcome["run_id"]}
    assert set(table["model"]) == {"heuristic"} and set(table["classifier"]) == {classifier}
    assert table["use_heuristics"].all() and not table["use_node_features"].any()
    binary = table[table["protocol"] == "binary"]
    ranking = table[table["protocol"] == "ranking"]
    for split in ("val", "test"):
        assert set(binary.loc[binary["split"] == split, "bucket"]) == {
            "all",
            "warm",
            "mixed",
            "cold",
            "lowdeg",
        }
        assert set(ranking.loc[ranking["split"] == split, "bucket"]) == {"all"}

    saved = classical.load_model(f"{cfg.paths.artifacts}/{outcome['run_id']}")
    assert saved["classifier"] == classifier and saved["params"] == outcome["params"]
    experiment = train.prepare_heuristic(cfg)
    pairs = experiment.store.set_pairs("test_rank")
    scorer = classical.ClassicalScorer(saved["estimator"], experiment.store)
    ranks, _ = metrics.query_ranks(
        experiment.splits.ranking["test"]["query_id"].to_numpy(),
        scorer.score("test", pairs, "test_rank"),
        experiment.splits.ranking["test"]["label"].to_numpy(),
    )
    recorded = ranking[(ranking["split"] == "test") & (ranking["metric"] == "mrr")]["value"]
    assert metrics.mrr(ranks) == pytest.approx(recorded.item())


def test_a_fit_is_reported_once(workspace, tmp_path):
    results_file = tmp_path / "results.csv"
    cfg = workspace(f"eval.results_file='{results_file}'", "model.save_model=false")
    experiment = train.prepare_heuristic(cfg)
    fit = train.fit_heuristic(experiment, "rf")
    first = train.report_heuristic(experiment, fit)
    size = results_file.stat().st_size

    assert train.report_heuristic(experiment, fit) == first
    assert results_file.stat().st_size == size


def test_other_models_are_not_there_yet(workspace):
    with pytest.raises(NotImplementedError, match="spec 06"):
        train.run(workspace(model="graphsage"))


# --- what the notebook displays --------------------------------------------------


def test_metric_table(fits):
    rows = [{"classifier": name, **row} for name, fit in fits.items() for row in fit.val_rows]
    binary = metric_table(rows, "binary")
    ranking = metric_table(rows, "ranking")

    assert binary.index.names == ["classifier", "split", "bucket"]
    assert binary.loc[("rf", "val")].index.tolist() == ["all", "warm", "mixed", "cold", "lowdeg"]
    assert {"n", "roc_auc", "f1"} <= set(binary.columns)
    assert ranking.columns[0] == "n" and "mrr" in ranking.columns and len(ranking) == 3
    with pytest.raises(ValueError, match="no ranking"):
        metric_table([r for r in rows if r["protocol"] == "binary"], "ranking")


def test_data_and_feature_tables(workspace):
    cfg = workspace()
    splits = build_link_splits(cfg)
    tables = meta_tables(splits.meta)
    timings = build_link_tables(FeatureStore(cfg, splits))
    leakage = leakage_table(splits, cfg.seed)

    assert set(tables) == {"graph", "sizes", "buckets", "ranking"}
    assert tables["sizes"].loc["train_pos", "edges"] == splits.train_pos.size(1)
    assert timings.index.tolist() == list(SET_SPLITS)
    assert timings.loc["val_binary", "pairs"] == splits.val_pos.size(1) + splits.val_neg.size(1)
    assert leakage.shape == (3, 1) and leakage.iloc[:, 0].between(0, 1).all()


def test_show_progress_adds_one_handler():
    package = logging.getLogger("fblp")
    before = (list(package.handlers), package.level, package.propagate)
    try:
        show_progress()
        show_progress()
        progress = [h for h in package.handlers if getattr(h, "_fblp_progress", False)]
        assert len(progress) == 1
    finally:
        package.handlers, package.level, package.propagate = before[0], before[1], before[2]
