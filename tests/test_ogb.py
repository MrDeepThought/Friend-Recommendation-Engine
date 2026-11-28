"""The OGB benchmark (spec 07), on a small synthetic time-split graph."""

import os
import pickle

import numpy as np
import pandas as pd
import pytest
import torch

from fblp import train
from fblp.config import OGB_DATA_SEEDS, load_cfg, seed_overrides
from fblp.data import build, load_ogb
from fblp.data.negatives import contains, edge_keys, pair_keys
from fblp.eval import compare, plots, protocols
from fblp.eval import results as results_schema
from fblp.eval.results import dataset_name, load_results
from fblp.features.store import FeatureStore
from fblp.models import train_gnn
from fblp.models.node2vec import Node2VecFeatures
from fblp.utils.env import get_capabilities

N = 300
N_ATTR = 8
needs_sampling = pytest.mark.skipif(
    not get_capabilities()["neighbor_sampling_available"], reason="needs pyg-lib or torch-sparse"
)


def _community_pairs(n_pairs: int, rng: np.random.Generator) -> np.ndarray:
    """Distinct unordered pairs, mostly within blocks of 20 nodes."""
    chosen: set[tuple[int, int]] = set()
    while len(chosen) < n_pairs:
        u = int(rng.integers(0, N))
        v = int(u // 20 * 20 + rng.integers(0, 20)) if rng.random() < 0.9 else int(rng.integers(N))
        if u != v:
            chosen.add((min(u, v), max(u, v)))
    pairs = np.array(sorted(chosen))
    return pairs[rng.permutation(len(pairs))]


def make_raw(seed: int = 0) -> load_ogb.RawLinkData:
    """A time split in OGB's shape: repeated training rows and repeat collaborations."""
    rng = np.random.default_rng(seed)
    pairs = _community_pairs(1600, rng)
    train, valid, test = pairs[:1300], pairs[1300:1450], pairs[1450:]
    # 200 training pairs appear twice, some listed the other way round.
    rows = np.concatenate([train, train[:200, ::-1]])
    years = np.concatenate([rng.integers(2000, 2018, len(train)), np.full(200, 2017)])
    # Some evaluation positives are repeat collaborations of training pairs.
    valid = np.concatenate([valid, train[:60]])
    test = np.concatenate([test, train[60:90], valid[:20]])

    full = {tuple(pair) for pair in pairs}
    negatives: set[tuple[int, int]] = set()
    while len(negatives) < 200:
        u, v = sorted(int(x) for x in rng.choice(N, 2, replace=False))
        if (u, v) not in full:
            negatives.add((u, v))
    # As in ogbl-collab, a few official negatives are a self-loop or a known edge.
    negative = np.array(sorted(negatives) + [(5, 5), tuple(train[0])])

    def edges(array):
        return torch.from_numpy(np.ascontiguousarray(array).T.astype(np.int64))

    return load_ogb.RawLinkData(
        name="ogbl-collab",
        num_nodes=N,
        x=torch.from_numpy(rng.normal(size=(N, N_ATTR)).astype(np.float32)),
        train_edge=edges(rows),
        train_weight=torch.ones(len(rows), dtype=torch.int64),
        train_year=torch.from_numpy(years.astype(np.int64)),
        valid_pos=edges(valid),
        valid_neg=edges(negative),
        valid_weight=torch.ones(len(valid), dtype=torch.int64),
        valid_year=torch.full((len(valid),), 2018),
        test_pos=edges(test),
        test_neg=edges(negative),
        test_year=torch.full((len(test),), 2019),
        load_path=load_ogb.SAFE_GLOBALS,
    )


@pytest.fixture(scope="module")
def raw():
    return make_raw()


@pytest.fixture(scope="module")
def workspace(tmp_path_factory, raw):
    """Return ``make(*overrides, model=...)``: OGB configs that read the synthetic data."""
    root = tmp_path_factory.mktemp("ogb")
    patch = pytest.MonkeyPatch()
    patch.setattr(build, "load_ogb", lambda name, folder: raw)

    def make(*overrides: str, model: str = "heuristic"):
        return load_cfg(
            [
                "data=ogb_collab",
                f"model={model}",
                "data.ranking.n_neg=10",
                "data.ranking.n_queries=40",
                "logger.wandb.mode=disabled",
                "eval.latency_queries=5",
                "device=cpu",
                "trainer.max_epochs=3",
                *(["model.n_iter=2"] if model in ("heuristic", "node2vec") else []),
                f"paths.processed='{root / 'processed'}'",
                f"paths.results='{root / 'results'}'",
                f"paths.artifacts='{root / 'artifacts'}'",
                *overrides,
            ]
        )

    yield make
    patch.undo()


@pytest.fixture(scope="module")
def splits(workspace):
    return build.build_link_splits(workspace())


def _pair_set(edges: torch.Tensor) -> set[tuple[int, int]]:
    return {(min(u, v), max(u, v)) for u, v in edges.t().tolist()}


# --- config ----------------------------------------------------------------------


def test_the_data_config_selects_the_ogb_settings():
    cfg = load_cfg(["data=ogb_collab", "model=gatv2"])
    assert cfg.model.directional is False
    assert cfg.model.decoder.symmetric is True
    assert cfg.eval.select_metric == "val/ogb_official/hits@50"
    assert list(cfg.eval.protocols) == ["ogb_official", "binary", "ranking"]
    assert cfg.eval.results_file.endswith("ogb_collab_results.csv")
    assert cfg.logger.wandb.project == "ogb-collab"
    assert cfg.link_features.name == "link_undirected"
    assert len(cfg.link_features.features) == 41


def test_facebook_configs_are_unchanged():
    cfg = load_cfg(["data=fb_sample", "model=graphsage"])
    assert cfg.model.directional is True
    assert cfg.model.decoder.symmetric is False
    assert cfg.eval.select_metric == "val/ranking/mrr"
    assert list(cfg.eval.protocols) == ["binary", "ranking"]
    assert cfg.eval.results_file.endswith("fb_results.csv")
    assert cfg.logger.wandb.project == "fb-link-prediction"
    assert dataset_name(cfg) == "fb_sample"


def test_model_switches_are_not_part_of_the_data_key():
    base = load_cfg(["data=ogb_collab"])
    other = load_cfg(["data=ogb_collab", "data.gnn.symmetric=false"])
    assert build.data_cache_key(base.data) == build.data_cache_key(other.data)


def test_variants_are_named_in_the_results():
    def name(*overrides):
        return dataset_name(load_cfg(["data=ogb_collab", *overrides]))

    assert name() == "ogb_collab"
    assert name("data.ogb.train_supervision=all") == "ogb_collab+all"
    assert name("data.ogb.min_year=2010") == "ogb_collab+minyear2010"
    assert name("data.ogb.use_valid_as_input=false") == "ogb_collab+novalid"
    assert name("node_features.structural=false") == "ogb_collab+attrsonly"


def test_seed_overrides_keep_the_ogb_data():
    base = load_cfg(["data=ogb_collab"])
    rerun = load_cfg(["data=ogb_collab", *seed_overrides(43, 42, OGB_DATA_SEEDS)])
    assert rerun.seed == 43
    assert build.data_cache_key(rerun.data) == build.data_cache_key(base.data)


# --- loader ----------------------------------------------------------------------


def test_loader_falls_back_in_order(monkeypatch, tmp_path):
    calls = []

    def read(name, root):
        calls.append(os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"))
        if len(calls) == 1:
            raise pickle.UnpicklingError("Weights only load failed")
        return "read"

    monkeypatch.delenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", raising=False)
    monkeypatch.setattr(load_ogb, "_read_pyg", read)
    assert load_ogb._read_with_fallbacks("ogbl-collab", tmp_path) == ("no_weights_only", "read")
    assert calls == [None, "1"]  # weights_only stays on for the first try
    assert "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD" not in os.environ


def test_loader_ends_with_the_numpy_dataset(monkeypatch, tmp_path):
    def fail(name, root):
        raise AttributeError("no PyG")

    monkeypatch.setattr(load_ogb, "_read_pyg", fail)
    monkeypatch.setattr(load_ogb, "_read_numpy", lambda name, root: "read")
    assert load_ogb._read_with_fallbacks("ogbl-collab", tmp_path) == ("numpy", "read")


def test_loader_does_not_retry_a_download_problem(monkeypatch, tmp_path):
    calls = []

    def offline(name, root):
        calls.append(name)
        raise OSError("no network")

    monkeypatch.setattr(load_ogb, "_read_pyg", offline)
    with pytest.raises(OSError, match="no network"):
        load_ogb._read_with_fallbacks("ogbl-collab", tmp_path)
    assert len(calls) == 1


# --- preprocessing ---------------------------------------------------------------


def test_coalesce_merges_both_directions():
    edges = torch.tensor([[1, 3, 3, 2, 4], [3, 1, 1, 0, 4]])
    weight = torch.tensor([1, 2, 4, 8, 16])
    year = torch.tensor([2001, 2005, 2003, 2000, 2010])
    pairs, summed, latest = load_ogb.coalesce_pairs(edges, weight, year, 5)
    assert pairs.tolist() == [[0, 1], [2, 3]]  # the self-loop at 4 is gone
    assert summed.tolist() == [8, 7]
    assert latest.tolist() == [2000, 2005]


def test_disjoint_splits(raw, splits):
    training = _pair_set(raw.train_edge)
    assert splits.supervision == "disjoint"
    assert not splits.directed
    assert splits.train_pos.size(1) == round(0.3 * len(training))
    assert _pair_set(splits.train_pos) | _pair_set(splits.train_mp) == training
    assert not _pair_set(splits.train_pos) & _pair_set(splits.train_mp)
    assert splits.val_mp.size(1) == 2 * len(training)
    assert _pair_set(splits.val_mp) == training
    assert _pair_set(splits.test_mp) == training | _pair_set(raw.valid_pos)
    assert _pair_set(splits.full) >= _pair_set(raw.test_pos)
    for name, official in (("val_pos", "valid_pos"), ("val_neg", "valid_neg")):
        assert torch.equal(getattr(splits, name), getattr(raw, official))
    assert torch.equal(splits.test_pos, raw.test_pos)
    assert torch.equal(splits.test_neg, raw.test_neg)
    assert splits.train_neg_pool.size(1) == 5 * splits.train_pos.size(1)
    full = edge_keys(splits.full, N)
    src, dst = splits.train_neg_pool.numpy()
    assert not contains(full, pair_keys(src, dst, N)).any()
    assert (src != dst).all()
    # Positives come in both orders, like the negatives.
    first, second = splits.train_pos.numpy()
    assert 0.4 < (first < second).mean() < 0.6
    assert torch.equal(splits.node_attr, raw.x)


def test_the_cache_is_reused_and_describes_the_data(workspace, splits):
    again = build.build_link_splits(workspace())
    assert again.cache_dir == splits.cache_dir
    assert torch.equal(again.train_pos, splits.train_pos)
    assert not again.directed
    assert again.supervision == "disjoint"
    assert torch.equal(again.node_attr, splits.node_attr)
    meta = again.meta
    assert meta["load_path"] == "safe_globals"
    assert meta["excluded_negatives"] == {"val": 2, "test": 2}
    assert meta["raw"]["train_rows"] == 1500
    assert set(meta["graph"]) == {"train", "val", "test", "full"}
    table = pd.read_parquet(again.cache_dir / "train_pairs.parquet")
    assert len(table) == 1300
    assert table["weight"].sum() == 1500
    assert table["supervision"].sum() == splits.train_pos.size(1)
    assert set(build.meta_tables(meta)) == {"graph", "sizes", "buckets", "ranking"}


def test_validation_edges_can_stay_out_of_the_test_graph(workspace):
    found = build.build_link_splits(workspace("data.ogb.use_valid_as_input=false"))
    assert torch.equal(found.test_mp, found.val_mp)


def test_old_edges_can_be_dropped(raw, workspace):
    found = build.build_link_splits(workspace("data.ogb.min_year=2010"))
    recent = _pair_set(raw.train_edge[:, raw.train_year >= 2010])
    assert _pair_set(found.val_mp) == recent
    assert _pair_set(found.full) >= _pair_set(raw.train_edge)  # still known edges


def test_all_mode_supervises_every_training_edge(raw, workspace):
    found = build.build_link_splits(workspace("data.ogb.train_supervision=all", model="graphsage"))
    assert found.supervision == "all"
    assert torch.equal(found.train_mp, found.val_mp)
    assert _pair_set(found.train_pos) == _pair_set(raw.train_edge)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("data.ogb.train_supervision=both", "train_supervision"),
        ("data.ogb.disjoint_ratio=0", "disjoint_ratio"),
        ("data.ogb.disjoint_ratio=1", "disjoint_ratio"),
        ("data.ogb.min_year=3000", "too few"),
    ],
)
def test_bad_split_settings_are_refused(workspace, override, message):
    with pytest.raises(ValueError, match=message):
        build.build_link_splits(workspace(override))


def test_validation_catches_a_later_edge_in_a_graph(raw, workspace):
    found = build.build_link_splits(workspace())
    training = _pair_set(raw.train_edge)
    new = [pair for pair in raw.valid_pos.t().tolist() if (min(pair), max(pair)) not in training]
    leaked = load_ogb.both_directions(torch.tensor(new).t())
    found.val_mp = torch.cat([found.val_mp, leaked], dim=1)
    found.test_mp = torch.cat([found.test_mp, leaked], dim=1)
    with pytest.raises(ValueError, match="Leakage"):
        load_ogb.validate_ogb_splits(found, raw)


# --- supervision guard -----------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "heuristics"),
    [("heuristic", False), ("node2vec", False), ("graphsage", True), ("gatv2", True)],
)
def test_all_mode_refuses_leaking_models(model, heuristics):
    cfg = load_cfg(
        [
            "data=ogb_collab",
            f"model={model}",
            f"use_heuristics={heuristics}",
            "data.ogb.train_supervision=all",
        ]
    )
    with pytest.raises(ValueError, match="without heuristics"):
        load_ogb.check_supervision(cfg)


def test_all_mode_is_refused_before_anything_is_built(workspace):
    with pytest.raises(ValueError, match="without heuristics"):
        train.prepare_heuristic(workspace("data.ogb.train_supervision=all"))


# --- features --------------------------------------------------------------------


def test_a_pair_and_its_reverse_are_described_alike(workspace, splits):
    store = FeatureStore(workspace(), splits)
    pairs = store.set_pairs("val_binary")
    table = store.link_features("val", pairs, "val_binary")
    reversed_table = store.link_features("val", pairs[:, ::-1].copy(), "val_binary")
    pd.testing.assert_frame_equal(table, reversed_table)
    assert table.shape == (len(pairs), 41)


def test_node_features_hold_the_attributes_first(workspace, splits):
    store = FeatureStore(workspace(), splits)
    x = store.node_features("val")
    assert x.shape == (N, len(store.node_feature_names))
    assert store.node_feature_names[:2] == ["attr_1", "attr_2"]
    assert "log_out_deg" in store.node_feature_names
    assert "log_in_deg" not in store.node_feature_names
    assert torch.equal(x[:, :N_ATTR], splits.node_attr)
    assert len(store.node_statistics()["mean"]) == x.size(1) - N_ATTR


def test_attributes_only_ablation(workspace, splits):
    store = FeatureStore(workspace("node_features.structural=false"), splits)
    assert torch.equal(store.node_features("test"), splits.node_attr)
    assert store.node_statistics()["mean"].numel() == 0


def test_directed_features_are_refused(workspace, splits):
    with pytest.raises(ValueError, match="directed graph"):
        FeatureStore(workspace("features@link_features=link_default"), splits)


def test_training_pairs_get_no_features_in_all_mode(workspace):
    cfg = workspace("data.ogb.train_supervision=all", model="graphsage")
    found = build.build_link_splits(cfg)
    store = FeatureStore(cfg, found)
    with pytest.raises(ValueError, match="leak"):
        store.link_features("train", store.set_pairs("train_pool"), "train_pool")


def test_node2vec_pair_features_ignore_order():
    features = Node2VecFeatures(np.random.default_rng(0).normal(size=(10, 4)), directed=False)
    pairs = np.array([[1, 7], [9, 2]])
    np.testing.assert_array_equal(
        features.matrix("val", pairs, "val_binary"),
        features.matrix("val", pairs[:, ::-1], "val_binary"),
    )


# --- evaluation ------------------------------------------------------------------


def test_official_hits_match_the_evaluator():
    from ogb.linkproppred import Evaluator

    rng = np.random.default_rng(0)
    positives, negatives = rng.normal(1.0, size=500), rng.normal(size=5000)
    evaluator = Evaluator(name="ogbl-collab")
    expected = evaluator.eval({"y_pred_pos": positives, "y_pred_neg": negatives})["hits@50"]
    found = protocols.official_hits(positives, negatives, [20, 50, 100])
    assert found[50] == expected
    assert found[20] <= found[50] <= found[100]


def test_hits_of_random_scores_are_about_zero():
    rng = np.random.default_rng(1)
    found = protocols.official_hits(rng.random(50_000), rng.random(100_000), [50])
    assert found[50] < 0.005


def test_hits_count_ties_against_the_model():
    assert protocols.official_hits(np.ones(10), np.ones(100), [50])[50] == 0.0
    assert protocols.official_hits(np.full(10, 2.0), np.ones(100), [50])[50] == 1.0


class _PairHash:
    """A deterministic scorer: any scores will do."""

    def score(self, split, pairs, setname):
        return (pairs.min(axis=1) * 31 + pairs.max(axis=1)) % 997 / 997


def test_official_protocol_uses_the_official_negatives(splits):
    rows = protocols.evaluate_ogb_official(_PairHash(), "test", splits)
    labels, scores = protocols.binary_scores(_PairHash(), "test", splits)
    assert (labels == 0).sum() == splits.test_neg.size(1) == 202  # the invalid ones too
    expected = protocols.official_hits(scores[labels == 1], scores[labels == 0], [20, 50, 100])
    assert [row["value"] for row in rows] == list(expected.values())
    assert {row["n"] for row in rows} == {splits.test_pos.size(1)}
    assert {(row["protocol"], row["bucket"]) for row in rows} == {("ogb_official", "all")}


def test_binary_protocol_leaves_out_invalid_negatives(workspace, splits):
    rows = protocols.evaluate(_PairHash(), "test", splits, workspace().eval)
    found = {(r["protocol"], r["bucket"], r["metric"]): r for r in rows}
    total = splits.test_pos.size(1) + splits.test_neg.size(1)
    assert found["binary", "all", "roc_auc"]["n"] == total - 2
    assert found["binary", "warm", "roc_auc"]["n"] <= total - 2
    for bucket in ("mixed", "cold"):
        row = found["binary", bucket, "roc_auc"]
        assert row["n"] == int((splits.buckets["test_binary"]["bucket"] == bucket).sum())
        if row["n"] == 0:
            assert np.isnan(row["value"])
    assert ("ranking", "all", "mrr") in found
    assert ("ogb_official", "all", "hits@50") in found


def test_connected_report(raw, splits):
    report = protocols.connected_report(splits)
    graph = _pair_set(splits.val_mp)
    connected = [(min(u, v), max(u, v)) in graph for u, v in raw.valid_pos.t().tolist()]
    assert report.loc["pos_connected", "val"] == sum(connected) == 60
    assert report.loc["neg_connected", "val"] == 1
    # One connected negative is fewer than 50, so every connected positive is a hit.
    assert report.loc["hits@50 of 'connected'", "val"] == pytest.approx(np.mean(connected))


@pytest.mark.parametrize(
    "name", ["val/binary/roc_auc", "val/ogb_official/hits@x", "test/ogb_official/hits@50"]
)
def test_unknown_selection_metrics_are_refused(name):
    with pytest.raises(ValueError, match="selected on"):
        protocols.selection_k(name)


def test_selection_k():
    assert protocols.selection_k("val/ranking/mrr") is None
    assert protocols.selection_k("val/ogb_official/hits@50") == 50


# --- models ----------------------------------------------------------------------


@pytest.mark.parametrize("model", ["graphsage", "gatv2"])
def test_undirected_encoder(workspace, splits, model):
    cfg = workspace(model=model)
    arch = train_gnn.architecture(cfg.model)
    network = train_gnn.build_model(arch, 6, 0).eval()
    x = torch.randn(N, 6)
    with torch.no_grad():
        z = network.encoder(x, splits.val_mp)
        ignored = network.encoder(x, splits.val_mp, splits.val_mp[:, :3])
        chunked = network.encoder.inference(x, splits.val_mp, chunk_size=41)
    assert not network.encoder.directional
    assert torch.equal(z, ignored)
    torch.testing.assert_close(z, chunked)
    parts = {name.split(".")[1] for name, _ in network.encoder.convs.named_parameters()}
    assert parts == {"conv", "lin_root"}


def test_a_checkpoint_of_spec_06_still_builds():
    cfg = load_cfg(["data=fb_tiny", "model=graphsage"])
    arch = train_gnn.architecture(cfg.model)
    del arch["directional"], arch["decoder"]["symmetric"]
    network = train_gnn.build_model(arch, 6, 0)
    assert network.encoder.directional
    assert not network.decoder.symmetric


@pytest.mark.parametrize("model", ["graphsage", "gatv2"])
@pytest.mark.parametrize("heuristics", [False, True])
def test_gnn_run(workspace, model, heuristics):
    cfg = workspace(f"use_heuristics={heuristics}", model=model)
    experiment = train.prepare_gnn(cfg)
    fit = train.fit_gnn(experiment)
    assert fit.result.select_metric == "val/ogb_official/hits@50"
    history = fit.result.history
    assert fit.result.best_value == history["val/ogb_official/hits@50"].max()
    assert np.isnan(fit.result.val_mrr)
    found = {(r["protocol"], r["bucket"], r["metric"]): r["value"] for r in fit.val_rows}
    assert found["ogb_official", "all", "hits@50"] == pytest.approx(fit.result.best_value)
    pairs = experiment.store.set_pairs("val_binary")
    scores = fit.scorer.score("val", pairs, "val_binary")
    np.testing.assert_array_equal(
        scores, fit.scorer.score("val", pairs[:, ::-1].copy(), "val_binary")
    )
    rows = train.report_gnn(experiment, fit)
    assert {row["dataset"] for row in rows} == {"ogb_collab"}
    saved = train_gnn.load_checkpoint(f"{cfg.paths.artifacts}/{fit.run_id}")[2]
    assert saved["val_mrr"] is None
    assert saved["val_score"] == pytest.approx(fit.result.best_value)


def test_the_all_row(workspace):
    outcome = train.run(workspace("data.ogb.train_supervision=all", model="graphsage"))
    assert {row["dataset"] for row in outcome["rows"]} == {"ogb_collab+all"}
    assert outcome["select_metric"] == "val/ogb_official/hits@50"


@needs_sampling
def test_neighbor_mode_on_an_undirected_graph(workspace):
    cfg = workspace("trainer.mode=neighbor", "trainer.max_epochs=1", model="graphsage")
    fit = train.fit_gnn(train.prepare_gnn(cfg))
    assert np.isfinite(fit.result.best_value)


def test_an_interrupted_run_continues(workspace, tmp_path):
    def run(epochs, folder):
        cfg = workspace(
            f"trainer.max_epochs={epochs}",
            f"trainer.checkpoint.dir='{folder}'",
            "use_heuristics=true",
            model="graphsage",
        )
        return train.fit_gnn(train.prepare_gnn(cfg)).result

    whole = run(4, tmp_path / "whole")
    run(2, tmp_path / "parts")
    (saved,) = (tmp_path / "parts").iterdir()
    assert saved.name.startswith("ogb_collab-graphsage-h-seed42-")
    resumed = run(4, tmp_path / "parts")
    columns = ["epoch", "train/loss", "val/ogb_official/hits@50"]
    pd.testing.assert_frame_equal(resumed.history[columns], whole.history[columns])
    for name, value in whole.model.state_dict().items():
        torch.testing.assert_close(resumed.model.state_dict()[name], value)


@pytest.mark.parametrize("classifier", ["rf", "xgb", "mlp"])
def test_heuristic_run(workspace, classifier):
    overrides = [f"model.classifier={classifier}"]
    if classifier == "mlp":
        overrides.append("+model.mlp.fixed.max_iter=10")
    if classifier == "rf":
        overrides.append("model.rf.search.n_estimators.high=110")
    cfg = workspace(*overrides)
    experiment = train.prepare_heuristic(cfg)
    fit = train.fit_heuristic(experiment)
    table = fit.search.table()
    assert fit.search.metric == "val_hits@50"
    assert table.loc[0, "val_hits@50"] == table["val_hits@50"].max()
    assert len(experiment.validation.binary()[1]) == len(experiment.validation.y_binary) - 2
    found = {(r["protocol"], r["bucket"], r["metric"]): r["value"] for r in fit.val_rows}
    best = fit.search.best.metrics["val_hits@50"]
    assert found["ogb_official", "all", "hits@50"] == pytest.approx(best)
    pairs = experiment.store.set_pairs("test_binary")
    np.testing.assert_array_equal(
        fit.scorer.score("test", pairs, "test_binary"),
        fit.scorer.score("test", pairs[:, ::-1].copy(), "test_binary"),
    )


def test_node2vec_run_and_the_official_table(workspace):
    cfg = workspace("model.epochs=1", "model.walks_per_node=2", model="node2vec")
    outcome = train.run(cfg)
    assert outcome["val_score"] == next(
        row["value"]
        for row in outcome["rows"]
        if row["split"] == "val" and row["metric"] == "hits@50"
    )
    table = compare.official_table(load_results(outcome["results_file"]))
    assert list(table.columns) == [
        "val_hits@50",
        "test_hits@20",
        "test_hits@50",
        "test_hits@100",
        "n_val",
        "n_test",
    ]
    assert ("ogb_collab", "node2vec", "xgb", False, 42) in table.index


# --- the real data ---------------------------------------------------------------


@pytest.mark.network
def test_ogbl_collab_matches_the_documented_sizes():
    cfg = load_cfg(["data=ogb_collab"])
    raw = load_ogb.load_ogb(cfg.data.ogb_name, cfg.paths.ogb)
    assert raw.load_path == "safe_globals"
    assert raw.num_nodes == 235_868
    assert raw.x.shape == (235_868, 128)
    edges = raw.train_edge.size(1) + raw.valid_pos.size(1) + raw.test_pos.size(1)
    assert edges == 1_285_465
    assert int(raw.train_year.max()) == 2017
    assert raw.valid_year.unique().tolist() == [2018]
    assert raw.test_year.unique().tolist() == [2019]
    assert raw.valid_neg.shape == raw.test_neg.shape == (2, 100_000)


# --- comparing and importing results ---------------------------------------------


def test_recorded_runs_are_found_by_configuration(workspace):
    cfg = workspace("model.epochs=1", "model.walks_per_node=2", "seed=7", model="node2vec")
    assert compare.recorded_run(load_results(cfg.eval.results_file), cfg) is None
    outcome = train.run(cfg)
    results = load_results(cfg.eval.results_file)
    assert compare.recorded_run(results, cfg) == outcome["run_id"]
    other = workspace("model.classifier=rf", "seed=7", model="node2vec")
    assert compare.recorded_run(results, other) is None

    reference = pd.DataFrame(
        [
            {
                "rank": 3,
                "method": "published",
                "test_hits50": 2.0,
                "test_std": 0.01,
                "valid_hits50": 0.5,
                "n_entries": 31,
                "retrieved": "2026-11-28",
            }
        ]
    )
    table = compare.leaderboard_comparison(results, reference)
    assert table.loc[0, "method"] == "published"
    assert any("node2vec (xgb) [ogb_collab]" == method for method in table["method"])


def test_import_results_adds_only_new_runs(tmp_path):
    rows = [
        {name: "x" for name in results_schema.COLUMNS}
        | {
            "run_id": run_id,
            "git_dirty": False,
            "use_heuristics": False,
            "use_node_features": True,
            "split": "val",
            "protocol": "ogb_official",
            "bucket": "all",
            "metric": "hits@50",
            "value": 0.5,
            "n": 10,
            "seed": 42,
        }
        for run_id in ("a", "b")
    ]
    here, there = tmp_path / "here.csv", tmp_path / "there.csv"
    results_schema.append_results(rows[:1], here)
    results_schema.append_results(rows, there)
    assert results_schema.import_results(there, here) == 1
    assert results_schema.import_results(there, here) == 0
    assert load_results(here)["run_id"].tolist() == ["a", "b"]
    assert load_results(here)["git_dirty"].tolist() == [False, False]
    with pytest.raises(FileNotFoundError):
        results_schema.import_results(tmp_path / "missing.csv", here)


def test_the_leaderboard_reference_is_complete(repo_root):
    reference = pd.read_csv(repo_root / "results" / "ogb_leaderboard_reference.csv")
    assert {"method", "test_hits50", "test_std", "valid_hits50", "source", "retrieved"} <= set(
        reference.columns
    )
    assert {"GraphSAGE (val as input)", "Node2vec"} <= set(reference["method"])
    assert reference["test_hits50"].between(0, 1).all()


def test_new_plots(splits):
    years = splits.meta["years"]
    assert plots.plot_edge_years(years).axes
    with pytest.raises(ValueError, match="no years"):
        plots.plot_edge_years({"train": {}})
