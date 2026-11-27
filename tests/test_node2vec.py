"""Spec 06: Node2Vec embeddings, their pair features and the Node2Vec experiment."""

from pathlib import Path

import numpy as np
import pytest
import torch
from synthetic import config_factory, random_edges

from fblp import train
from fblp.config import load_cfg
from fblp.data.build import build_link_splits
from fblp.eval import metrics
from fblp.eval.results import load_results
from fblp.features.store import FeatureStore
from fblp.models import classical, node2vec
from fblp.utils import cache
from fblp.utils.env import get_capabilities

BACKENDS = [
    pytest.param(
        "pyg",
        marks=pytest.mark.skipif(
            not get_capabilities()["pyg_random_walk_available"],
            reason="PyG random walks need pyg-lib",
        ),
    ),
    "gensim",
]
# Small and quick, on whichever backend a test picks.
SMALL = [
    "model.embedding_dim=8",
    "model.walk_length=8",
    "model.context_size=4",
    "model.walks_per_node=4",
    "model.epochs=2",
    "model.batch_size=32",
    "model.n_iter=1",
    "model.rf.search.n_estimators.low=5",
    "model.rf.search.n_estimators.high=10",
    "model.xgb.fixed.n_estimators=20",
    "model.xgb.fixed.early_stopping_rounds=5",
    "+model.mlp.fixed.max_iter=10",
]
PARAMS = node2vec.Node2VecParams(
    embedding_dim=16, walk_length=10, context_size=5, walks_per_node=10, epochs=20, batch_size=16
)


def need(backend: str) -> None:
    if backend == "gensim":
        pytest.importorskip("gensim")


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    make = config_factory(tmp_path_factory.mktemp("node2vec"))

    def small(*overrides: str, model: str = "node2vec"):
        settings = SMALL if model == "node2vec" else []
        return make(*settings, *overrides, model=model)

    return small


@pytest.fixture(scope="module")
def community_graph() -> tuple[torch.Tensor, int]:
    """Ten blocks of 20 nodes, plus five nodes without edges."""
    edges = torch.tensor(random_edges(200, 1500)).t()
    return edges, 205


# --- settings and walks ----------------------------------------------------------


def test_default_settings_follow_the_spec():
    params = node2vec.Node2VecParams.from_config(load_cfg(["model=node2vec"]).model)

    assert params == node2vec.Node2VecParams(
        embedding_dim=64,
        walk_length=20,
        context_size=10,
        walks_per_node=10,
        num_negative_samples=1,
        p=1.0,
        q=1.0,
        epochs=5,
        lr=0.01,
    )
    assert load_cfg(["model=node2vec"]).model.device == "cpu"


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"p": 0.5}, "p = q = 1"),
        ({"q": 2.0}, "p = q = 1"),
        ({"context_size": 21}, "context_size"),
        ({"epochs": 0}, "positive"),
    ],
)
def test_bad_settings_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        node2vec.Node2VecParams(**settings)


def test_backend_choice(monkeypatch):
    flags = {"pyg_random_walk_available": False}
    monkeypatch.setattr(node2vec, "get_capabilities", lambda: flags)

    assert node2vec.resolve_backend("auto") == "gensim"
    assert node2vec.resolve_backend("gensim") == "gensim"
    with pytest.raises(RuntimeError, match="pyg-lib"):
        node2vec.resolve_backend("pyg")
    with pytest.raises(ValueError, match="Unknown model.backend"):
        node2vec.resolve_backend("dgl")
    flags["pyg_random_walk_available"] = True
    assert node2vec.resolve_backend("auto") == "pyg"


def test_numpy_walks_follow_edges():
    # 0 <-> 1 <-> 2, as CSR
    rowptr, col = np.array([0, 1, 3, 4]), np.array([1, 0, 2, 1])
    starts = np.array([0, 1, 2] * 50)
    walks = node2vec.random_walks(rowptr, col, starts, 6, np.random.default_rng(0))

    assert walks.shape == (150, 6) and np.array_equal(walks[:, 0], starts)
    steps = set(zip(walks[:, :-1].ravel().tolist(), walks[:, 1:].ravel().tolist(), strict=True))
    assert steps == {(0, 1), (1, 0), (1, 2), (2, 1)}
    again = node2vec.random_walks(rowptr, col, starts, 6, np.random.default_rng(0))
    assert np.array_equal(walks, again)
    with pytest.raises(ValueError, match="without neighbours"):
        node2vec.random_walks(
            np.array([0, 1, 1]), np.array([1]), np.array([0]), 3, np.random.default_rng(0)
        )


# --- embeddings ------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_embeddings(community_graph, backend):
    need(backend)
    edges, n = community_graph
    result = node2vec.train_embeddings(edges, n, PARAMS, seed=1, backend=backend)
    z = result.z

    assert z.shape == (n, 16) and z.dtype == torch.float32 and result.backend == backend
    connected = torch.zeros(n, dtype=torch.bool)
    connected[edges.flatten()] = True
    assert result.n_active == connected.sum()
    assert (z[~connected] == 0).all() and (z[connected].abs().sum(dim=1) > 0).all()
    # Nodes of one community end up closer than nodes of different ones.
    unit = torch.nn.functional.normalize(z[:200], dim=1)
    similarity = unit @ unit.t()
    block = torch.arange(200) // 20
    same = block[:, None] == block[None, :]
    assert similarity[same].mean() > similarity[~same].mean() + 0.3
    assert len(result.losses) == (PARAMS.epochs if backend == "pyg" else 0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_embeddings_are_seeded(community_graph, backend):
    need(backend)
    edges, n = community_graph
    first, again, other = (
        node2vec.train_embeddings(edges, n, PARAMS, seed=s, backend=backend).z for s in (1, 1, 2)
    )

    torch.testing.assert_close(first, again)
    assert not torch.allclose(first, other)


@pytest.mark.parametrize("backend", BACKENDS)
def test_walks_ignore_edge_direction(backend):
    need(backend)
    star = torch.tensor([[1, 2, 3], [0, 0, 0]])  # node 0 has no out-edge
    result = node2vec.train_embeddings(star, 5, PARAMS, seed=0, backend=backend)

    assert result.n_active == 4 and (result.z[:4].abs().sum(dim=1) > 0).all()
    assert (result.z[4] == 0).all()
    with pytest.raises(ValueError, match="no edges"):
        node2vec.train_embeddings(star[:, :0], 5, PARAMS, seed=0, backend=backend)


def test_embeddings_are_trained_once(workspace, monkeypatch):
    cfg = workspace("seed=7")
    splits = build_link_splits(cfg)
    first = node2vec.build_embeddings(cfg, splits)
    calls = []
    original = node2vec.train_embeddings

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(node2vec, "train_embeddings", spy)
    # The classifier doesn't change the embeddings.
    again = node2vec.build_embeddings(workspace("seed=7", "model.classifier=rf"), splits)
    assert not calls and again.key == first.key and torch.equal(again.z, first.z)
    assert again.backend == first.backend and again.losses == first.losses

    node2vec.build_embeddings(workspace("seed=7", "model.force_rebuild=true"), splits)
    assert len(calls) == 1
    other = node2vec.build_embeddings(workspace("seed=7", "model.epochs=1"), splits)
    assert len(calls) == 2 and other.key != first.key

    # A graph that changed under the same folder isn't served from the cache.
    monkeypatch.setattr(splits, "train_mp", splits.train_mp[:, :-5])
    node2vec.build_embeddings(cfg, splits)
    assert len(calls) == 3


def test_embeddings_read_the_training_graph_only(workspace, monkeypatch):
    cfg = workspace("model.force_rebuild=true")
    splits = build_link_splits(cfg)
    for name in ("val_mp", "test_mp", "train_pos", "val_pos", "test_pos", "full"):
        monkeypatch.setattr(splits, name, None)

    assert node2vec.build_embeddings(cfg, splits).z.shape == (splits.num_nodes, 8)


# --- pair features ---------------------------------------------------------------


def test_pair_features(workspace):
    cfg = workspace("use_heuristics=true")
    splits = build_link_splits(cfg)
    store = FeatureStore(cfg, splits)
    z = torch.randn(splits.num_nodes, 3)
    plain = node2vec.Node2VecFeatures(z)
    both = node2vec.Node2VecFeatures(z, store)
    pairs = store.set_pairs("val_binary")
    x = plain.matrix("val", pairs, "val_binary")

    assert plain.feature_names[:4] == ["n2v_s_1", "n2v_s_2", "n2v_s_3", "n2v_d_1"]
    assert x.shape == (len(pairs), 9) and x.dtype == np.float32
    source, destination = z[pairs[:, 0]].numpy(), z[pairs[:, 1]].numpy()
    assert np.array_equal(x, np.hstack([source, destination, source * destination]))

    full = both.matrix("val", pairs, "val_binary")
    assert both.feature_names == plain.feature_names + store.link_feature_names
    assert full.shape == (len(pairs), 9 + len(store.link_feature_names))
    assert full[:, :9] == pytest.approx(x)
    heuristics = classical.feature_matrix(store, "val", pairs, "val_binary")
    assert np.array_equal(full[:, 9:], heuristics)
    rows = np.array([5, 1, 8])
    for features, expected in ((plain, x), (both, full)):
        assert np.array_equal(features.matrix("val", pairs, "val_binary", rows), expected[rows])
        with pytest.raises(ValueError, match="belongs to"):
            features.matrix("test", pairs, "val_binary")


def test_only_the_forest_search_differs_from_the_baseline():
    node2vec_model = load_cfg(["model=node2vec"]).model
    baseline = load_cfg(["model=heuristic"]).model

    assert node2vec_model.rf.search.max_features["values"] == ["sqrt"]
    assert baseline.rf.search.max_features["values"] == ["sqrt", 0.3]
    assert node2vec_model.n_iter == baseline.n_iter
    assert node2vec_model.xgb == baseline.xgb and node2vec_model.mlp == baseline.mlp
    assert node2vec_model.rf.fixed == baseline.rf.fixed
    others = [name for name in baseline.rf.search if name != "max_features"]
    assert all(node2vec_model.rf.search[name] == baseline.rf.search[name] for name in others)


def test_training_pairs_match_the_baseline(workspace):
    cfg = workspace("use_heuristics=true")
    experiment = train.prepare_node2vec(cfg)
    x, y = experiment.training
    baseline_x, baseline_y = classical.training_data(experiment.splits, experiment.store, cfg.seed)

    assert np.array_equal(y, baseline_y)
    assert np.array_equal(x[:, 3 * 8 :], baseline_x)  # the same pairs, row by row


# --- the experiment --------------------------------------------------------------


def test_fitting_reads_no_test_data(workspace, monkeypatch):
    experiment = train.prepare_node2vec(workspace("use_heuristics=true"))
    asked = set()
    link = FeatureStore.link_features

    def spy(self, split, pairs, setname):
        asked.add(split)
        return link(self, split, pairs, setname)

    monkeypatch.setattr(FeatureStore, "link_features", spy)
    for name in ("test_pos", "test_neg", "test_mp"):
        monkeypatch.setattr(experiment.splits, name, None)
    monkeypatch.delitem(experiment.splits.ranking, "test")
    monkeypatch.delitem(experiment.splits.buckets, "test_binary")

    for classifier in classical.CLASSIFIERS:
        train.fit_node2vec(experiment, classifier)

    assert asked == {"train", "val"}


@pytest.mark.parametrize(
    ("classifier", "heuristics"), [("rf", False), ("xgb", True), ("mlp", False), ("mlp", True)]
)
def test_run_records_and_saves(workspace, tmp_path, classifier, heuristics):
    results_file = tmp_path / "results.csv"
    cfg = workspace(
        f"model.classifier={classifier}",
        f"use_heuristics={heuristics}",
        f"eval.results_file='{results_file}'",
    )
    outcome = train.run(cfg)
    table = load_results(results_file)

    assert len(table) == len(outcome["rows"]) and set(table["run_id"]) == {outcome["run_id"]}
    assert set(table["model"]) == {"node2vec"} and set(table["classifier"]) == {classifier}
    assert (table["use_heuristics"] == heuristics).all() and not table["use_node_features"].any()
    assert table["features_key"].str.len().gt(0).all() == heuristics
    assert set(table["split"]) == {"val", "test"}
    assert set(table.loc[table["protocol"] == "ranking", "bucket"]) == {"all"}
    assert outcome["backend"] in node2vec.BACKENDS and outcome["latency_ms"] > 0

    folder = Path(outcome["artifacts"])
    expected = {"model.joblib", "embeddings.pt", "id_map.npy", "config.yaml"}
    assert {path.name for path in folder.iterdir()} == expected
    saved_cfg = (folder / "config.yaml").read_text()
    assert f"backend: {outcome['backend']}" in saved_cfg

    # The saved parts reproduce the recorded test result.
    experiment = train.prepare_node2vec(cfg)
    features = node2vec.Node2VecFeatures(
        cache.load_tensors(folder / "embeddings.pt"), experiment.store
    )
    saved = classical.load_model(folder)
    assert saved["feature_names"] == features.feature_names
    scorer = classical.ClassicalScorer(saved["estimator"], features)
    ranking = experiment.splits.ranking["test"]
    ranks, _ = metrics.query_ranks(
        ranking["query_id"].to_numpy(),
        scorer.score("test", ranking[["src", "cand"]].to_numpy(), "test_rank"),
        ranking["label"].to_numpy(),
    )
    recorded = table[(table["split"] == "test") & (table["metric"] == "mrr")]["value"]
    assert metrics.mrr(ranks) == pytest.approx(recorded.item())


def test_prepare_wants_node2vec(workspace):
    with pytest.raises(ValueError, match="model=node2vec"):
        train.prepare_node2vec(workspace(model="heuristic"))
