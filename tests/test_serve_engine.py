"""Candidates, bundles, the recommendation engine and retrieval evaluation (spec 08)."""

import json
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from serving import RUNS

from fblp.data.build import build_link_splits
from fblp.eval.results import load_results
from fblp.features.store import FeatureStore, set_pairs
from fblp.models import classical, train_gnn
from fblp.models.node2vec import Node2VecFeatures
from fblp.serve import bundle as bundles
from fblp.serve import evaluate
from fblp.serve.candidates import CandidateGenerator
from fblp.serve.engine import EmptyBucketError, Recommender, UnknownNodeError, _Cache
from fblp.utils import cache

SETTINGS = {"two_hop": 500, "ann": 2, "popular": 2, "faiss_min_nodes": 10**9}


def _adjacency(edges, n):
    rows, cols = np.array(edges).T
    return sp.csr_array((np.ones(len(edges)), (rows, cols)), shape=(n, n))


# 0 follows 1 and 2; 1 follows 3 and 4; 2 follows 3; 5 follows 0; 6 follows 5; 7 follows 4
TOY = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 3), (5, 0), (6, 5), (7, 4)]


@pytest.fixture(scope="module")
def recommenders(serving):
    return {name: Recommender.load(folder) for name, folder in serving.full.items()}


# --- candidates ------------------------------------------------------------------


def test_two_hop_ignores_direction_and_ranks_by_paths():
    generator = CandidateGenerator(_adjacency(TOY, 8), SETTINGS)
    # two paths reach 3 (via 1 and 2); one reaches 4 (via 1) and 6 (via 5, against the arrows)
    assert generator.two_hop(0).tolist() == [3, 4, 6]
    short = CandidateGenerator(_adjacency(TOY, 8), {**SETTINGS, "two_hop": 1})
    assert short.two_hop(0).tolist() == [3]


def test_candidates_leave_out_the_source_and_its_followees():
    generator = CandidateGenerator(_adjacency(TOY, 8), {**SETTINGS, "popular": 8})
    found = generator.generate(0)
    assert found.nodes.tolist() == [3, 4, 5, 6, 7]
    assert 0 not in generator.generate(0, exclude_existing=False).nodes
    assert generator.generate(0, exclude_existing=False).nodes.tolist() == list(range(1, 8))
    labels = {int(node): found.labels(row) for row, node in enumerate(found.nodes)}
    assert labels[3] == ["2hop", "popular"]
    assert labels[7] == ["popular"]


def test_popular_candidates_are_the_most_followed():
    generator = CandidateGenerator(_adjacency(TOY, 8), SETTINGS)
    assert generator.popular.tolist() == [3, 4]  # two followers each, ties by node number


def test_fill_adds_popular_accounts_only_when_needed():
    adjacency = _adjacency(TOY, 8)
    always = CandidateGenerator(adjacency, {**SETTINGS, "popular": 8, "ann": 0})
    assert always.popular_policy == "always"  # the default, as for older bundles
    others = always.two_hop(0)
    banned = {0, 1, 2}
    usable = [node for node in others.tolist() if node not in banned]

    def fill(wanted, node=0, **more):
        settings = {**SETTINGS, "popular": 8, "ann": 0, **more}
        settings |= {"popular_policy": "fill", "min_candidates": wanted}
        return CandidateGenerator(adjacency, settings).generate(node)

    enough = fill(len(usable))
    assert enough.nodes.tolist() == sorted(usable)
    assert not enough.sources[:, 2].any()
    # One short: the most followed account that isn't a candidate or banned joins.
    topped = fill(len(usable) + 1)
    added = [n for n in always.popular.tolist() if n not in banned and n not in usable][0]
    assert topped.nodes.tolist() == sorted([*usable, added])
    assert [topped.labels(row) for row in np.flatnonzero(topped.sources[:, 2])] == [["popular"]]
    # Never beyond the popular list.
    assert fill(100, popular=1).nodes.size <= len(usable) + 1
    for node in range(8):
        everything = set(always.generate(node).nodes.tolist())
        for wanted in (1, 3, 100):
            assert set(fill(wanted, node).nodes.tolist()) <= everything


@pytest.mark.parametrize("bad", [{"popular_policy": "never"}, {"min_candidates": 0}])
def test_bad_popularity_settings(bad):
    with pytest.raises(ValueError):
        CandidateGenerator(_adjacency(TOY, 8), {**SETTINGS, **bad})


def test_embedding_neighbours_by_inner_product():
    z = np.zeros((8, 2), dtype=np.float32)
    z[0] = [1, 0]
    z[5] = z[7] = [3, 0]
    z[6] = [2, 0]
    generator = CandidateGenerator(_adjacency(TOY, 8), SETTINGS, z)
    assert generator.nearest(0).tolist() == [5, 7]
    assert generator.nearest(1).tolist() == []  # a zero embedding matches everything alike
    everyone = CandidateGenerator(_adjacency(TOY, 8), {**SETTINGS, "ann": 100}, z)
    assert len(everyone.nearest(0)) == 7
    found = generator.generate(0)
    assert found.labels(found.nodes.tolist().index(7)) == ["ann"]


@pytest.mark.skipif(find_spec("faiss") is None, reason="needs the optional extra `ann`")
def test_faiss_finds_the_same_neighbours():
    # In its own process: faiss and PyTorch each bring an OpenMP runtime on macOS.
    code = """
import numpy as np, scipy.sparse as sp
from fblp.serve.candidates import CandidateGenerator
z = np.random.default_rng(0).normal(size=(500, 8)).astype(np.float32)
a = sp.csr_array((500, 500))
s = {"two_hop": 1, "ann": 20, "popular": 1, "faiss_min_nodes": 100}
fast, slow = CandidateGenerator(a, s, z), CandidateGenerator(a, {**s, "faiss_min_nodes": 10**9}, z)
assert fast._faiss is not None and slow._faiss is None
for node in range(20):
    assert set(fast.nearest(node)) == set(slow.nearest(node))
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=300)


# --- bundles ---------------------------------------------------------------------


@pytest.mark.parametrize("name", list(RUNS))
def test_a_bundle_holds_what_its_model_needs(serving, name):
    folder = serving.full[name]
    manifest = json.loads((folder / "manifest.json").read_text())
    model = RUNS[name][0]
    assert manifest["run_id"] == serving.run_ids[name]
    assert manifest["model"] == model
    assert manifest["serve"]["graph"] == "full"
    assert manifest["metrics"]["val/ranking/mrr"] >= 0
    assert manifest["n_nodes"] == 360
    assert manifest["size_bytes"] > 0
    files = {path.name for path in folder.iterdir()}
    shared = {"manifest.json", "config.yaml", "graph.npz", "node_scores.npz", "id_map.npy"}
    assert shared | {"node_table.parquet"} <= files
    gnn = model in bundles.GNN_MODELS
    assert ("model.pt" in files) == gnn
    assert ("model.joblib" in files) == (not gnn)
    assert ("node_features.pt" in files) == gnn
    assert ("embeddings.npy" in files) == (model != "heuristic")
    assert ("scaler.pkl" in files) == (name == "gatv2-h")
    graph = cache.load_npz(folder / "graph.npz")
    assert all(array.dtype == np.int32 for array in graph.values())
    table = pd.read_parquet(folder / "node_table.parquet")
    assert table.columns.tolist() == [
        "node_id",
        "in_degree",
        "out_degree",
        "pagerank",
        "is_isolated",
    ]
    assert table["out_degree"].sum() == table["in_degree"].sum() == manifest["n_edges"]


def test_a_bundle_holds_no_local_paths(serving):
    for name in serving.full:
        for file in ("config.yaml", "manifest.json"):
            text = (serving.full[name] / file).read_text()
            assert str(serving.root) not in text
            assert str(Path.home()) not in text


def test_serving_graphs(serving):
    full = bundles.load_bundle(serving.full["heuristic-rf"])
    hidden = bundles.load_bundle(serving.test["heuristic-rf"])
    cfg = serving.configs["heuristic-rf"]
    splits = build_link_splits(cfg)
    assert full.graph.adj.nnz == splits.full.size(1)
    assert hidden.graph.adj.nnz == splits.test_mp.size(1)
    src, dst = splits.test_pos.numpy()
    assert not np.asarray(hidden.graph.adj[src, dst]).any()  # test edges stay hidden
    assert np.asarray(full.graph.adj[src, dst]).all()


def test_validation_graph_hides_validation_and_test_edges(serving, tmp_path):
    cfg = serving.configs["heuristic-rf"].copy()
    cfg.serve.graph = "val_mp"
    run_id = serving.run_ids["heuristic-rf"]
    bundle = bundles.load_bundle(bundles.build_bundle(cfg, run_id, tmp_path / "val"))
    splits = build_link_splits(cfg)
    assert bundle.graph.adj.nnz == splits.val_mp.size(1)
    for edges in (splits.val_pos, splits.test_pos):
        src, dst = edges.numpy()
        assert not np.asarray(bundle.graph.adj[src, dst]).any()


def test_bundles_without_popularity_settings_load(serving, tmp_path):
    folder = tmp_path / "old"
    shutil.copytree(serving.full["heuristic-rf"], folder)
    manifest = json.loads((folder / bundles.MANIFEST).read_text())
    for name in ("popular_policy", "min_candidates"):
        del manifest["serve"]["cand"][name]
    (folder / bundles.MANIFEST).write_text(json.dumps(manifest))
    old = Recommender.load(folder)
    assert old.generator.popular_policy == "always"
    node = old.random_node("warm", 1)
    cfg = serving.configs["heuristic-rf"].copy()
    cfg.serve.graph = "full"
    cfg.serve.cand.popular_policy = "always"
    run_id = serving.run_ids["heuristic-rf"]
    explicit = Recommender.load(bundles.build_bundle(cfg, run_id, tmp_path / "always"))
    assert old.recommend(node) == explicit.recommend(node)


def test_fill_leaves_the_fallback_unchanged(serving, tmp_path):
    cfg = serving.configs["heuristic-rf"].copy()
    cfg.serve.graph = "test_mp"
    cfg.serve.cand.popular_policy = "fill"
    run_id = serving.run_ids["heuristic-rf"]
    folder = bundles.build_bundle(cfg, run_id, tmp_path / "fill")
    filled = Recommender.load(folder)
    assert filled.generator.popular_policy == "fill"
    cfg.serve.cand.popular_policy = "always"
    always = Recommender.load(bundles.build_bundle(cfg, run_id, tmp_path / "always"))
    node = always.random_node("cold", 2)
    assert filled.recommend(node) == always.recommend(node)


def test_bundle_errors(serving, tmp_path):
    cfg = serving.configs["heuristic-rf"]
    with pytest.raises(FileNotFoundError, match="No saved run"):
        bundles.build_bundle(cfg, "no-such-run", tmp_path / "a")
    with pytest.raises(FileNotFoundError, match="No serving bundle"):
        bundles.load_bundle(tmp_path)
    with pytest.raises(SystemExit, match="run_id"):
        bundles.split_arguments(["serve.graph=full"])
    assert bundles.split_arguments(["run_id=x", "serve.graph=full"]) == (
        "x",
        ["serve.graph=full"],
    )


def test_a_bundle_refuses_other_data(serving, tmp_path):
    cfg = serving.configs["heuristic-rf"].copy()
    run_id = serving.run_ids["heuristic-rf"]
    results = load_results(cfg.eval.results_file)
    results.loc[results["run_id"] == run_id, "data_key"] = "elsewhere"
    results.to_csv(tmp_path / Path(cfg.eval.results_file).name, index=False)
    cfg.paths.results = str(tmp_path)
    with pytest.raises(ValueError, match="trained on data"):
        bundles.build_bundle(cfg, run_id, tmp_path / "bundle")


# --- the engine ------------------------------------------------------------------


@pytest.mark.parametrize("name", list(RUNS))
def test_recommendations(serving, recommenders, name):
    recommender = recommenders[name]
    node = recommender.random_node("warm", seed=3)
    index = recommender.index_of(node)
    following = set(recommender.raw_ids[recommender.generator.followees(index)].tolist())
    assert following  # otherwise the exclusion isn't tested
    candidates = recommender.generator.generate(index).nodes.size

    found = recommender.recommend(node, k=10)
    assert found.strategy == "model"
    assert found.run_id == serving.run_ids[name]
    assert len(found.items) == min(10, candidates)
    ids = [item.node_id for item in found.items]
    assert node not in ids and not following & set(ids)
    assert len(set(ids)) == len(ids)
    scores = [item.score for item in found.items]
    assert scores == sorted(scores, reverse=True)
    assert [item.rank for item in found.items] == list(range(1, len(found.items) + 1))
    assert all(item.candidate_sources and item.reasons for item in found.items)

    everything = recommender.recommend(node, k=100, exclude_existing=False)
    assert node not in {item.node_id for item in everything.items}
    again = Recommender.load(serving.full[name]).recommend(node, k=10)
    assert again == found  # the same input gives the same answer
    assert recommender.recommend(node, k=10, explain=False).items[0].reasons is None
    assert len(recommender.recommend(node, k=1).items) == 1


def test_fewer_candidates_than_asked_for(recommenders):
    recommender = recommenders["heuristic-rf"]
    node = recommender.random_node("warm", seed=1)
    index = recommender.index_of(node)
    total = recommender.generator.generate(index).nodes.size
    assert len(recommender.recommend(node, k=10_000).items) == total


def test_reasons_describe_the_pair(recommenders):
    recommender = recommenders["heuristic-rf"]
    node = recommender.random_node("warm", seed=5)
    source = recommender.index_of(node)
    adjacency = recommender.graph.adj.toarray().astype(bool)
    for explained in ("heuristic-rf", "graphsage", "node2vec"):
        for item in recommenders[explained].recommend(node, k=5).items:
            target = recommender.index_of(item.node_id)
            reasons = item.reasons
            assert reasons.common_followees == (adjacency[source] & adjacency[target]).sum()
            assert reasons.common_followers == (adjacency[:, source] & adjacency[:, target]).sum()
            assert reasons.n_paths_2 == (adjacency[source] & adjacency[:, target]).sum()
            assert reasons.follows_back == adjacency[target, source]
            if reasons.n_paths_2:
                assert reasons.shortest_path in (1, 2)


@pytest.mark.parametrize("name", list(RUNS))
def test_scores_are_the_evaluation_scores(serving, name):
    """The engine scores pairs as the evaluation did, on the same graph."""
    cfg = serving.configs[name]
    splits = build_link_splits(cfg)
    store = FeatureStore(cfg, splits)
    run = Path(cfg.paths.artifacts) / serving.run_ids[name]
    model = RUNS[name][0]
    if model in bundles.GNN_MODELS:
        network, scaler, _ = train_gnn.load_checkpoint(run)
        scorer = train_gnn.GNNScorer(network, splits, store, scaler, "cpu")
    else:
        features = store
        if model == "node2vec":
            z = cache.load_tensors(run / "embeddings.pt")
            features = Node2VecFeatures(
                z, store if "use_heuristics=true" in RUNS[name][1] else None
            )
        scorer = classical.ClassicalScorer(classical.load_model(run)["estimator"], features)
    ranking = set_pairs(splits, "test_rank")
    expected = scorer.score("test", ranking, "test_rank")[:300]
    pairs = ranking[:300]
    recommender = Recommender.load(serving.test[name])
    found = recommender.score_pairs(splits.raw_ids[pairs])
    np.testing.assert_allclose(found, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", ["heuristic-rf", "graphsage"])
def test_a_node_without_edges_gets_popular_accounts(serving, name):
    recommender = Recommender.load(serving.test[name])
    node = recommender.random_node("cold", seed=0)
    assert recommender.node_info(node).is_isolated
    found = recommender.recommend(node, k=100)
    assert found.strategy == "popularity_fallback"
    assert len(found.items) == 100
    assert all(item.score is None and item.reasons is None for item in found.items)
    assert all(item.candidate_sources == ("popular",) for item in found.items)
    assert node not in {item.node_id for item in found.items}
    followers = [recommender.node_info(item.node_id).in_degree for item in found.items]
    assert followers == sorted(followers, reverse=True)
    assert followers[0] == recommender.graph.in_degree.max()


def test_unknown_nodes_and_bad_requests(recommenders):
    recommender = recommenders["heuristic-rf"]
    for missing in (-1, 10**6, 2**70):
        with pytest.raises(UnknownNodeError, match=f"node_id {missing} not in serving graph"):
            recommender.recommend(missing)
    with pytest.raises(UnknownNodeError):
        recommender.score_pairs([[recommender.random_node("warm", seed=0), 10**6]])
    with pytest.raises(ValueError, match="shape"):
        recommender.score_pairs([1, 2])
    with pytest.raises(ValueError, match="at least 1"):
        recommender.recommend(0, k=0)


def test_the_cache(recommenders):
    recommender = recommenders["heuristic-mlp"]
    node = recommender.random_node("warm", seed=9)
    first, hit = recommender.lookup(node, k=3)
    second, again = recommender.lookup(node, k=3)
    assert (hit, again) == (False, True)
    assert second is first
    assert recommender.lookup(node, k=4)[1] is False
    small = _Cache(2)
    for key in "abc":
        small.put(key, key)
    assert small.get("a") is None and small.get("c") == "c"
    off = _Cache(0)
    off.put("a", 1)
    assert off.get("a") is None


def test_random_nodes(serving, recommenders):
    hidden = Recommender.load(serving.test["heuristic-rf"])
    for bucket, check in (("warm", lambda d: d > 0), ("lowdeg", lambda d: 0 < d <= 2)):
        node = hidden.random_node(bucket, seed=4)
        info = hidden.node_info(node)
        assert check(info.in_degree + info.out_degree)
        assert hidden.random_node(bucket, seed=4) == node
    with pytest.raises(ValueError, match="Unknown bucket"):
        hidden.random_node("hot")
    with pytest.raises(EmptyBucketError, match="cold"):
        recommenders["heuristic-rf"].random_node("cold")  # every node has an edge in `full`


def test_ego_graph(recommenders):
    recommender = recommenders["heuristic-rf"]
    center = int(np.argmax(recommender.graph.und_degree))
    node = int(recommender.raw_ids[center])
    adjacency = recommender.graph.adj.toarray().astype(bool)
    found = recommender.ego_graph(node, hops=1, max_neighbors=1000)
    roles = dict(found.nodes)
    assert roles[node] == "center"
    for other, role in roles.items():
        if other != node:
            index = recommender.index_of(other)
            follows, followed = adjacency[center, index], adjacency[index, center]
            expected = {(True, True): "mutual", (True, False): "followee"}
            assert role == expected.get((follows, followed), "follower")
    around = adjacency[center] | adjacency[:, center]
    assert len(roles) == around.sum() + 1
    assert all(adjacency[recommender.index_of(s), recommender.index_of(t)] for s, t in found.edges)
    assert not found.truncated
    small = recommender.ego_graph(node, hops=1, max_neighbors=2)
    assert len(small.nodes) == 3 and small.truncated
    wide = recommender.ego_graph(node, hops=2, max_neighbors=5)
    assert "hop2" in dict(wide.nodes).values()
    assert len(wide.nodes) <= 11
    for bad in ({"hops": 3}, {"max_neighbors": 0}):
        with pytest.raises(ValueError):
            recommender.ego_graph(node, **bad)


# --- retrieval -------------------------------------------------------------------


def test_retrieval_metrics_by_hand():
    queries = pd.DataFrame(
        {
            "degree": [5, 1],
            "n_positives": [4, 1],
            "found": [2, 0],
            "ranks": [[2, 30], []],
            "strategy": ["model", "popularity_fallback"],
            "top": [[7, 8, 9, 10], [1, 2]],
        }
    )
    rows = evaluate.retrieval_rows(queries, [10, 50], lowdeg_threshold=2)
    found = {(r["bucket"], r["metric"]): (r["value"], r["n"]) for r in rows}
    assert found["all", "candidate_recall"] == (pytest.approx(2 / 5), 5)
    assert found["all", "recall@10"] == (pytest.approx((1 / 4 + 0) / 2), 2)
    assert found["all", "recall@50"] == (pytest.approx((2 / 4 + 0) / 2), 2)
    assert found["all", "mrr"] == (pytest.approx((1 / 2 + 0) / 2), 2)
    assert found["lowdeg", "mrr"] == (0.0, 1)
    assert found["warm", "mrr"] == found["all", "mrr"]
    # The list metrics count only the sources the model served.
    assert found["all", "top3_share@10"] == (pytest.approx(3 / 4), 1)
    assert found["all", "distinct@10"] == (4.0, 1)
    assert ("lowdeg", "distinct@10") not in found
    assert {(r["split"], r["protocol"]) for r in rows} == {("test", "retrieval")}


def test_repetition_by_hand():
    lists = [[1, 2, 3], [1, 2, 4], [1, 5, 6], list(range(100, 120))]
    found = dict(evaluate.repetition(lists))
    # 1 appears three times, 2 twice, then any one other: 6 of 19 places (10 per list).
    assert found["top3_share@10"] == pytest.approx(6 / 19)
    assert found["distinct@10"] == 16
    assert evaluate.repetition([]) == []


def test_retrieval_evaluation_records_rows(serving):
    cfg = serving.configs["heuristic-rf"].copy()
    cfg.serve.retrieval.n_queries = 40
    run_id = serving.run_ids["heuristic-rf"]
    outcome = evaluate.evaluate_retrieval(cfg, run_id)
    assert cfg.serve.graph == "full"  # the caller's config is left alone
    assert len(outcome["queries"]) == 40
    assert outcome["bundle"].name == f"{run_id}-test_mp"
    rows = load_results(outcome["results_file"])
    assert cfg.serve.cand.popular_policy == "fill"  # the default (spec 08, Amendment A)
    rows = rows[(rows["protocol"] == "retrieval_fill") & (rows["run_id"] == run_id)]
    assert set(rows["metric"]) == {
        "candidate_recall",
        "recall@10",
        "recall@50",
        "mrr",
        "top3_share@10",
        "distinct@10",
    }
    assert set(rows["split"]) >= {"test"}
    assert {"all", "warm"} <= set(rows["bucket"])
    values = rows[rows["bucket"] == "all"].set_index("metric")["value"]
    assert 0 <= values["recall@10"] <= values["recall@50"] <= 1
    assert 0 <= values["candidate_recall"] <= 1
    splits = build_link_splits(cfg)
    sources = outcome["queries"]["source"]
    assert set(sources) <= set(splits.test_pos[0].tolist())


@pytest.mark.parametrize(
    ("policy", "protocol"), [("always", "retrieval"), ("fill", "retrieval_fill")]
)
def test_validation_retrieval(serving, policy, protocol):
    cfg = serving.configs["node2vec"].copy()
    cfg.serve.retrieval.n_queries = 30
    cfg.serve.retrieval.split = "val"
    cfg.serve.cand.popular_policy = policy
    run_id = serving.run_ids["node2vec"]
    outcome = evaluate.evaluate_retrieval(cfg, run_id)
    assert outcome["bundle"].name == f"{run_id}-val_mp"
    assert {(r["split"], r["protocol"]) for r in outcome["rows"]} == {("val", protocol)}
    splits = build_link_splits(cfg)
    assert set(outcome["queries"]["source"]) <= set(splits.val_pos[0].tolist())
    graph = bundles.load_bundle(outcome["bundle"]).graph
    assert graph.adj.nnz == splits.val_mp.size(1)


def test_unknown_retrieval_split(serving):
    cfg = serving.configs["heuristic-rf"].copy()
    cfg.serve.retrieval.split = "train"
    with pytest.raises(ValueError, match="retrieval.split"):
        evaluate.evaluate_retrieval(cfg, serving.run_ids["heuristic-rf"])
