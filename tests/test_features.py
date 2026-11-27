"""Tests for node and link features (spec 03).

The toy graph's link features are worked out by hand below; centralities, PageRank and the
undirected counterparts are checked against networkx, which shares no code with ``fblp``.

Toy graph (directed), node 5 isolated::

    0->2  0->3  1->2  1->3  1->4  2->0  2->4  3->4  4->0

    node        0       1       2       3       4         5
    followers   {2,4}   {}      {0,1}   {0,1}   {1,2,3}   {}
    followees   {2,3}   {2,3,4} {0,4}   {4}     {0}       {}
    total deg   4       3       4       3       4         0

Pairs (none of them is an edge, as for every supervision pair):

    pair                  A(0,1) B(0,4)  C(3,0) D(1,0) E(2,3)  F(3,2)  G(0,5)
    num_followers_s       2      2       2      0      2       2       2
    num_followers_d       0      3       2      2      2       2       0
    num_followees_s       2      2       1      3      2       1       2
    num_followees_d       3      1       2      2      1       2       0
    inter_followers       -      {2}     -      -      {0,1}   {0,1}   -
    inter_followees       {2,3}  -       -      {2,3}  {4}     {4}     -
    middle nodes s->u->d  -      {2,3}   {4}    {2,4}  {0}     -       -
    follows_back          0      1       1      0      0       0       0
    shortest_path         7      2       2      2      2       3       7
    same_comp             1      1       1      1      1       1       0

F's path is 3->4->0->2; A and G have none (7 = limit 6 + 1).
adar_followee weights a common followee u by 1/ln(followers of u), adar_follower a common
follower by 1/ln(followees of u), adar_paths a middle node by 1/ln(total degree of u).
"""

import json
import logging

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import torch
from conftest import REPO_ROOT
from scipy.stats import spearmanr

from fblp.config import load_cfg
from fblp.data.build import build_link_splits
from fblp.features import build as feature_build
from fblp.features import link as link_module
from fblp.features import store as store_module
from fblp.features.graph_ops import (
    GraphParams,
    SplitGraph,
    build_adjacency,
    hits,
    katz,
    pagerank,
    ppr_pairs,
    select_anchors,
    shortest_path_pairs,
    truncated_svd,
)
from fblp.features.link import (
    LinkParams,
    build_registry,
    cold_destination_report,
    compute_link_features,
)
from fblp.features.node import (
    AnchorParams,
    choose_anchors,
    compute_node_features,
    node_feature_names,
)
from fblp.features.store import SET_SPLITS, FeatureStore, constant_columns

RAW_EDGES = REPO_ROOT / "data" / "train.csv"
needs_raw_data = pytest.mark.skipif(not RAW_EDGES.is_file(), reason="needs data/train.csv")

TOY_NODES = 6
TOY_EDGES = [(0, 2), (0, 3), (1, 2), (1, 3), (1, 4), (2, 4), (3, 4), (4, 0), (2, 0)]
TOY_PAIRS = np.array([(0, 1), (0, 4), (3, 0), (1, 0), (2, 3), (3, 2), (0, 5)])

ln2, ln3, ln4 = np.log(2), np.log(3), np.log(4)
r2, r3, r6 = np.sqrt(2), np.sqrt(3), np.sqrt(6)
WEIGHT_IN = np.array([1, 1 / 2, 1 / r3, 1 / r3, 1 / r3, 1 / r3, 1])  # 1/sqrt(1+followers of d)
WEIGHT_OUT = np.array([1 / r3, 1 / r3, 1 / r2, 1 / 2, 1 / r3, 1 / r2, 1 / r3])  # followees of s

#                       A       B               C        D        E                  F
HAND_COMPUTED = {
    "num_followers_s": [2, 2, 2, 0, 2, 2, 2],
    "num_followers_d": [0, 3, 2, 2, 2, 2, 0],
    "num_followees_s": [2, 2, 1, 3, 2, 1, 2],
    "num_followees_d": [3, 1, 2, 2, 1, 2, 0],
    "inter_followers": [0, 1, 0, 0, 2, 2, 0],
    "inter_followees": [2, 0, 0, 2, 1, 1, 0],
    "n_paths_2": [0, 2, 1, 2, 1, 0, 0],
    "jaccard_followers": [0, 1 / 4, 0, 0, 1, 1, 0],
    "jaccard_followees": [2 / 3, 0, 0, 2 / 3, 1 / 2, 1 / 2, 0],
    "cosine_followers": [0, 1 / r6, 0, 0, 1, 1, 0],
    "cosine_followees": [2 / r6, 0, 0, 2 / r6, 1 / r2, 1 / r2, 0],
    "adar_followee": [2 / ln2, 0, 0, 2 / ln2, 1 / ln3, 1 / ln3, 0],
    "adar_follower": [0, 1 / ln2, 0, 0, 1 / ln2 + 1 / ln3, 1 / ln2 + 1 / ln3, 0],
    "adar_paths": [0, 1 / ln4 + 1 / ln3, 1 / ln4, 2 / ln4, 1 / ln4, 0, 0],
    "pf_attach_followers": [0, 6, 4, 0, 4, 4, 0],
    "pf_attach_followees": [6, 2, 2, 6, 2, 2, 0],
    "follows_back": [0, 1, 1, 0, 0, 0, 0],
    "shortest_path": [7, 2, 2, 2, 2, 3, 7],
    "sp_unreachable": [1, 0, 0, 0, 0, 0, 1],
    "same_comp": [1, 1, 1, 1, 1, 1, 0],
    "weight_in": WEIGHT_IN,
    "weight_out": WEIGHT_OUT,
    "weight_f1": WEIGHT_IN + WEIGHT_OUT,
    "weight_f2": WEIGHT_IN * WEIGHT_OUT,
    "weight_f3": 2 * WEIGHT_IN + WEIGHT_OUT,
    "weight_f4": WEIGHT_IN + 2 * WEIGHT_OUT,
}


def edge_tensor(edge_list) -> torch.Tensor:
    return torch.tensor(edge_list, dtype=torch.long).T


def nx_graph(edge_list, num_nodes: int) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(range(num_nodes))
    graph.add_edges_from(edge_list)
    return graph


def random_edges(num_nodes: int, num_edges: int, seed: int = 0) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    chosen: set[tuple[int, int]] = set()
    while len(chosen) < num_edges:
        u, v = rng.integers(0, num_nodes, size=2).tolist()
        if u != v:
            chosen.add((u, v))
    return sorted(chosen)


@pytest.fixture
def toy() -> SplitGraph:
    return SplitGraph(edge_tensor(TOY_EDGES), TOY_NODES)


@pytest.fixture
def toy_nx() -> nx.DiGraph:
    return nx_graph(TOY_EDGES, TOY_NODES)


@pytest.fixture(scope="module")
def link_names() -> list[str]:
    return list(load_cfg().link_features.features)


@pytest.fixture
def toy_table(toy, link_names) -> pd.DataFrame:
    return compute_link_features(toy, TOY_PAIRS, link_names)[0]


# --- registry -----------------------------------------------------------------------


def test_default_config_lists_every_directed_graph_feature(link_names):
    registry = build_registry(6)
    shared = [f.name for f in registry if not f.directed_only]
    undirected_only = {"deg_s", "deg_d", "cn", "jaccard", "cosine", "adamic_adar", "ra", "pa"}
    expected = {f.name for f in registry if f.directed_only} | set(shared) - undirected_only
    assert set(link_names) == expected
    assert len(link_names) == 60


def test_undirected_subset():
    names = set(build_registry(6).names(directed=False))
    expected = {"cn", "jaccard", "cosine", "adamic_adar", "ra", "pa", "deg_s", "deg_d"}
    expected |= {"shortest_path", "sp_unreachable", "same_comp", "ppr_s_d", "svd_dot"}
    expected |= {"page_rank_s", "page_rank_d", "katz_s", "katz_d"}
    expected |= {f"svd_{a}_{b}_{k}" for a in "uv" for b in "sd" for k in range(1, 7)}
    assert names == expected


def test_registry_entries_and_errors():
    registry = build_registry(2)
    assert registry["follows_back"].directed_only
    assert registry["follows_back"].family == "reciprocity"
    assert "svd_u_s_2" in registry and "svd_u_s_3" not in registry
    with pytest.raises(ValueError, match="Unknown link features"):
        registry.select(["nope"])
    with pytest.raises(ValueError, match="repeats"):
        registry.select(["cn", "cn"])
    with pytest.raises(ValueError, match="already registered"):
        registry.add(registry["cn"])


# --- link features on the toy graph -------------------------------------------------


@pytest.mark.parametrize("name", list(HAND_COMPUTED))
def test_toy_feature_matches_hand_computation(toy_table, name):
    np.testing.assert_allclose(toy_table[name], HAND_COMPUTED[name], rtol=1e-6)


def test_toy_columns_and_types(toy_table, link_names):
    assert list(toy_table.columns) == link_names
    assert (toy_table.dtypes == np.float32).all()
    assert len(toy_table) == len(TOY_PAIRS)


def test_toy_ppr_matches_networkx(toy_table, toy_nx):
    expected = [
        nx.pagerank(toy_nx, alpha=0.85, personalization={s: 1.0}, tol=1e-12, max_iter=1000)[d]
        for s, d in TOY_PAIRS.tolist()
    ]
    np.testing.assert_allclose(toy_table["ppr_s_d"], expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize(("column", "end"), [("s", 0), ("d", 1)])
def test_toy_centralities_match_networkx(toy_table, toy_nx, column, end):
    nodes = TOY_PAIRS[:, end]
    hubs, authorities = nx.hits(toy_nx, max_iter=1000, tol=1e-12)
    references = {
        "page_rank": nx.pagerank(toy_nx, alpha=0.85, tol=1e-12, max_iter=1000),
        "katz": nx.katz_centrality(toy_nx, alpha=0.005, beta=1.0, tol=1e-12),
        "hubs": hubs,
        "authorities": authorities,
    }
    for name, reference in references.items():
        np.testing.assert_allclose(
            toy_table[f"{name}_{column}"],
            [reference[n] for n in nodes],
            rtol=0,
            atol=1e-6,
            err_msg=name,
        )


def test_toy_svd_features(toy, toy_table):
    adjacency = nx.to_numpy_array(nx_graph(TOY_EDGES, TOY_NODES))
    u, s, v = toy.svd
    assert np.all(np.diff(s) <= 0)
    np.testing.assert_allclose(s, np.linalg.svd(adjacency, compute_uv=False), atol=1e-12)
    np.testing.assert_allclose(u @ np.diag(s) @ v.T, adjacency, atol=1e-12)
    for side, matrix in (("u", u), ("v", v)):
        for end, column in (("s", 0), ("d", 1)):
            for k in range(6):
                np.testing.assert_allclose(
                    toy_table[f"svd_{side}_{end}_{k + 1}"],
                    matrix[TOY_PAIRS[:, column], k],
                    atol=1e-6,
                )
    # The toy matrix has rank below 6, so the reconstruction is exact: no pair is an edge.
    np.testing.assert_allclose(toy_table["svd_dot"], 0, atol=1e-6)
    edges = compute_link_features(toy, np.array(TOY_EDGES), ["svd_dot"])[0]
    np.testing.assert_allclose(edges["svd_dot"], 1, atol=1e-6)


def test_path_limit(toy):
    table = compute_link_features(
        toy, TOY_PAIRS, ["shortest_path", "sp_unreachable"], params=LinkParams(path_limit=2)
    )[0]
    assert table["shortest_path"].tolist() == [3, 2, 2, 2, 2, 3, 3]
    assert table["sp_unreachable"].tolist() == [1, 0, 0, 0, 0, 1, 1]


def test_undirected_counterparts_match_networkx(toy_nx):
    graph = toy_nx.to_undirected()
    both = sorted({(u, v) for a, b in graph.edges for u, v in ((a, b), (b, a))})
    split = SplitGraph(edge_tensor(both), TOY_NODES)
    pairs = [(0, 1), (0, 4), (3, 0), (2, 3), (1, 0), (0, 5)]
    names = ["deg_s", "deg_d", "cn", "jaccard", "cosine", "adamic_adar", "ra", "pa"]
    table = compute_link_features(split, np.array(pairs), names)[0]

    common = [len(list(nx.common_neighbors(graph, s, d))) for s, d in pairs]
    degrees = [(graph.degree[s], graph.degree[d]) for s, d in pairs]
    assert table["deg_s"].tolist() == [a for a, _ in degrees]
    assert table["deg_d"].tolist() == [b for _, b in degrees]
    assert table["cn"].tolist() == common
    cosine = [c / np.sqrt(a * b) if a * b else 0 for c, (a, b) in zip(common, degrees, strict=True)]
    np.testing.assert_allclose(table["cosine"], cosine, rtol=1e-6)
    for name, scorer in (
        ("jaccard", nx.jaccard_coefficient),
        ("adamic_adar", nx.adamic_adar_index),
        ("ra", nx.resource_allocation_index),
        ("pa", nx.preferential_attachment),
    ):
        expected = [score for _, _, score in scorer(graph, pairs)]
        np.testing.assert_allclose(table[name], expected, rtol=1e-6, err_msg=name)


def test_chunking_and_batching_do_not_change_values(link_names):
    graph = SplitGraph(edge_tensor(random_edges(200, 900)), 200)
    pairs = np.random.default_rng(1).integers(0, 200, size=(500, 2))
    whole, timings = compute_link_features(graph, pairs, link_names)
    small = LinkParams(chunk_size=7, ppr_batch_size=3, path_batch_size=5, num_threads=4)
    pieces, _ = compute_link_features(graph, pairs, link_names, params=small)
    pd.testing.assert_frame_equal(whole, pieces, check_exact=False, atol=1e-6, rtol=1e-6)
    assert set(timings) == {f.family for f in build_registry(6).select(link_names)}


def test_column_order_follows_the_names(toy):
    table = compute_link_features(toy, TOY_PAIRS, ["ppr_s_d", "num_followers_s"])[0]
    assert list(table.columns) == ["ppr_s_d", "num_followers_s"]
    assert table["num_followers_s"].tolist() == HAND_COMPUTED["num_followers_s"]


def test_no_pairs(toy, link_names):
    table = compute_link_features(toy, np.empty((0, 2), dtype=np.int64), link_names)[0]
    assert table.shape == (0, 60)


@pytest.mark.parametrize(
    "pairs", [np.array([0, 1]), np.array([[0, 6]]), np.array([[-1, 0]]), np.array([[0.0, 1.0]])]
)
def test_bad_pairs_are_rejected(toy, pairs):
    with pytest.raises(ValueError, match="pairs"):
        compute_link_features(toy, pairs, ["follows_back"])


def test_graph_without_edges(link_names):
    graph = SplitGraph(torch.empty((2, 0), dtype=torch.long), 4)
    table = compute_link_features(graph, np.array([[0, 1], [2, 3]]), link_names)[0]
    assert table["shortest_path"].tolist() == [7, 7]
    assert table["ppr_s_d"].tolist() == [0, 0]
    assert table["svd_dot"].tolist() == [0, 0]
    assert table["hubs_s"].tolist() == [0, 0]


def test_cold_destination_report():
    train_mp = edge_tensor([(0, 1), (2, 1)])
    test_mp = edge_tensor([(0, 1), (2, 1), (0, 2), (1, 3)])
    shares = cold_destination_report(
        train_mp, edge_tensor([(3, 1), (3, 2)]), test_mp, edge_tensor([(3, 2), (3, 4)]), 5, seed=0
    )
    assert shares["train"] == 0.5  # node 2 has no follower in train_mp
    assert shares["test"] == 0.5  # node 4 has none in test_mp
    assert shares["test_matched"] >= shares["test"]  # thinning can only remove followers


# --- graph operations ---------------------------------------------------------------


def test_pagerank_and_katz_match_networkx():
    edges = random_edges(150, 400)
    adjacency = build_adjacency(edge_tensor(edges), 150)
    graph = nx_graph(edges, 150)
    expected = nx.pagerank(graph, alpha=0.85, tol=1e-12, max_iter=1000)
    np.testing.assert_allclose(pagerank(adjacency), [expected[n] for n in range(150)], atol=1e-9)

    scores, alpha = katz(adjacency, alpha=0.005)
    assert alpha == 0.005
    expected = nx.katz_centrality(graph, alpha=0.005, beta=1.0, tol=1e-12)
    np.testing.assert_allclose(
        scores / np.linalg.norm(scores), [expected[n] for n in range(150)], atol=1e-9
    )


def test_katz_lowers_alpha_until_it_converges(caplog):
    complete = [(u, v) for u in range(10) for v in range(10) if u != v]  # lambda_max = 9
    adjacency = build_adjacency(edge_tensor(complete), 10)
    with caplog.at_level(logging.WARNING):
        scores, alpha = katz(adjacency, alpha=0.5)
    assert alpha == 0.0625  # the first halving below 1/9
    assert "doesn't converge" in caplog.text
    np.testing.assert_allclose(scores, 1 / (1 - 9 * alpha), rtol=1e-6)
    with pytest.raises(ValueError, match="positive"):
        katz(adjacency, alpha=0)


def test_later_splits_start_from_the_training_katz_alpha():
    complete = [(u, v) for u in range(10) for v in range(10) if u != v]
    train = SplitGraph(edge_tensor(complete), 10, GraphParams(katz_alpha=0.5))
    later = SplitGraph(edge_tensor(complete[:5]), 10, GraphParams(katz_alpha=0.5), reference=train)
    assert later.katz_alpha == train.katz_alpha == 0.0625


def test_hits_matches_networkx():
    edges = random_edges(80, 500)
    hubs, authorities = hits(build_adjacency(edge_tensor(edges), 80))
    expected_hubs, expected_authorities = nx.hits(nx_graph(edges, 80), max_iter=1000, tol=1e-12)
    np.testing.assert_allclose(hubs, [expected_hubs[n] for n in range(80)], atol=1e-7)
    np.testing.assert_allclose(authorities, [expected_authorities[n] for n in range(80)], atol=1e-7)


def test_sparse_svd_matches_dense_and_is_reproducible():
    adjacency = build_adjacency(edge_tensor(random_edges(1200, 6000)), 1200)  # uses ARPACK
    u, s, v = truncated_svd(adjacency, 4)
    dense_u, dense_s, dense_vt = np.linalg.svd(adjacency.toarray())
    np.testing.assert_allclose(s, dense_s[:4], rtol=1e-8)
    rank4 = dense_u[:, :4] @ np.diag(dense_s[:4]) @ dense_vt[:4]
    np.testing.assert_allclose(u @ np.diag(s) @ v.T, rank4, atol=1e-7)
    again = truncated_svd(adjacency, 4)
    np.testing.assert_allclose(u, again[0], atol=1e-10)
    np.testing.assert_allclose(v, again[2], atol=1e-10)


def test_svd_orientation_follows_the_reference():
    adjacency = build_adjacency(edge_tensor(random_edges(60, 300)), 60)
    u, s, v = truncated_svd(adjacency, 3)
    assert all(u[np.argmax(np.abs(u[:, k])), k] > 0 for k in range(3))
    flipped = truncated_svd(adjacency, 3, reference=(-u, s, -v))
    np.testing.assert_allclose(flipped[0], -u, atol=1e-12)
    np.testing.assert_allclose(flipped[2], -v, atol=1e-12)


def test_later_splits_keep_the_training_orientation():
    edges = random_edges(300, 2400)
    train = SplitGraph(edge_tensor(edges[::2] + edges[1::4]), 300, GraphParams(svd_k=1))
    later = SplitGraph(edge_tensor(edges), 300, GraphParams(svd_k=1), reference=train)
    assert train.svd[0][:, 0] @ later.svd[0][:, 0] > 0


def test_svd_pads_missing_components():
    u, s, v = truncated_svd(build_adjacency(edge_tensor([(0, 1)]), 3), 6)
    assert u.shape == v.shape == (3, 6)
    assert s.tolist() == [1, 0, 0, 0, 0, 0]
    assert not u[:, 1:].any() and not v[:, 1:].any()


def test_ppr_and_shortest_paths_match_networkx():
    edges = random_edges(60, 100, seed=3)  # sparse: some pairs are unreachable
    adjacency = build_adjacency(edge_tensor(edges), 60)
    graph = nx_graph(edges, 60)
    pairs = np.random.default_rng(0).integers(0, 60, size=(300, 2))
    sink = next(n for n in range(60) if graph.out_degree[n] == 0)
    pairs[:2] = [[sink, sink], [sink, (sink + 1) % 60]]
    src, dst = pairs[:, 0], pairs[:, 1]

    distances = shortest_path_pairs(adjacency, src, dst, limit=4, batch_size=7)
    lengths = dict(nx.all_pairs_shortest_path_length(graph, cutoff=4))
    assert distances.tolist() == [lengths[s].get(d, 5) for s, d in pairs.tolist()]
    assert distances[:2].tolist() == [0, 5]

    scores = ppr_pairs(adjacency, src, dst, max_iter=100, batch_size=7, n_threads=2)
    exact = {
        s: nx.pagerank(graph, alpha=0.85, personalization={s: 1.0}, tol=1e-12, max_iter=1000)
        for s in set(src.tolist())
    }
    np.testing.assert_allclose(scores, [exact[s][d] for s, d in pairs.tolist()], atol=1e-5)
    assert scores[:2].tolist() == [1, 0]


def test_select_anchors():
    scores = np.array([0.1, 0.5, 0.2, 0.5])
    assert select_anchors(scores, 3).tolist() == [1, 3, 2]
    with pytest.raises(ValueError, match="anchors"):
        select_anchors(scores, 5)


# --- node features ------------------------------------------------------------------


def toy_node_table(toy: SplitGraph, k: int = 2):
    enabled = list(load_cfg().node_features.features)
    params = AnchorParams(n_anchors=k)
    anchors = choose_anchors(toy, params)
    return compute_node_features(toy, enabled, anchors, params)[0], anchors


def test_node_feature_names():
    cfg = load_cfg().node_features
    names = node_feature_names(cfg.features, cfg.anchor_ppr.n_anchors)
    assert len(names) == 19
    assert names[-8:] == [f"anchor_ppr_{i}" for i in range(1, 9)]
    with pytest.raises(ValueError, match="Unknown node features"):
        node_feature_names(["degree"], 8)
    with pytest.raises(ValueError, match="repeats"):
        node_feature_names(["katz", "katz"], 8)


def test_toy_node_features(toy, toy_nx):
    table, anchors = toy_node_table(toy)
    undirected = toy_nx.to_undirected()
    np.testing.assert_allclose(table["log_in_deg"], np.log1p([2, 0, 2, 2, 3, 0]))
    np.testing.assert_allclose(table["log_out_deg"], np.log1p([2, 3, 2, 1, 1, 0]))
    assert table["reciprocity"].tolist() == [0.5, 0, 0.5, 0, 0, 0]
    assert table["is_isolated"].tolist() == [0, 0, 0, 0, 0, 1]
    np.testing.assert_allclose(
        table["log_avg_nbr_deg"], np.log1p([11 / 3, 11 / 3, 11 / 3, 11 / 3, 3.5, 0])
    )
    clustering = nx.clustering(undirected)
    np.testing.assert_allclose(table["clustering"], [clustering[n] for n in range(6)])
    core = nx.core_number(undirected)
    np.testing.assert_allclose(table["core_number"], np.log1p([core[n] for n in range(6)]))

    ranks = nx.pagerank(toy_nx, alpha=0.85, tol=1e-12, max_iter=1000)
    np.testing.assert_allclose(
        table["pagerank"], np.log1p([6 * ranks[n] for n in range(6)]), atol=1e-8
    )
    hubs, authorities = nx.hits(toy_nx, max_iter=1000, tol=1e-12)
    np.testing.assert_allclose(table["hub"], np.log1p([6 * hubs[n] for n in range(6)]), atol=1e-6)
    np.testing.assert_allclose(
        table["authority"], np.log1p([6 * authorities[n] for n in range(6)]), atol=1e-6
    )
    exact = np.linalg.solve(np.eye(6) - 0.005 * nx.to_numpy_array(toy_nx).T, np.ones(6))
    np.testing.assert_allclose(table["katz"], np.log(exact), atol=1e-8)
    assert table["katz"].iloc[5] == 0

    assert anchors.tolist() == sorted(range(6), key=lambda n: (-ranks[n], n))[:2]
    for i, anchor in enumerate(anchors, start=1):
        seen = nx.pagerank(
            toy_nx, alpha=0.85, personalization={int(anchor): 1.0}, tol=1e-12, max_iter=1000
        )
        np.testing.assert_allclose(
            np.exp(table[f"anchor_ppr_{i}"]) - 1e-8, [seen[n] for n in range(6)], atol=1e-6
        )


# --- feature store ------------------------------------------------------------------


@pytest.fixture
def small(tmp_path):
    """Config factory and splits for a 300-node synthetic graph with a temporary cache."""
    raw = tmp_path / "edges.csv"
    pd.DataFrame(random_edges(300, 2000), columns=["source_node", "destination_node"]).to_csv(
        raw, index=False
    )

    def make(*overrides: str):
        return load_cfg(
            [
                "data=fb_tiny",
                "data.graph_sample.n_nodes=250",
                "data.graph_sample.n_seeds=5",
                "data.ranking.n_neg=10",
                "data.ranking.n_queries=40",
                f"paths.raw_edges='{raw}'",
                f"paths.processed='{tmp_path / 'processed'}'",
                *overrides,
            ]
        )

    return make, build_link_splits(make())


def featurise_all(store: FeatureStore) -> dict:
    tables = {s: store.node_features(s) for s in ("train", "val", "test")}
    for setname, split in SET_SPLITS.items():
        tables[setname] = store.link_features(split, store.set_pairs(setname), setname)
    return tables


def assert_same_tables(first: dict, second: dict) -> None:
    for name, value in first.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, second[name], atol=1e-5, rtol=1e-5)
        else:
            pd.testing.assert_frame_equal(value, second[name], atol=1e-6, rtol=1e-6)


def forbid_computing(monkeypatch) -> None:
    for name in ("compute_node_features", "compute_link_features"):
        monkeypatch.setattr(
            store_module, name, lambda *args, **kwargs: pytest.fail("recomputed a cached table")
        )


def test_store_shapes_and_standardisation(small):
    make, splits = small
    store = FeatureStore(make(), splits)
    tables = featurise_all(store)
    for split in ("train", "val", "test"):
        x = tables[split]
        assert x.shape == (splits.num_nodes, 19) and x.dtype == torch.float32
        assert torch.isfinite(x).all()
    mean, std = tables["train"].mean(dim=0), tables["train"].std(dim=0, correction=0)
    torch.testing.assert_close(mean, torch.zeros(19), atol=1e-5, rtol=0)
    varying = std > 0
    torch.testing.assert_close(std[varying], torch.ones(int(varying.sum())), atol=1e-4, rtol=0)
    # Validation is scaled with the training statistics, not its own.
    assert tables["val"].mean(dim=0).abs().max() > 1e-3
    raw_val, _ = compute_node_features(
        store._graph("val"),
        list(make().node_features.features),
        np.array(store.meta["anchors"]),
        store._anchor_params,
    )
    train = store._node_payload("train")
    expected = (torch.from_numpy(raw_val.to_numpy().copy()) - train["mean"]) / train["std"]
    torch.testing.assert_close(tables["val"], expected.float())

    expected_anchors = choose_anchors(store._graph("train"), store._anchor_params)
    assert store.meta["anchors"] == expected_anchors.tolist()
    assert len(tables["train_pool"]) == splits.train_pos.size(1) + splits.train_neg_pool.size(1)
    assert len(tables["val_rank"]) == len(splits.ranking["val"])
    assert list(tables["test_binary"].columns) == store.link_feature_names


def test_store_pairs_follow_the_split_tables(small):
    make, splits = small
    store = FeatureStore(make(), splits)
    for setname in ("val_binary", "test_binary"):
        buckets = splits.buckets[setname]
        np.testing.assert_array_equal(store.set_pairs(setname), buckets[["src", "dst"]])
    pool = store.set_pairs("train_pool")
    n_pos = splits.train_pos.size(1)
    np.testing.assert_array_equal(pool[:n_pos], splits.train_pos.numpy().T)
    np.testing.assert_array_equal(pool[n_pos:], splits.train_neg_pool.numpy().T)
    np.testing.assert_array_equal(
        store.set_pairs("test_rank"), splits.ranking["test"][["src", "cand"]]
    )
    with pytest.raises(ValueError, match="Unknown set"):
        store.set_pairs("train_binary")


def test_store_features_come_from_the_splits_own_graph(small):
    make, splits = small
    store = FeatureStore(make(), splits)
    for setname, split in SET_SPLITS.items():
        table = store.link_features(split, store.set_pairs(setname), setname)
        followers = np.bincount(splits.mp(split)[1].numpy(), minlength=splits.num_nodes)
        np.testing.assert_array_equal(
            table["num_followers_d"], followers[store.set_pairs(setname)[:, 1]]
        )
    # No supervision edge is in its feature graph, so no positive is one hop apart.
    for setname, split in (("train_pool", "train"), ("val_binary", "val")):
        table = store.link_features(split, store.set_pairs(setname), setname)
        assert (table["shortest_path"].iloc[: splits.pos(split).size(1)] >= 2).all()


def test_store_rejects_sets_of_another_split(small):
    make, splits = small
    store = FeatureStore(make(), splits)
    with pytest.raises(ValueError, match="belongs to 'test'"):
        store.link_features("train", store.set_pairs("test_binary"), "test_binary")
    with pytest.raises(ValueError, match="Unknown split"):
        store.node_features("all")


def test_store_cache_layout_and_hit(small, monkeypatch):
    make, splits = small
    store = FeatureStore(make(), splits)
    first = featurise_all(store)
    assert store.folder == splits.cache_dir / "features" / store.features_key
    expected = {"meta.json"} | {f"node_{s}.pt" for s in ("train", "val", "test")}
    expected |= {f"link_{split}_{name}.parquet" for name, split in SET_SPLITS.items()}
    assert {path.name for path in store.folder.iterdir()} == expected

    meta = json.loads((store.folder / "meta.json").read_text())
    assert meta["data_key"] == splits.meta["data_key"]
    assert meta["katz_alpha"] == {"train": 0.005, "val": 0.005, "test": 0.005}
    assert set(meta["files"]) == expected - {"meta.json"}
    assert "ppr" in meta["files"]["link_val_val_rank.parquet"]["seconds"]
    assert "anchor_ppr" in meta["files"]["node_test.pt"]["seconds"]

    forbid_computing(monkeypatch)
    assert_same_tables(first, featurise_all(FeatureStore(make(), splits)))


def test_store_recomputes_only_what_is_missing(small):
    make, splits = small
    first = featurise_all(FeatureStore(make(), splits))
    folder = FeatureStore(make(), splits).folder
    (folder / "node_val.pt").unlink()
    (folder / "link_test_test_binary.parquet").unlink()
    stamp = (folder / "node_train.pt").stat().st_mtime_ns
    assert_same_tables(first, featurise_all(FeatureStore(make(), splits)))
    assert (folder / "node_train.pt").stat().st_mtime_ns == stamp
    assert (folder / "node_val.pt").is_file()


def test_store_order_of_requests_does_not_matter(small):
    make, splits = small
    ordered = featurise_all(FeatureStore(make(), splits))
    later = FeatureStore(make("link_features.runtime.force_rebuild=true"), splits)
    table = later.link_features("test", later.set_pairs("test_binary"), "test_binary")
    pd.testing.assert_frame_equal(table, ordered["test_binary"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(later.node_features("test"), ordered["test"])


def test_store_recomputes_changed_pairs(small, caplog):
    make, splits = small
    store = FeatureStore(make(), splits)
    pairs = store.set_pairs("val_binary")
    store.link_features("val", pairs, "val_binary")
    subset = FeatureStore(make(), splits).link_features("val", pairs[:10], "val_binary")
    assert len(subset) == 10
    assert "changed" in caplog.text


def test_store_recomputes_when_the_graphs_change(small, caplog):
    make, splits = small
    FeatureStore(make(), splits).node_features("train")
    splits.train_mp = splits.train_mp[:, 1:]
    store = FeatureStore(make(), splits)
    assert store.meta["files"] == {}
    assert "graph_fingerprint changed" in caplog.text


def test_features_key(small):
    make, splits = small
    base = FeatureStore(make(), splits).features_key
    for override in (
        "link_features.runtime.chunk_size=10",
        "link_features.runtime.num_threads=2",
        "link_features.runtime.force_rebuild=true",
        "model=gatv2",
    ):
        assert FeatureStore(make(override), splits).features_key == base, override
    for override in (
        "link_features.ppr.max_iter=20",
        "link_features.shortest_path.limit=4",
        "link_features.features=[follows_back]",
        "node_features.anchor_ppr.n_anchors=4",
        "node_features.katz.alpha=0.001",
    ):
        assert FeatureStore(make(override), splits).features_key != base, override


@pytest.mark.parametrize(
    ("preset", "config", "has_ppr"),
    [
        ("fb_tiny", "link_default", True),
        ("fb_sample", "link_default", True),
        ("fb_legacy_like", "link_large", False),
        ("fb_full", "link_large", False),
    ],
)
def test_ppr_is_left_out_of_the_large_presets(small, preset, config, has_ppr):
    _, splits = small  # only the config matters here
    cfg = load_cfg([f"data={preset}"])
    assert cfg.link_features.name == config
    assert "link_features" not in cfg.data  # the data cache key must not change
    names = FeatureStore(cfg, splits).link_feature_names
    default = list(load_cfg().link_features.features)
    assert names == [n for n in default if has_ppr or n != "ppr_s_d"]


def test_command_line_beats_the_presets_link_config():
    cfg = load_cfg(["data=fb_full", "features@link_features=link_default"])
    assert cfg.link_features.name == "link_default"


def test_excluded_features_are_never_computed(small, monkeypatch):
    make, splits = small
    monkeypatch.setattr(link_module, "ppr_pairs", lambda *a, **k: pytest.fail("ran PPR"))
    store = FeatureStore(make("features@link_features=link_large"), splits)
    table = store.link_features("val", store.set_pairs("val_binary"), "val_binary")
    assert table.shape[1] == 59 and "ppr_s_d" not in table
    assert "ppr" not in store.meta["files"]["link_val_val_binary.parquet"]["seconds"]
    assert store.features_key != FeatureStore(make(), splits).features_key


def test_excluding_an_unlisted_feature_is_rejected(small):
    make, splits = small
    with pytest.raises(ValueError, match="aren't listed"):
        FeatureStore(make("+link_features.exclude=[ppr]"), splits)


def test_store_works_without_a_cache_folder(small):
    make, splits = small
    splits.cache_dir = None
    store = FeatureStore(make("node_features.anchor_ppr.n_anchors=3"), splits)
    assert store.folder is None
    assert store.node_features("val").shape == (splits.num_nodes, 14)
    assert len(store.link_features("val", store.set_pairs("val_binary"), "val_binary")) > 0


def test_constant_columns():
    table = pd.DataFrame({"zero": [0, 0], "one": [1, 1], "ok": [0, 1]})
    assert constant_columns(table) == ["zero", "one"]


def test_cli_builds_and_prints_timings(small, capsys):
    make, _ = small
    cfg = make()
    feature_build.main(
        [
            "data=fb_tiny",
            "data.graph_sample.n_nodes=250",
            "data.graph_sample.n_seeds=5",
            "data.ranking.n_neg=10",
            "data.ranking.n_queries=40",
            f"paths.raw_edges='{cfg.paths.raw_edges}'",
            f"paths.processed='{cfg.paths.processed}'",
        ]
    )
    printed = capsys.readouterr().out
    assert "Total link features" in printed
    assert "19 node features, 60 link features" in printed


# --- real data ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def fb_tiny(tmp_path_factory):
    processed = tmp_path_factory.mktemp("processed")
    cfg = load_cfg(["data=fb_tiny", f"paths.processed='{processed}'"])
    return feature_build.build_features(cfg)


@needs_raw_data
def test_fb_tiny_has_no_constant_columns(fb_tiny):
    constant = fb_tiny[1]
    assert not constant, f"constant columns: {constant}"


@needs_raw_data
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_fb_tiny_pagerank_and_katz_agree_with_networkx(fb_tiny, split):
    store = fb_tiny[0]
    splits = store.splits
    graph = nx_graph(splits.mp(split).T.tolist(), splits.num_nodes)
    ours = store._graph(split)
    references = (
        (ours.pagerank, nx.pagerank(graph, alpha=0.85, tol=1e-12, max_iter=1000)),
        (ours.katz, nx.katz_centrality(graph, alpha=ours.katz_alpha, beta=1.0, tol=1e-12)),
    )
    for scores, expected in references:
        reference = np.array([expected[n] for n in range(splits.num_nodes)])
        # Rounding keeps tied nodes tied, which floating-point noise would otherwise break.
        rho = spearmanr(scores.round(12), reference.round(12)).statistic
        assert rho > 0.999


@needs_raw_data
@pytest.mark.slow
def test_fb_sample_acceptance(tmp_path):
    cfg = load_cfg(["data=fb_sample", f"paths.processed='{tmp_path}'"])
    store, constant = feature_build.build_features(cfg)
    assert not constant, f"constant columns: {constant}"

    splits = store.splits
    shares = cold_destination_report(
        splits.train_mp,
        splits.train_pos,
        splits.test_mp,
        splits.test_pos,
        splits.num_nodes,
        cfg.seed,
    )
    train_table = store.link_features("train", store.set_pairs("train_pool"), "train_pool")
    positives = train_table["num_followers_d"].iloc[: splits.train_pos.size(1)]
    assert float((positives == 0).mean()) == pytest.approx(shares["train"])
    assert abs(shares["train"] - shares["test_matched"]) < 0.03, shares

    seconds = {"node": 0.0, "link": 0.0}
    for filename, entry in store.meta["files"].items():
        seconds[filename.split("_")[0]] += entry["total_seconds"]
    print(f"fb_sample feature seconds: {seconds}, leakage shares: {shares}")
    assert seconds["node"] < 300
    assert seconds["link"] < 1200
