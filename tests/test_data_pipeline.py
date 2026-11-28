"""Tests for the data pipeline (spec 02): unit tests, then the invariants on real data.

The invariant checks use plain Python sets on purpose, so that they don't share code with
the pipeline they verify.
"""

import json
import random
import time

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import REPO_ROOT
from omegaconf import OmegaConf
from torch_geometric.data import Data

from fblp.config import load_cfg
from fblp.data import build
from fblp.data.buckets import binary_buckets, label_pairs, log_bucket_counts, node_degrees
from fblp.data.load_fb import load_fb
from fblp.data.negatives import contains, sample_random_negatives
from fblp.data.ranking import build_ranking_set, validate_ranking_set
from fblp.data.sample import graph_stats, sample_graph, snowball_sample
from fblp.data.split import EDGE_FIELDS, make_link_splits, validate_splits

FIXTURE = REPO_ROOT / "tests" / "fixtures" / "edges_20.csv"
RAW_EDGES = REPO_ROOT / "data" / "train.csv"
needs_raw_data = pytest.mark.skipif(not RAW_EDGES.is_file(), reason="needs data/train.csv")

NO_CAPS = {"train_pos": None, "val_pos": None, "test_pos": None}


# --- helpers ------------------------------------------------------------------------


def pairs(edge_index: torch.Tensor) -> list[tuple[int, int]]:
    return list(zip(*edge_index.tolist(), strict=True))


def edge_set(edge_index: torch.Tensor) -> set[tuple[int, int]]:
    return set(pairs(edge_index))


def edges(*tuples: tuple[int, int]) -> torch.Tensor:
    return torch.tensor(tuples, dtype=torch.long).T


def random_graph(num_nodes: int = 300, num_edges: int = 3000, seed: int = 0) -> Data:
    """A directed graph without self-loops or duplicate edges."""
    rng = np.random.default_rng(seed)
    chosen = set()
    while len(chosen) < num_edges:
        u, v = rng.integers(0, num_nodes, size=2).tolist()
        if u != v:
            chosen.add((u, v))
    return Data(edge_index=edges(*sorted(chosen)), num_nodes=num_nodes)


def split_cfg(**overrides):
    values = {"num_val": 0.1, "num_test": 0.2, "disjoint_train_ratio": 0.3, "seed": 0}
    return OmegaConf.create({**values, **overrides})


def assert_split_invariants(splits) -> None:
    """Acceptance criteria 1-4 of spec 02, brute force."""
    full = edge_set(splits.full)
    positives = {s: edge_set(splits.pos(s)) for s in ("train", "val", "test")}
    for name, pos in positives.items():
        assert not pos & edge_set(splits.mp(name)), f"{name} supervision edge in its graph"
        assert len(pos) == splits.pos(name).size(1), f"duplicate {name} positives"
        assert pos <= full
        assert edge_set(splits.mp(name)) <= full
    assert not positives["train"] & positives["val"]
    assert not positives["train"] & positives["test"]
    assert not positives["val"] & positives["test"]
    # A later feature graph may hold earlier supervision edges, never later ones.
    assert not edge_set(splits.train_mp) & (positives["val"] | positives["test"])
    assert not edge_set(splits.val_mp) & positives["test"]
    for negatives in (splits.train_neg_pool, splits.val_neg, splits.test_neg):
        found = pairs(negatives)
        assert not set(found) & full
        assert all(u != v for u, v in found)


def assert_ranking_invariants(table: pd.DataFrame, full: torch.Tensor, n_neg: int) -> None:
    """Acceptance criteria 4 and 5 of spec 02, brute force."""
    known = edge_set(full)
    for _, query in table.groupby("query_id"):
        assert len(query) == n_neg + 1
        assert query["label"].sum() == 1
        assert query["cand"].is_unique
        assert query["src"].nunique() == 1
        for src, cand, label, neg_type in query[["src", "cand", "label", "neg_type"]].itertuples(
            index=False
        ):
            assert (neg_type == "pos") == (label == 1)
            assert ((src, cand) in known) == (label == 1)
            assert src != cand


def assert_buckets_match_brute_force(splits) -> None:
    """Acceptance criterion 6 of spec 02."""
    names = {0: "warm", 1: "mixed", 2: "cold"}
    for split in ("val", "test"):
        degree: dict[int, int] = {}
        for u, v in pairs(splits.mp(split)):
            degree[u] = degree.get(u, 0) + 1
            degree[v] = degree.get(v, 0) + 1

        binary = splits.buckets[f"{split}_binary"]
        expected_pairs = pairs(splits.pos(split)) + pairs(splits.neg(split))
        assert list(zip(binary["src"], binary["dst"], strict=True)) == expected_pairs
        n_pos = splits.pos(split).size(1)
        assert binary["label"].tolist() == [1] * n_pos + [0] * (len(binary) - n_pos)

        ranked = splits.buckets[f"{split}_rank"]
        positives = splits.ranking[split].query("label == 1")
        assert ranked["query_id"].tolist() == positives["query_id"].tolist()
        assert ranked["src"].tolist() == positives["src"].tolist()
        assert ranked["dst"].tolist() == positives["cand"].tolist()
        n_hard = splits.ranking[split].query("neg_type == 'hard'").groupby("query_id").size()
        assert ranked["n_hard_actual"].tolist() == [
            n_hard.get(query, 0) for query in ranked["query_id"]
        ]

        for table in (binary, ranked):
            for row in table.itertuples(index=False):
                d_src, d_dst = degree.get(row.src, 0), degree.get(row.dst, 0)
                assert (row.deg_src, row.deg_dst) == (d_src, d_dst)
                assert row.min_deg == min(d_src, d_dst)
                assert row.bucket == names[(d_src == 0) + (d_dst == 0)]


def assert_same_edges(first, second) -> None:
    for name in EDGE_FIELDS:
        assert torch.equal(getattr(first, name), getattr(second, name)), name


def assert_same_splits(first, second) -> None:
    assert first.num_nodes == second.num_nodes
    assert_same_edges(first, second)
    for attribute in ("ranking", "buckets"):
        for key, table in getattr(first, attribute).items():
            pd.testing.assert_frame_equal(table, getattr(second, attribute)[key])
    np.testing.assert_array_equal(first.raw_ids, second.raw_ids)


# --- loading ------------------------------------------------------------------------


def test_load_fb_cleans_and_remaps():
    loaded = load_fb(FIXTURE)
    raw = pd.read_csv(FIXTURE)
    expected = []
    for u, v in raw.itertuples(index=False):
        if u != v and (u, v) not in expected:
            expected.append((u, v))

    assert len(expected) == 20
    assert (loaded.n_self_loops, loaded.n_duplicates) == (2, 2)
    edge_index = loaded.data.edge_index
    assert edge_index.dtype == torch.long
    # Direction and file order are preserved.
    assert [tuple(row) for row in loaded.inv_map[edge_index.numpy()].T.tolist()] == expected
    # 99 only occurs in a self-loop, so it isn't a node.
    assert loaded.inv_map.tolist() == [10, 20, 35, 41, 50, 60, 70, 80, 90]
    assert loaded.data.num_nodes == 9
    assert loaded.id_map[loaded.inv_map].tolist() == list(range(9))
    assert (loaded.id_map == -1).sum() == loaded.id_map.size - 9


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("a,b\n1,2\n", "header"),
        ("source_node,destination_node\n1,-2\n", "negative"),
        ("source_node,destination_node\n1,\n", "integer"),
        ("source_node,destination_node\n1,1\n", "no edges"),
    ],
)
def test_load_fb_rejects_bad_input(tmp_path, content, message):
    path = tmp_path / "edges.csv"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        load_fb(path)


# --- sampling -----------------------------------------------------------------------


def test_snowball_is_induced_directed_and_bounded():
    graph = random_graph()
    sampled, nodes = snowball_sample(graph, n_nodes=80, n_seeds=5, max_neighbors=4, seed=1)
    assert sampled.num_nodes == nodes.size == 80
    assert np.all(np.diff(nodes) > 0)
    chosen = set(nodes.tolist())
    induced = {(u, v) for u, v in edge_set(graph.edge_index) if u in chosen and v in chosen}
    assert edge_set(torch.from_numpy(nodes)[sampled.edge_index]) == induced


def test_snowball_is_deterministic():
    graph = random_graph()
    first, first_nodes = snowball_sample(graph, 80, 5, 4, seed=1)
    second, second_nodes = snowball_sample(graph, 80, 5, 4, seed=1)
    _, other_nodes = snowball_sample(graph, 80, 5, 4, seed=2)
    assert torch.equal(first.edge_index, second.edge_index)
    np.testing.assert_array_equal(first_nodes, second_nodes)
    assert not np.array_equal(first_nodes, other_nodes)


@pytest.mark.parametrize("seed", range(10))
def test_snowball_caps_expanded_neighbours(seed):
    star = Data(edge_index=edges(*[(0, leaf) for leaf in range(1, 50)]), num_nodes=50)
    _, nodes = snowball_sample(star, n_nodes=50, n_seeds=1, max_neighbors=1, seed=seed)
    assert 2 <= nodes.size <= 3  # a seed leaf, the hub and at most one more leaf


def test_snowball_stops_when_nothing_is_reachable(caplog):
    graph = Data(edge_index=edges((0, 1), (2, 3)), num_nodes=4)
    _, nodes = snowball_sample(graph, n_nodes=4, n_seeds=1, max_neighbors=5, seed=0)
    assert nodes.size == 2
    assert "ran out of reachable nodes" in caplog.text


def test_sample_graph_none_keeps_the_graph():
    graph = random_graph()
    sampled, nodes = sample_graph(graph, OmegaConf.create({"mode": "none"}))
    assert sampled is graph
    np.testing.assert_array_equal(nodes, np.arange(graph.num_nodes))
    with pytest.raises(ValueError, match="Unknown graph_sample.mode"):
        sample_graph(graph, OmegaConf.create({"mode": "forest_fire"}))


def test_graph_stats():
    stats = graph_stats(edges((0, 1), (1, 0), (1, 2)), num_nodes=4)
    assert stats == {"num_nodes": 4, "num_edges": 3, "mean_degree": 1.5, "isolated_share": 0.25}


# --- negatives ----------------------------------------------------------------------


def test_contains():
    keys = np.array([2, 5, 9])
    assert contains(keys, np.array([0, 2, 5, 6, 9, 10])).tolist() == [0, 1, 1, 0, 1, 0]
    assert contains(np.array([], dtype=np.int64), np.array([1, 2])).tolist() == [0, 0]


def test_random_negatives_avoid_excluded_pairs_and_self_loops():
    graph = random_graph(num_nodes=40, num_edges=700)
    negatives = sample_random_negatives(40, graph.edge_index, 2000, seed=3)
    assert negatives.shape == (2, 2000)
    assert not edge_set(negatives) & edge_set(graph.edge_index)
    assert bool((negatives[0] != negatives[1]).all())
    assert torch.equal(negatives, sample_random_negatives(40, graph.edge_index, 2000, seed=3))
    assert not torch.equal(negatives, sample_random_negatives(40, graph.edge_index, 2000, seed=4))


def test_random_negatives_allow_reverse_edges():
    # Every ordered pair of 3 nodes except 1->0 is excluded.
    exclude = edges((0, 1), (0, 2), (1, 2), (2, 0), (2, 1))
    assert edge_set(sample_random_negatives(3, exclude, 20, seed=0)) == {(1, 0)}


def test_random_negatives_fail_on_a_complete_graph():
    complete = edges((0, 1), (1, 0))
    with pytest.raises(ValueError, match="no non-edges"):
        sample_random_negatives(2, complete, 1, seed=0)
    assert sample_random_negatives(2, complete, 0, seed=0).shape == (2, 0)


# --- split --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def graph() -> Data:
    return random_graph()


def test_split_sizes_and_invariants(graph):
    splits = make_link_splits(graph, split_cfg(), NO_CAPS, 5.0, seed=0)
    assert_split_invariants(splits)
    assert splits.train_mp.size(1) + splits.train_pos.size(1) == 2100  # 70% of 3000
    assert splits.train_pos.size(1) == 630  # 30% of the training edges
    assert (splits.val_pos.size(1), splits.val_neg.size(1)) == (300, 300)
    assert (splits.test_pos.size(1), splits.test_neg.size(1)) == (600, 600)
    assert splits.train_neg_pool.size(1) == 5 * 630
    # The feature graphs grow by exactly the earlier splits' edges.
    assert edge_set(splits.val_mp) == edge_set(splits.train_mp) | edge_set(splits.train_pos)
    assert edge_set(splits.test_mp) == edge_set(splits.val_mp) | edge_set(splits.val_pos)
    assert edge_set(splits.full) == edge_set(splits.test_mp) | edge_set(splits.test_pos)


@pytest.mark.parametrize(("ratio", "n_supervision"), [(0.1, 210), (0.5, 1050), (0.8, 1680)])
def test_disjoint_train_ratio_is_configurable(graph, ratio, n_supervision):
    splits = make_link_splits(graph, split_cfg(disjoint_train_ratio=ratio), NO_CAPS, 1.0, seed=0)
    assert splits.train_pos.size(1) == n_supervision
    assert splits.train_mp.size(1) == 2100 - n_supervision
    assert_split_invariants(splits)


@pytest.mark.parametrize("ratio", [0, 0.0, 1.0, 5, -0.1])
def test_leaking_or_invalid_disjoint_ratio_is_rejected(graph, ratio):
    with pytest.raises(ValueError, match="disjoint_train_ratio"):
        make_link_splits(graph, split_cfg(disjoint_train_ratio=ratio), NO_CAPS, 5.0, seed=0)


def test_label_caps_scale_negatives_and_keep_graphs(graph):
    uncapped = make_link_splits(graph, split_cfg(), NO_CAPS, 2.0, seed=0)
    caps = {"train_pos": 100, "val_pos": 50, "test_pos": 10_000}
    capped = make_link_splits(graph, split_cfg(), caps, 2.0, seed=0)
    assert capped.train_pos.size(1) == 100
    assert capped.train_neg_pool.size(1) == 200
    assert (capped.val_pos.size(1), capped.val_neg.size(1)) == (50, 50)
    assert (capped.test_pos.size(1), capped.test_neg.size(1)) == (600, 600)
    for name in ("train_mp", "val_mp", "test_mp"):
        assert torch.equal(getattr(capped, name), getattr(uncapped, name))
    for name in ("train_pos", "val_pos", "val_neg"):
        assert edge_set(getattr(capped, name)) <= edge_set(getattr(uncapped, name))
    assert_split_invariants(capped)


def test_split_is_seeded_and_leaves_global_rngs_alone(graph):
    random.seed(11)
    torch.manual_seed(11)
    expected = random.random(), torch.rand(1).item()
    random.seed(11)
    torch.manual_seed(11)
    first = make_link_splits(graph, split_cfg(seed=5), NO_CAPS, 5.0, seed=0)
    assert (random.random(), torch.rand(1).item()) == expected
    second = make_link_splits(graph, split_cfg(seed=5), NO_CAPS, 5.0, seed=0)
    assert_same_edges(first, second)
    other = make_link_splits(graph, split_cfg(seed=6), NO_CAPS, 5.0, seed=0)
    assert not torch.equal(first.test_pos, other.test_pos)


@pytest.mark.parametrize(
    ("target", "source", "message"),
    [
        ("train_mp", "train_pos", "train_pos overlaps train_mp"),
        ("val_pos", "train_pos", "overlaps"),
        ("train_neg_pool", "test_pos", "Invalid train negatives"),
        ("test_neg", "full", "Invalid test negatives"),
    ],
)
def test_validate_splits_catches_leakage(graph, target, source, message):
    splits = make_link_splits(graph, split_cfg(), NO_CAPS, 1.0, seed=0)
    leaked = torch.cat([getattr(splits, target), getattr(splits, source)[:, :1]], dim=1)
    setattr(splits, target, leaked)
    with pytest.raises(ValueError, match=message):
        validate_splits(splits)


# --- ranking ------------------------------------------------------------------------

# Feature graph: 0->1->2, 3->0, 3->4, 5->1. Node 6 follows nobody.
MP = edges((0, 1), (1, 2), (3, 0), (3, 4), (5, 1), (1, 8))
# Full graph adds the positives (0->7, 6->0) and the future edge 0->8.
FULL = torch.cat([MP, edges((0, 7), (6, 0), (0, 8))], dim=1)


def ranking(pos, mode="out", n_neg=10, hard_frac=0.5, num_nodes=30, seed=0):
    return build_ranking_set(
        pos, MP, FULL, num_nodes, 100, n_neg, hard_frac, mode, walks_per_hard=50, seed=seed
    )


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("out", {2}),  # followees of followees; 8 is excluded as a known edge
        ("both", {2, 4, 5}),  # also 0<-3->4 and 0->1<-5
    ],
)
def test_two_hop_negatives_follow_the_mode(mode, expected):
    table, queries = ranking(edges((0, 7)), mode=mode)
    assert set(table.query("neg_type == 'hard'")["cand"]) == expected
    assert queries["n_hard_actual"].tolist() == [len(expected)]
    assert_ranking_invariants(table, FULL, n_neg=10)
    validate_ranking_set(table, FULL, 30, 10)


def test_ranking_fills_up_with_random_negatives():
    table, queries = ranking(edges((6, 0)))  # source 6 has no out-edges in the feature graph
    assert queries["n_hard_actual"].tolist() == [0]
    assert (table["neg_type"] == "random").sum() == 10
    assert_ranking_invariants(table, FULL, n_neg=10)


def test_ranking_respects_the_hard_quota():
    graph = random_graph()
    table, queries = build_ranking_set(
        graph.edge_index[:, :50],
        graph.edge_index,
        graph.edge_index,
        graph.num_nodes,
        n_queries=20,
        n_neg=9,
        hard_frac=0.5,
        two_hop_mode="out",
        walks_per_hard=20,
        seed=0,
    )
    assert len(queries) == 20
    assert queries["n_hard_actual"].max() == 4  # floor(0.5 * 9)
    assert_ranking_invariants(table, graph.edge_index, n_neg=9)
    out_edges = edge_set(graph.edge_index)
    for row in table.query("neg_type == 'hard'").itertuples(index=False):
        assert any((row.src, u) in out_edges and (u, row.cand) in out_edges for u in range(300))


def test_ranking_is_seeded():
    first, _ = ranking(edges((0, 7), (6, 0)), seed=1)
    second, _ = ranking(edges((0, 7), (6, 0)), seed=1)
    other, _ = ranking(edges((0, 7), (6, 0)), seed=2)
    pd.testing.assert_frame_equal(first, second)
    assert not first["cand"].equals(other["cand"])


def test_ranking_rejects_bad_arguments():
    with pytest.raises(ValueError, match="two_hop_mode"):
        ranking(edges((0, 7)), mode="in")
    with pytest.raises(ValueError, match="can be negatives"):
        ranking(edges((0, 7)), num_nodes=9)


def test_validate_ranking_set_catches_duplicates():
    table, _ = ranking(edges((0, 7)))
    table.loc[2, "cand"] = table.loc[3, "cand"]
    with pytest.raises(ValueError, match="twice"):
        validate_ranking_set(table, FULL, 30, 10)


# --- buckets ------------------------------------------------------------------------


def test_bucket_labels():
    degrees = node_degrees(edges((0, 1), (1, 0), (1, 2)), num_nodes=5)
    assert degrees.tolist() == [2, 3, 1, 0, 0]
    table = label_pairs(np.array([0, 0, 3, 3]), np.array([1, 3, 2, 4]), degrees)
    assert table["bucket"].tolist() == ["warm", "mixed", "mixed", "cold"]
    assert table["min_deg"].tolist() == [2, 0, 0, 0]


def test_small_buckets_are_reported(caplog):
    degrees = np.array([1, 1, 0, 0])
    table = binary_buckets(edges((0, 1), (0, 2)), edges((2, 3)), degrees)
    counts = log_bucket_counts("val_binary", table, min_positives=2)
    assert counts == {"warm": 1, "mixed": 1, "cold": 0}  # negatives aren't counted
    assert "only 0 positives in the cold bucket" in caplog.text


# --- build and cache ----------------------------------------------------------------


@pytest.fixture
def small_cfg(tmp_path):
    """A config that builds a 300-node synthetic graph into a temporary cache."""
    raw = tmp_path / "edges.csv"
    edge_index = random_graph().edge_index.numpy() * 3 + 7  # non-contiguous raw IDs
    pd.DataFrame({"source_node": edge_index[0], "destination_node": edge_index[1]}).to_csv(
        raw, index=False
    )

    def make(*overrides: str):
        return load_cfg(
            [
                "data=fb_tiny",
                "data.graph_sample.n_nodes=200",
                "data.graph_sample.n_seeds=5",
                "data.ranking.n_neg=10",
                f"paths.raw_edges='{raw}'",
                f"paths.processed='{tmp_path / 'processed'}'",
                *overrides,
            ]
        )

    return make


def test_build_writes_the_cache(small_cfg):
    cfg = small_cfg()
    splits = build.build_link_splits(cfg)
    assert splits.cache_dir.parent.name == "fb"
    assert splits.cache_dir.name == build.data_cache_key(cfg.data)
    expected = {"splits.pt", "meta.json", "id_map.npy", "inv_map.npy"}
    expected |= {f"ranking_{s}.parquet" for s in ("val", "test")}
    expected |= {f"buckets_{s}.parquet" for s in build.BUCKET_SETS}
    assert {path.name for path in splits.cache_dir.iterdir()} == expected

    meta = splits.meta
    assert meta["sizes"]["train_pos"] == splits.train_pos.size(1)
    assert meta["graph"]["full"]["num_nodes"] == 300
    assert meta["graph"]["sampled"]["num_nodes"] == splits.num_nodes == 200
    assert meta["build_seconds"]["total"] > 0
    assert meta["config"]["split"]["disjoint_train_ratio"] == 0.3
    assert meta["config"]["ranking"]["two_hop_mode"] == "out"

    # The saved maps lead from the sampled graph back to raw IDs, and every edge is real.
    id_map = np.load(splits.cache_dir / "id_map.npy")
    assert id_map[splits.raw_ids].tolist() == list(range(200))
    raw = pd.read_csv(cfg.paths.raw_edges)
    raw_edges = set(raw.itertuples(index=False, name=None))
    assert set(map(tuple, splits.raw_ids[splits.full.numpy()].T.tolist())) <= raw_edges

    assert_split_invariants(splits)
    for table in splits.ranking.values():
        assert_ranking_invariants(table, splits.full, n_neg=10)
    assert_buckets_match_brute_force(splits)


def test_second_build_hits_the_cache(small_cfg, monkeypatch):
    first = build.build_link_splits(small_cfg())

    def fail(*args):
        raise AssertionError("rebuilt instead of using the cache")

    monkeypatch.setattr(build, "_build", fail)
    assert_same_splits(first, build.build_link_splits(small_cfg()))


def test_force_rebuild_gives_identical_splits(small_cfg):
    first = build.build_link_splits(small_cfg())
    stamp = (first.cache_dir / "splits.pt").stat().st_mtime_ns
    second = build.build_link_splits(small_cfg("data.force_rebuild=true"))
    assert second.cache_dir == first.cache_dir  # force_rebuild isn't part of the key
    assert (second.cache_dir / "splits.pt").stat().st_mtime_ns > stamp
    assert_same_splits(first, second)


def test_config_changes_get_their_own_cache(small_cfg):
    base = build.data_cache_key(small_cfg().data)
    for override in (
        "seed=1",
        "data.split.disjoint_train_ratio=0.5",
        "data.ranking.two_hop_mode=both",
        "data.label_caps.train_pos=null",
    ):
        assert build.data_cache_key(small_cfg(override).data) != base, override
    assert build.data_cache_key(small_cfg("model=gatv2").data) == base


def test_changed_raw_file_triggers_a_rebuild(small_cfg, caplog):
    cfg = small_cfg()
    build.build_link_splits(cfg)
    with open(cfg.paths.raw_edges, "a") as handle:
        handle.write("100000,100001\n")
    splits = build.build_link_splits(cfg)
    assert "changed since" in caplog.text
    assert splits.meta["graph"]["full"]["num_nodes"] == 302


def test_incomplete_cache_is_rebuilt(small_cfg):
    first = build.build_link_splits(small_cfg())
    (first.cache_dir / "meta.json").unlink()
    assert_same_splits(first, build.build_link_splits(small_cfg()))


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError, match="unknown dataset"):
        build.build_link_splits(load_cfg(["data=fb_tiny", "data.dataset=cora"]))


def test_cli_prints_meta(small_cfg, capsys):
    cfg = small_cfg()
    build.main(
        [
            "data=fb_tiny",
            "data.graph_sample.n_nodes=200",
            "data.graph_sample.n_seeds=5",
            "data.ranking.n_neg=10",
            f"paths.raw_edges='{cfg.paths.raw_edges}'",
            f"paths.processed='{cfg.paths.processed}'",
        ]
    )
    printed = capsys.readouterr().out
    meta = json.loads(printed[: printed.rindex("Cache folder:")])
    assert meta["data_key"] == build.data_cache_key(cfg.data)


@pytest.mark.parametrize(
    ("name", "mode", "caps"),
    [
        ("fb_tiny", "snowball", (5000, 1000, 2000)),
        ("fb_sample", "snowball", (100_000, 20_000, 50_000)),
        ("fb_legacy_like", "none", (100_000, 20_000, 50_000)),
        ("fb_full", "none", (None, None, None)),
    ],
)
def test_presets(name, mode, caps):
    data = load_cfg([f"data={name}"]).data
    assert data.dataset == "fb"
    assert data.graph_sample.mode == mode
    assert tuple(data.label_caps.values()) == caps
    assert data.split.disjoint_train_ratio == 0.3
    assert data.ranking.two_hop_mode == "out"


# --- real data ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def fb_tiny(tmp_path_factory):
    processed = tmp_path_factory.mktemp("processed")
    cfg = load_cfg(["data=fb_tiny", f"paths.processed='{processed}'"])
    start = time.perf_counter()
    splits = build.build_link_splits(cfg)
    return splits, time.perf_counter() - start


@needs_raw_data
def test_fb_tiny_invariants(fb_tiny):
    splits, seconds = fb_tiny
    assert seconds < 60
    assert splits.num_nodes <= 5000
    assert splits.train_pos.size(1) <= 5000
    assert splits.val_pos.size(1) <= 1000
    assert splits.test_pos.size(1) <= 2000
    assert_split_invariants(splits)
    for split, table in splits.ranking.items():
        assert table["query_id"].nunique() == min(2000, splits.pos(split).size(1))
        assert_ranking_invariants(table, splits.full, n_neg=99)


@needs_raw_data
def test_fb_tiny_buckets_match_brute_force(fb_tiny):
    assert_buckets_match_brute_force(fb_tiny[0])


@needs_raw_data
def test_fb_tiny_hard_negatives_are_directed_two_hop(fb_tiny):
    splits = fb_tiny[0]
    for split, table in splits.ranking.items():
        out: dict[int, set[int]] = {}
        for u, v in pairs(splits.mp(split)):
            out.setdefault(u, set()).add(v)
        for row in table.query("neg_type == 'hard'").itertuples(index=False):
            assert any(row.cand in out.get(u, ()) for u in out[row.src])


@needs_raw_data
@pytest.mark.slow
def test_fb_sample_is_deterministic_cached_and_fast(tmp_path, monkeypatch):
    overrides = ["data=fb_sample", f"paths.processed='{tmp_path}'"]
    first = build.build_link_splits(load_cfg(overrides))
    assert first.meta["build_seconds"]["total"] < 600
    second = build.build_link_splits(load_cfg([*overrides, "data.force_rebuild=true"]))
    assert_same_splits(first, second)
    monkeypatch.setattr(build, "_build", lambda *args: pytest.fail("cache miss"))
    assert_same_splits(first, build.build_link_splits(load_cfg(overrides)))
    assert_split_invariants(first)
    for table in first.ranking.values():
        assert_ranking_invariants(table, first.full, n_neg=99)
    assert_buckets_match_brute_force(first)
