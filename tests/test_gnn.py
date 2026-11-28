"""Spec 06: the directional GNN encoder, the decoder, training and the GNN experiment."""

import dataclasses
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from synthetic import config_factory
from torch_geometric.nn import DirGNNConv, SAGEConv

from fblp import train
from fblp.config import load_cfg
from fblp.data.build import build_link_splits
from fblp.data.negatives import contains, draw_training_rows, edge_keys, pair_keys
from fblp.eval import metrics
from fblp.eval.protocols import ranking_ranks
from fblp.eval.results import load_results
from fblp.features.store import FeatureStore
from fblp.models import classical, train_gnn
from fblp.models.decoder import HeuristicScaler, LinkDecoder
from fblp.models.gnn import DirectionalConv, GNNEncoder, IndexAddMean, make_conv
from fblp.utils.env import get_capabilities
from fblp.utils.seed import seed_everything

CONVS = ("sage", "gatv2")
GNNS = train.GNN_MODELS
needs_sampling = pytest.mark.skipif(
    not get_capabilities()["neighbor_sampling_available"],
    reason="neighbour sampling needs pyg-lib or torch-sparse",
)
# Short, CPU-only runs.
QUICK = [
    "device=cpu",
    "trainer.max_epochs=3",
    "trainer.full_batch.label_batch_size=256",
    "trainer.neighbor.batch_size=128",
    "trainer.neighbor.eval_chunk_size=37",
    "model.hidden_dim=16",
    "model.decoder.hidden_dim=16",
]


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    make = config_factory(tmp_path_factory.mktemp("gnn"))

    def quick(*overrides: str, model: str = "graphsage"):
        return make(*QUICK, *overrides, model=model)

    return quick


@pytest.fixture(scope="module")
def experiment(workspace):
    return train.prepare_gnn(workspace("use_heuristics=true"))


def toy_graph(num_nodes: int = 30, num_edges: int = 90, seed: int = 0) -> torch.Tensor:
    """A random directed graph whose last three nodes have no edges."""
    generator = torch.Generator().manual_seed(seed)
    edges = torch.randint(0, num_nodes - 3, (2, num_edges), generator=generator)
    return torch.unique(edges[:, edges[0] != edges[1]], dim=1)


# --- the directional convolution -------------------------------------------------


@pytest.mark.parametrize("alpha", [0.5, 0.3, 1.0])
def test_directional_conv_matches_dir_gnn_conv(alpha):
    torch.manual_seed(0)
    edges, x = toy_graph(), torch.randn(30, 5)
    # PyG weights the reversed direction with its alpha, hence 1 - alpha.
    reference = DirGNNConv(SAGEConv(5, 7, aggr="mean", root_weight=False), alpha=1 - alpha)
    ours = DirectionalConv(SAGEConv(5, 7, aggr=IndexAddMean(), root_weight=False), 5, 7, alpha)
    ours.conv_in.load_state_dict(reference.conv_in.state_dict())
    ours.conv_out.load_state_dict(reference.conv_out.state_dict())
    ours.lin_root.load_state_dict(reference.lin.state_dict())

    expected = reference(x, edges)
    torch.testing.assert_close(ours(x, edges), expected)
    torch.testing.assert_close(ours(x, edges, edges.flip(0)), expected)


def test_directional_conv_separates_the_directions():
    torch.manual_seed(0)
    conv = DirectionalConv(make_conv("sage", 4, 1, 0.0), 4, 4, alpha=1.0)  # in-neighbours only
    x = torch.randn(3, 4)
    edges = torch.tensor([[0], [1]])  # 0 -> 1
    out = conv(x, edges)
    changed = x.clone()
    changed[0] += 1

    # Node 1 hears its in-neighbour 0; node 2 hears nobody.
    assert not torch.allclose(conv(changed, edges)[1], out[1])
    torch.testing.assert_close(conv(changed, edges)[2], out[2])
    changed = x.clone()
    changed[1] += 1
    torch.testing.assert_close(conv(changed, edges)[0], out[0])  # 1 is only an out-neighbour


def test_conv_rejects_bad_settings():
    with pytest.raises(ValueError, match="multiple of heads"):
        make_conv("gatv2", 10, 4, 0.1)
    with pytest.raises(ValueError, match="Unknown model.conv"):
        make_conv("gcn", 8, 1, 0.0)
    with pytest.raises(ValueError, match="alpha"):
        DirectionalConv(make_conv("sage", 4, 1, 0.0), 4, 4, alpha=1.5)
    conv = DirectionalConv(make_conv("sage", 4, 1, 0.0), 4, 4)
    with pytest.raises(ValueError, match="both edge sets"):
        conv((torch.randn(3, 4), torch.randn(2, 4)), torch.tensor([[0], [1]]))


def test_attention_keeps_the_width():
    conv = make_conv("gatv2", 64, 4, 0.1)
    assert conv.heads == 4 and conv.out_channels == 16 and not conv.add_self_loops
    layer = DirectionalConv(conv, 64, 64)
    assert layer(torch.randn(30, 64), toy_graph()).shape == (30, 64)
    assert layer.conv_in.att is not layer.conv_out.att
    assert not torch.equal(layer.conv_in.att, layer.conv_out.att)  # initialised separately


# --- encoder and decoder ---------------------------------------------------------


@pytest.mark.parametrize("n_heuristics", [0, 6])
@pytest.mark.parametrize("conv", CONVS)
def test_encoder_and_decoder_shapes(conv, n_heuristics):
    torch.manual_seed(0)
    edges, x = toy_graph(), torch.randn(30, 5)
    encoder = GNNEncoder(5, conv, hidden_dim=16, num_layers=2)
    decoder = LinkDecoder(16, n_heuristics, hidden_dim=8)
    z = encoder(x, edges)
    h = torch.randn(4, n_heuristics) if n_heuristics else None
    logits = decoder(z[:4], z[4:8], h)

    assert z.shape == (30, 16) and logits.shape == (4,)
    assert torch.isfinite(z).all()  # isolated nodes too
    logits.sum().backward()
    assert all(p.grad is not None for p in decoder.parameters())


def test_decoder_is_asymmetric():
    torch.manual_seed(0)
    decoder = LinkDecoder(8).eval()
    source, destination = torch.randn(20, 8), torch.randn(20, 8)

    assert not torch.allclose(decoder(source, destination), decoder(destination, source))


def test_decoder_variants_differ_only_in_the_heuristics():
    without, with_h = LinkDecoder(8, 0), LinkDecoder(8, 5)

    assert [type(m) for m in without.mlp] == [type(m) for m in with_h.mlp]
    assert with_h.mlp[0].in_features - without.mlp[0].in_features == 5
    with pytest.raises(ValueError, match="takes 5 heuristics, got 0"):
        with_h(torch.randn(2, 8), torch.randn(2, 8))
    with pytest.raises(ValueError, match="takes 0 heuristics"):
        without(torch.randn(2, 8), torch.randn(2, 8), torch.randn(2, 5))


@pytest.mark.parametrize("chunk_size", [1, 7, 100])
@pytest.mark.parametrize("conv", CONVS)
def test_chunked_inference_equals_the_full_pass(conv, chunk_size):
    torch.manual_seed(0)
    edges, x = toy_graph(), torch.randn(30, 5)
    encoder = GNNEncoder(5, conv, hidden_dim=16, num_layers=2).eval()
    with torch.no_grad():
        expected = encoder(x, edges)

    torch.testing.assert_close(encoder.inference(x, edges, chunk_size), expected)
    with pytest.raises(ValueError, match="chunk_size"):
        encoder.inference(x, edges, 0)


def test_heuristic_scaler():
    x = np.array([[0.0, -1.0], [3.0, 0.0], [20.0, 1.0]])
    scaler = HeuristicScaler(["count", "signed"], ["count", "left_out"]).fit(x)
    scaled = scaler.transform(x)

    assert scaler.log1p_columns == ["count"] and scaled.dtype == np.float32
    expected = np.log1p(x[:, 0])
    assert scaled[:, 0] == pytest.approx((expected - expected.mean()) / expected.std(), rel=1e-6)
    assert scaled.mean(axis=0) == pytest.approx([0, 0], abs=1e-6)
    assert x[1, 0] == 3.0  # the input is left alone
    assert np.array_equal(pickle.loads(pickle.dumps(scaler)).transform(x), scaled)
    with pytest.raises(ValueError, match="count"):
        scaler.transform(np.array([[-1.0, 0.0]]))
    with pytest.raises(ValueError, match="Expected"):
        scaler.transform(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="isn't fitted"):
        HeuristicScaler(["a"], []).transform(np.zeros((1, 1)))


# --- the memory guard ------------------------------------------------------------


def test_attention_memory_estimate():
    assert train_gnn.attention_memory_gb(1024**3, 64, 2, 3) == 64 * 4 * 2 * 3


@pytest.mark.parametrize(
    ("model", "mode", "device", "stops"),
    [
        ("gatv2", "full_batch", "mps", True),
        ("gatv2", "full_batch", "cpu", False),
        ("gatv2", "full_batch", "cuda", False),
        ("gatv2", "neighbor", "mps", False),
        ("graphsage", "full_batch", "mps", False),
    ],
)
def test_memory_guard(model, mode, device, stops, caplog):
    cfg = load_cfg([f"model={model}", f"trainer.mode={mode}"])
    check = lambda edges: train_gnn.check_memory(cfg, edges, 100, torch.device(device))  # noqa: E731
    with caplog.at_level("INFO", logger="fblp"):
        assert check(300_000)["attention_gb"] < 8
    assert "|train_mp| = 300000, N = 100" in caplog.text
    if stops:
        with pytest.raises(RuntimeError, match="n_nodes.*trainer.mode=neighbor"):
            check(50_000_000)
    else:
        check(50_000_000)


# --- training data ---------------------------------------------------------------


def test_gnns_train_on_the_pairs_of_the_classical_models(experiment):
    splits, store, seed = experiment.splits, experiment.store, experiment.cfg.seed
    data, scaler = train_gnn.training_pairs(splits, store, seed, ["inter_followers"])
    rows, labels = draw_training_rows(splits.train_pos.size(1), splits.train_neg_pool.size(1), seed)
    x, y = classical.training_data(splits, store, seed)

    assert np.array_equal(data.pairs.numpy(), store.set_pairs("train_pool")[rows])
    assert np.array_equal(data.labels.numpy(), labels) and np.array_equal(y, labels)
    assert data.n_pos == splits.train_pos.size(1)
    assert torch.equal(data.heuristics, torch.from_numpy(scaler.transform(x)))
    # The scaler is fitted on the whole pool, not only on the drawn pairs.
    pool = store.link_features("train", store.set_pairs("train_pool"), "train_pool")
    assert scaler.transform(pool.to_numpy()).mean(axis=0) == pytest.approx(0, abs=1e-4)

    bare, none = train_gnn.training_pairs(splits, store, seed, None)
    assert bare.heuristics is None and none is None and torch.equal(bare.pairs, data.pairs)


def test_full_batch_epoch_visits_every_positive_once_in_balanced_batches():
    n_pos = 10
    pairs = torch.stack([torch.arange(2 * n_pos), torch.arange(2 * n_pos)], dim=1)
    labels = torch.cat([torch.ones(n_pos), torch.zeros(n_pos)])
    data = train_gnn.TrainingPairs(pairs % 20, labels, None, n_pos)
    model = train_gnn.build_model(
        train_gnn.architecture(load_cfg(["model.hidden_dim=8"]).model), 3, 0
    )
    seen: list[torch.Tensor] = []
    graph = (torch.randn(20, 3), toy_graph(20, 40), toy_graph(20, 40).flip(0))
    train_gnn.full_batch_epoch(
        model, graph, data, lambda logits, y: seen.append(y), 8, torch.Generator().manual_seed(0)
    )

    assert [len(y) for y in seen] == [8, 8, 4]
    assert all(y.mean() == 0.5 for y in seen) and sum(y.sum() for y in seen) == n_pos


@needs_sampling
def test_neighbor_batches_keep_directions_and_row_numbers(experiment):
    splits, store = experiment.splits, experiment.store
    data, _ = train_gnn.training_pairs(splits, store, 42, ["inter_followers"])
    settings = load_cfg(["trainer.neighbor.batch_size=64"]).trainer.neighbor
    x = store.node_features("train")
    seed_everything(0)
    loader = train_gnn.neighbor_loader(x, splits.train_mp, data, settings)
    known = edge_keys(splits.train_mp, splits.num_nodes)
    seen = []
    for batch in loader:
        rows = batch.input_id
        seen.append(rows)
        ids = batch.n_id
        # Each batch pair is the training pair its input_id points to, with its label.
        assert torch.equal(ids[batch.edge_label_index].t(), data.pairs[rows])
        assert torch.equal(batch.edge_label, data.labels[rows])
        src, dst = ids[batch.edge_index].numpy()
        flag = batch.edge_direction.numpy()
        assert set(np.unique(flag)) <= {0, 1}
        # 0: the message follows a training edge; 1: it runs against one.
        forward = pair_keys(src[flag == 0], dst[flag == 0], splits.num_nodes)
        backward = pair_keys(dst[flag == 1], src[flag == 1], splits.num_nodes)
        assert contains(known, forward).all() and contains(known, backward).all()
        assert (flag == 0).any() and (flag == 1).any()

    assert torch.equal(torch.cat(seen).sort().values, torch.arange(len(data.labels)))


# --- training --------------------------------------------------------------------

MODES = ["full_batch", pytest.param("neighbor", marks=needs_sampling)]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("model", GNNS)
def test_fit_keeps_the_best_validation_epoch(workspace, model, mode):
    experiment = train.prepare_gnn(workspace(f"trainer.mode={mode}", model=model))
    records = []
    fit = train.fit_gnn(experiment, records.append)
    result = fit.result
    history = result.history

    assert list(history.columns) == ["epoch", "train/loss", "val/ranking/mrr", "seconds"]
    assert history["epoch"].tolist() == [1, 2, 3] and len(records) == 3
    assert np.isfinite(history.to_numpy(dtype=float)).all()
    assert result.val_mrr == history["val/ranking/mrr"].max()
    assert result.best_epoch == history["epoch"][history["val/ranking/mrr"].idxmax()]
    # The model really holds the best epoch's weights.
    result.scorer.reset()
    ranks = ranking_ranks(result.scorer, "val", experiment.splits.ranking["val"])["all"]
    assert metrics.mrr(ranks) == pytest.approx(result.val_mrr)
    recorded = [r for r in fit.val_rows if r["metric"] == "mrr"]
    assert recorded[0]["value"] == pytest.approx(result.val_mrr)
    assert result.mode == mode and result.device == "cpu" and not fit.rows


def test_early_stopping(workspace):
    # Nothing is learned at a zero learning rate, so no epoch can beat the first.
    cfg = workspace("trainer.lr=0", "trainer.max_epochs=20", "trainer.patience=3")
    fit = train.fit_gnn(train.prepare_gnn(cfg))

    assert fit.result.best_epoch == 1 and len(fit.result.history) == 4


def test_the_same_seed_gives_the_same_model(workspace):
    experiment = train.prepare_gnn(workspace("use_heuristics=true"))
    first = train.fit_gnn(experiment)
    torch.rand(10)  # whatever ran in between doesn't matter
    second = train.fit_gnn(experiment)

    columns = ["train/loss", "val/ranking/mrr"]
    pd.testing.assert_frame_equal(first.result.history[columns], second.result.history[columns])


@pytest.mark.parametrize("heuristics", [False, True])
def test_fitting_reads_no_test_data(workspace, monkeypatch, heuristics):
    experiment = train.prepare_gnn(workspace(f"use_heuristics={heuristics}"))
    asked = set()
    node, link = FeatureStore.node_features, FeatureStore.link_features

    def spy_node(self, split):
        asked.add(split)
        return node(self, split)

    def spy_link(self, split, pairs, setname):
        asked.add(split)
        return link(self, split, pairs, setname)

    monkeypatch.setattr(FeatureStore, "node_features", spy_node)
    monkeypatch.setattr(FeatureStore, "link_features", spy_link)
    for name in ("test_pos", "test_neg", "test_mp"):
        monkeypatch.setattr(experiment.splits, name, None)
    monkeypatch.delitem(experiment.splits.ranking, "test")
    monkeypatch.delitem(experiment.splits.buckets, "test_binary")

    train.fit_gnn(experiment)

    assert asked == {"train", "val"}


def test_each_split_is_embedded_on_its_own_graph(experiment):
    fit = train.fit_gnn(experiment)
    scorer = fit.scorer
    val, test = scorer.embeddings("val"), scorer.embeddings("test")

    assert scorer.embeddings("val") is val  # kept until the weights change
    assert not torch.allclose(val, test)
    with torch.no_grad():
        expected = scorer.model.eval().encoder(
            experiment.store.node_features("test"), experiment.splits.test_mp
        )
    torch.testing.assert_close(test, expected)
    pairs = experiment.store.set_pairs("val_binary")
    scores = scorer.score("val", pairs, "val_binary")
    assert scores.shape == (len(pairs),) and np.isfinite(scores).all()
    assert scorer.query_scorer("val", pairs, "val_binary")(np.arange(3, 8)) == pytest.approx(
        scores[3:8], abs=1e-5
    )
    # Refused even though this set's heuristics are cached by now.
    with pytest.raises(ValueError, match="belongs to"):
        scorer.score("test", pairs, "val_binary")


def test_a_set_is_scored_on_its_own_split_only(workspace):
    fit = train.fit_gnn(train.prepare_gnn(workspace()))  # no heuristics to check the set
    pairs = fit.scorer.store.set_pairs("val_binary")

    with pytest.raises(ValueError, match="belongs to"):
        fit.scorer.score("test", pairs, "val_binary")


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("trainer.mode=minibatch", "trainer.mode"),
        ("trainer.max_epochs=0", "positive"),
        ("eval.select_metric=val/binary/roc_auc", "selected on"),
        ("model.heuristic_log1p=[no_such_feature]", "unknown features"),
    ],
)
def test_bad_trainer_settings_are_refused(workspace, override, message):
    experiment = train.prepare_gnn(workspace("use_heuristics=true", override))
    with pytest.raises(ValueError, match=message):
        train.fit_gnn(experiment)


@needs_sampling
def test_neighbor_mode_needs_a_fanout_per_layer(workspace):
    cfg = workspace("trainer.mode=neighbor", "trainer.neighbor.num_neighbors=[5]")
    with pytest.raises(ValueError, match="one entry per layer"):
        train.fit_gnn(train.prepare_gnn(cfg))


def test_prepare_wants_a_gnn(workspace):
    with pytest.raises(ValueError, match="model=graphsage or model=gatv2"):
        train.prepare_gnn(load_cfg(["model=heuristic"]))


# --- the experiment --------------------------------------------------------------


@pytest.mark.parametrize("heuristics", [False, True])
@pytest.mark.parametrize("model", GNNS)
def test_run_records_and_saves(workspace, tmp_path, model, heuristics):
    results_file = tmp_path / "results.csv"
    cfg = workspace(
        f"use_heuristics={heuristics}", f"eval.results_file='{results_file}'", model=model
    )
    outcome = train.run(cfg)
    table = load_results(results_file)

    assert len(table) == len(outcome["rows"]) and set(table["run_id"]) == {outcome["run_id"]}
    assert set(table["model"]) == {model} and set(table["classifier"]) == {"mlp_head"}
    assert (table["use_heuristics"] == heuristics).all() and table["use_node_features"].all()
    assert table["features_key"].str.len().gt(0).all()
    for split in ("val", "test"):
        rows = table[table["split"] == split]
        assert set(rows.loc[rows["protocol"] == "binary", "bucket"]) == {
            "all",
            "warm",
            "mixed",
            "cold",
            "lowdeg",
        }
        assert set(rows.loc[rows["protocol"] == "ranking", "bucket"]) == {"all"}
    assert outcome["latency_ms"] > 0 and len(outcome["history"]) == 3

    folder = Path(outcome["artifacts"])
    expected = {"model.pt", "config.yaml", "id_map.npy", "history.csv"}
    expected |= {"scaler.pkl"} if heuristics else set()
    assert {path.name for path in folder.iterdir()} == expected

    # A server can rebuild the model from the folder and get the recorded numbers.
    loaded, scaler, payload = train_gnn.load_checkpoint(folder)
    experiment = train.prepare_gnn(cfg)
    assert (scaler is not None) == heuristics and payload["data_key"]
    assert payload["node_feature_names"] == experiment.store.node_feature_names
    assert payload["node_statistics"]["mean"].shape == (loaded.encoder.input.in_features,)
    scorer = train_gnn.GNNScorer(
        loaded, experiment.splits, experiment.store, scaler, torch.device("cpu")
    )
    ranks = ranking_ranks(scorer, "test", experiment.splits.ranking["test"])["all"]
    recorded = table[(table["split"] == "test") & (table["metric"] == "mrr")]["value"]
    assert metrics.mrr(ranks) == pytest.approx(recorded.item(), abs=1e-6)


def test_a_gnn_fit_is_reported_once(workspace, tmp_path):
    results_file = tmp_path / "results.csv"
    cfg = workspace(f"eval.results_file='{results_file}'", "model.save_model=false")
    experiment = train.prepare_gnn(cfg)
    fit = train.fit_gnn(experiment)
    first = train.report_gnn(experiment, fit)
    size = results_file.stat().st_size

    assert train.report_gnn(experiment, fit) == first
    assert results_file.stat().st_size == size


# --- the correctness check on real data ------------------------------------------


@pytest.fixture(scope="module")
def tiny_train_as_val():
    """``fb_tiny`` with the training split posing as validation, for the overfit check.

    The model is then selected, and reported, on **training** MRR: each training positive
    ranked against 99 of the negatives it trains on. Nothing is cached.
    """
    cfg = load_cfg(["data=fb_tiny"])
    if not Path(cfg.paths.raw_edges).is_file():
        pytest.skip("data/train.csv isn't available")
    splits = build_link_splits(cfg)
    n_pos = splits.train_pos.size(1)
    rows, _ = draw_training_rows(n_pos, splits.train_neg_pool.size(1), cfg.seed)
    negatives = splits.train_neg_pool.t().numpy()[rows[n_pos:] - n_pos]
    positives = splits.train_pos.t().numpy()
    rng = np.random.default_rng(0)
    candidates = np.concatenate(
        [positives[:, None, :], negatives[rng.integers(0, len(negatives), (n_pos, 99))]], axis=1
    ).reshape(-1, 2)
    table = pd.DataFrame(
        {
            "query_id": np.repeat(np.arange(n_pos), 100),
            "src": candidates[:, 0],
            "cand": candidates[:, 1],
            "label": np.tile(np.r_[1, np.zeros(99, dtype=int)], n_pos),
            "neg_type": np.tile(["pos"] + ["random"] * 99, n_pos),
        }
    )
    return dataclasses.replace(
        splits,
        val_mp=splits.train_mp,
        val_pos=splits.train_pos,
        ranking={**splits.ranking, "val": table},
        cache_dir=None,
    )


@pytest.mark.parametrize(("model", "heuristics"), [("graphsage", False), ("gatv2", True)])
def test_overfits_fb_tiny(tiny_train_as_val, model, heuristics):
    cfg = load_cfg(
        [
            "data=fb_tiny",
            f"model={model}",
            f"use_heuristics={heuristics}",
            "device=cpu",
            "trainer.max_epochs=100",
            "trainer.patience=100",
            "trainer.lr=0.005",
            "trainer.weight_decay=0",
            "trainer.full_batch.label_batch_size=2048",
            "model.dropout=0",
            "model.decoder.dropout=0",
            "model.attention_dropout=0",
        ]
    )
    seed_everything(cfg.seed)
    store = FeatureStore(cfg, tiny_train_as_val)
    result = train_gnn.train_gnn(cfg, tiny_train_as_val, store)

    assert result.val_mrr > 0.9
