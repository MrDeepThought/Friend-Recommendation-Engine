"""The engine and the feature store describe the same pairs on the same graph alike (spec 08)."""

import numpy as np
import pandas as pd
import pytest
import torch

from fblp.data.build import build_link_splits
from fblp.features.link import compute_link_features
from fblp.features.store import FeatureStore, set_pairs
from fblp.serve.bundle import load_bundle
from fblp.serve.engine import Recommender


@pytest.fixture(scope="module")
def store(serving):
    cfg = serving.configs["heuristic-rf"]
    return FeatureStore(cfg, build_link_splits(cfg))


@pytest.mark.parametrize("setname", ["test_rank", "test_binary"])
def test_engine_features_equal_the_feature_store(serving, store, setname):
    pairs = set_pairs(store.splits, setname)
    recommender = Recommender.load(serving.test["heuristic-rf"])
    features = recommender._request_features()
    found = features.link_features("test", pairs, "test_rank")
    pd.testing.assert_frame_equal(
        found, store.link_features("test", pairs, setname), check_exact=True
    )


def test_a_bundle_restores_the_graph_scores(serving, store):
    bundle = load_bundle(serving.test["heuristic-rf"])
    computed = store.graph_for(store.splits.test_mp)
    for name, values in computed.node_scores().items():
        np.testing.assert_array_equal(bundle.graph.node_scores()[name], values, err_msg=name)
    assert (bundle.graph.adj != computed.adj).nnz == 0
    np.testing.assert_array_equal(bundle.raw_ids, store.splits.raw_ids)


def test_features_on_the_full_graph_match_too(serving, store):
    """The default serving graph isn't a split: it is featurised like one."""
    bundle = load_bundle(serving.full["heuristic-rf"])
    pairs = set_pairs(store.splits, "test_rank")[:200]
    names = store.link_feature_names
    expected, _ = compute_link_features(
        store.graph_for(store.splits.full), pairs, names, params=store.link_params
    )
    found, _ = compute_link_features(bundle.graph, pairs, names, params=store.link_params)
    pd.testing.assert_frame_equal(found, expected, check_exact=True)


@pytest.mark.parametrize("name", ["graphsage", "gatv2-h"])
def test_bundle_node_features_equal_the_feature_store(serving, name):
    cfg = serving.configs[name]
    gnn_store = FeatureStore(cfg, build_link_splits(cfg))
    saved = torch.load(serving.test[name] / "node_features.pt", weights_only=True)
    torch.testing.assert_close(saved, gnn_store.node_features("test"), rtol=0, atol=0)
