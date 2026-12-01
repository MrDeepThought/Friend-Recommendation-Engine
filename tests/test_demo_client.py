"""The demo's backend client (spec 09): both backends answer alike."""

import pytest
from fastapi.testclient import TestClient

from fblp.demo import client as demo
from fblp.demo.graph_view import graph_elements
from fblp.serve import api


@pytest.fixture(scope="module")
def folders(serving):
    """A classical model (the default) and a GNN, on ``test_mp`` so that cold nodes exist."""
    return [serving.test["heuristic-rf"], serving.test["graphsage"]]


@pytest.fixture(scope="module")
def clients(folders):
    """The same two bundles behind the API and in process."""
    with TestClient(api.create_app(folders)) as http:
        yield demo.ApiClient("http://testserver", http=http), demo.LocalClient(folders)


def _both(clients, method, *arguments, **keywords):
    return [getattr(client, method)(*arguments, **keywords) for client in clients]


def _without_latency(answer):
    assert answer["latency_ms"] >= 0
    return {name: value for name, value in answer.items() if name != "latency_ms"}


def test_same_models_and_nodes(clients):
    remote, local = _both(clients, "models")
    assert remote == local
    for model in local:  # the Benchmarks tab reads the popularity policy from here
        assert model["serve"]["cand"]["popular_policy"] == "fill"
    for bucket in ("warm", "lowdeg", "cold"):
        first, second = _both(clients, "random_node", bucket, 3)
        assert first == second
        info = _both(clients, "node_info", first)
        assert info[0] == info[1]


@pytest.mark.parametrize("hops", [1, 2])
def test_same_ego_and_recommendations(clients, serving, hops):
    node = clients[0].random_node("warm", 5)
    egos = _both(clients, "ego", node, hops, 8)
    assert egos[0] == egos[1]
    for model in (None, serving.run_ids["graphsage"], "graphsage-mlp_head"):
        remote, local = _both(clients, "recommend", node, 7, model)
        assert _without_latency(remote) == _without_latency(local)
        graphs = [
            graph_elements(ego, recs) for ego, recs in zip(egos, (remote, local), strict=True)
        ]
        assert graphs[0] == graphs[1]
        assert remote["recommendations"]


def test_same_fallback(clients):
    node = clients[0].random_node("cold", 1)
    remote, local = _both(clients, "recommend", node, 5)
    assert _without_latency(remote) == _without_latency(local)
    assert remote["strategy"] == "popularity_fallback"


@pytest.mark.parametrize("which", [0, 1])
def test_errors(clients, which):
    client = clients[which]
    node = client.random_node("warm", 1)
    for call in (
        lambda: client.node_info(999_999),
        lambda: client.ego(999_999),
        lambda: client.recommend(999_999),
        lambda: client.recommend(node, 5, "no-such-model"),
    ):
        with pytest.raises(demo.NotFoundError):
            call()
    for call in (
        lambda: client.recommend(node, 0),
        lambda: client.recommend(node, 101),
        lambda: client.ego(node, 3),
        lambda: client.ego(node, 1, 201),
        lambda: client.random_node("warm", -1),
    ):
        with pytest.raises(demo.DemoError):
            call()


def test_unreachable_api():
    client = demo.ApiClient("http://127.0.0.1:9", timeout=0.5)
    with pytest.raises(demo.BackendError, match="Can't reach the API"):
        client.models()


@pytest.fixture
def clean_environment(monkeypatch):
    for name in (
        "FBLP_BACKEND",
        "FBLP_API_URL",
        "FBLP_BUNDLE_DIR",
        "FBLP_BUNDLE_DIRS",
        "FBLP_BUNDLE_REPO",
        "FBLP_CACHE_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_environment_chooses_the_backend(clean_environment, folders):
    clean_environment.setenv("FBLP_BUNDLE_DIR", str(folders[0]))
    assert isinstance(demo.client_from_environment(), demo.LocalClient)
    clean_environment.setenv("FBLP_BACKEND", "api")
    clean_environment.setenv("FBLP_API_URL", "http://api:8000/")
    client = demo.client_from_environment()
    assert isinstance(client, demo.ApiClient) and client.base_url == "http://api:8000"
    clean_environment.setenv("FBLP_BACKEND", "cloud")
    with pytest.raises(demo.DemoError, match="FBLP_BACKEND"):
        demo.client_from_environment()


def test_missing_and_broken_bundles(clean_environment, tmp_path):
    with pytest.raises(demo.DemoError, match="FBLP_BUNDLE_REPO"):
        demo.client_from_environment()
    with pytest.raises(demo.DemoError, match="Can't load the bundle"):
        demo.LocalClient(tmp_path)


def test_bundle_from_the_hub(clean_environment, folders, tmp_path):
    asked = {}

    def download(repo_id, cache_dir=None):
        asked.update(repo_id=repo_id, cache_dir=cache_dir)
        return str(folders[0])

    clean_environment.setattr("huggingface_hub.snapshot_download", download)
    clean_environment.setenv("FBLP_BUNDLE_REPO", "someone/bundle")
    clean_environment.setenv("FBLP_CACHE_DIR", str(tmp_path))
    client = demo.client_from_environment()
    assert asked == {"repo_id": "someone/bundle", "cache_dir": str(tmp_path)}
    assert client.models()[0]["run_id"]

    def fail(repo_id, cache_dir=None):
        raise OSError("offline")

    clean_environment.setattr("huggingface_hub.snapshot_download", fail)
    with pytest.raises(demo.DemoError, match="Can't download the bundle from someone/bundle"):
        demo.client_from_environment()
