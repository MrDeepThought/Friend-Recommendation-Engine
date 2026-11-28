"""The HTTP API (spec 08)."""

import logging

import pytest
from fastapi.testclient import TestClient

from fblp.serve import api

PATHS = {
    "/health",
    "/models",
    "/nodes/random",
    "/nodes/{node_id}",
    "/nodes/{node_id}/ego",
    "/predict_friends",
    "/score_pairs",
}


@pytest.fixture(scope="module")
def client(serving):
    """A server with a classical model (the default) and a GNN, both on ``test_mp``."""
    folders = [serving.test["heuristic-rf"], serving.test["graphsage"]]
    with TestClient(api.create_app(folders)) as client:
        yield client


def _warm(client, seed=0):
    reply = client.get("/nodes/random", params={"bucket": "warm", "seed": seed})
    assert reply.status_code == 200
    return reply.json()["node_id"]


def test_health_and_models(client, serving):
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["run_id"] == serving.run_ids["heuristic-rf"]
    assert health["model"] == "heuristic-rf"
    assert health["n_nodes"] == 360 and health["n_edges"] > 0 and health["loaded_at"]
    models = client.get("/models").json()
    assert [m["run_id"] for m in models] == [
        serving.run_ids["heuristic-rf"],
        serving.run_ids["graphsage"],
    ]
    assert models[1]["name"] == "graphsage-mlp_head"
    assert "test/ranking/mrr" in models[0]["metrics"]


def test_nodes(client):
    node = _warm(client, seed=7)
    assert _warm(client, seed=7) == node
    info = client.get(f"/nodes/{node}").json()
    assert info["node_id"] == node and not info["is_isolated"]
    assert set(info) == {"node_id", "in_degree", "out_degree", "pagerank", "is_isolated"}
    cold = client.get("/nodes/random", params={"bucket": "cold", "seed": 1}).json()
    assert client.get(f"/nodes/{cold['node_id']}").json()["is_isolated"]
    assert client.get("/nodes/random", params={"bucket": "hot"}).status_code == 422
    assert client.get("/nodes/random", params={"seed": -1}).status_code == 422


def test_ego(client):
    node = _warm(client, seed=2)
    body = client.get(f"/nodes/{node}/ego", params={"hops": 2, "max_neighbors": 5}).json()
    assert body["center"] == node
    assert {"node_id": node, "role": "center"} in body["nodes"]
    ids = {n["node_id"] for n in body["nodes"]}
    assert all(e["source"] in ids and e["target"] in ids for e in body["edges"])
    assert isinstance(body["truncated"], bool)
    for params in ({"hops": 3}, {"max_neighbors": 0}, {"max_neighbors": 201}):
        assert client.get(f"/nodes/{node}/ego", params=params).status_code == 422


def test_unknown_node(client):
    for url in ("/nodes/999999", "/nodes/999999/ego"):
        reply = client.get(url)
        assert reply.status_code == 404
        assert reply.json() == {"detail": "node_id 999999 not in serving graph"}
    reply = client.post("/predict_friends", json={"node_id": 999999})
    assert reply.status_code == 404
    assert reply.json() == {"detail": "node_id 999999 not in serving graph"}
    assert client.post("/score_pairs", json={"pairs": [[999999, 1]]}).status_code == 404


def test_predict_friends(client, serving):
    node = _warm(client, seed=11)
    body = client.post("/predict_friends", json={"node_id": node}).json()
    assert body["strategy"] == "model"
    assert body["run_id"] == serving.run_ids["heuristic-rf"]
    assert body["model"] == "heuristic-rf"
    assert body["latency_ms"] > 0
    items = body["recommendations"]
    assert 0 < len(items) <= 10
    assert set(items[0]) == {"rank", "node_id", "score", "candidate_sources", "reasons"}
    assert set(items[0]["reasons"]) == {
        "common_followees",
        "common_followers",
        "n_paths_2",
        "adamic_adar",
        "follows_back",
        "shortest_path",
    }
    assert [item["score"] for item in items] == sorted(
        (item["score"] for item in items), reverse=True
    )
    plain = client.post("/predict_friends", json={"node_id": node, "k": 3, "explain": False})
    assert len(plain.json()["recommendations"]) == 3
    assert plain.json()["recommendations"][0]["reasons"] is None


@pytest.mark.parametrize("by", ["run_id", "name"])
def test_choosing_a_model(client, serving, by):
    model = serving.run_ids["graphsage"] if by == "run_id" else "graphsage-mlp_head"
    node = _warm(client, seed=3)
    body = client.post("/predict_friends", json={"node_id": node, "model": model}).json()
    assert body["run_id"] == serving.run_ids["graphsage"]
    scores = client.post("/score_pairs", json={"pairs": [[node, node]], "model": model}).json()
    assert scores["run_id"] == serving.run_ids["graphsage"]


def test_unknown_model(client):
    node = _warm(client)
    for url, body in (
        ("/predict_friends", {"node_id": node, "model": "gpt"}),
        ("/score_pairs", {"pairs": [[node, node]], "model": "gpt"}),
    ):
        reply = client.post(url, json=body)
        assert reply.status_code == 404
        assert "unknown model" in reply.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {"k": 0},
        {"k": 101},
        {"k": "many"},
        {"node_id": None},
        {"topk": 5},
    ],
)
def test_invalid_requests(client, body):
    reply = client.post("/predict_friends", json={"node_id": _warm(client), **body})
    assert reply.status_code == 422


def test_score_pairs(client):
    a, b = _warm(client, seed=1), _warm(client, seed=2)
    body = client.post("/score_pairs", json={"pairs": [[a, b], [b, a], [a, b]]}).json()
    assert len(body["scores"]) == 3
    assert body["scores"][0] == body["scores"][2]
    assert client.post("/score_pairs", json={"pairs": [[a, b]] * 1000}).status_code == 200
    for pairs in ([[a, b]] * 1001, [], [[a]], [[a, b, a]]):
        assert client.post("/score_pairs", json={"pairs": pairs}).status_code == 422


def test_requests_are_logged(client, caplog):
    node = _warm(client, seed=21)
    with caplog.at_level(logging.INFO, logger="fblp.serve"):
        client.post("/predict_friends", json={"node_id": node, "k": 2})
        client.post("/predict_friends", json={"node_id": node, "k": 2})
    lines = [r.message for r in caplog.records if '"predict_friends"' in r.message]
    assert len(lines) == 2
    assert '"cache_hit": false' in lines[0] and '"cache_hit": true' in lines[1]
    for field in ('"node"', '"k": 2', '"strategy"', '"latency_ms"'):
        assert field in lines[0]


def test_docs(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert set(schema["paths"]) == PATHS
    assert "not** attributions" in schema["components"]["schemas"]["ReasonsModel"]["description"]


def test_bundles_from_the_environment(serving, monkeypatch):
    first, second = serving.test["graphsage"], serving.test["heuristic-rf"]
    monkeypatch.delenv("FBLP_BUNDLE_DIRS", raising=False)
    monkeypatch.setenv("FBLP_BUNDLE_DIR", str(first))
    assert api.bundle_dirs_from_environment() == [str(first)]
    monkeypatch.setenv("FBLP_BUNDLE_DIRS", f"{second}, {first}")
    with TestClient(api.app) as client:
        assert client.get("/health").json()["run_id"] == serving.run_ids["heuristic-rf"]
        assert len(client.get("/models").json()) == 2


def test_starting_without_a_bundle_fails(monkeypatch, tmp_path):
    monkeypatch.delenv("FBLP_BUNDLE_DIR", raising=False)
    monkeypatch.delenv("FBLP_BUNDLE_DIRS", raising=False)
    with pytest.raises(RuntimeError, match="FBLP_BUNDLE_DIR"), TestClient(api.create_app()):
        pass
    with pytest.raises(FileNotFoundError), TestClient(api.create_app(tmp_path)):
        pass
