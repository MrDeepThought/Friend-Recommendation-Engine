# Friend recommendation as link prediction

Who should this account follow? A directed follower graph, a leakage-safe split, and
heuristics, Node2Vec, GraphSAGE and GATv2 compared on it. Experiments live in `notebooks/`
and their results in `results/`.

## Live demo

**Not hosted online yet.** The demo runs locally; hosting on Streamlit Community Cloud
(free tier) is planned.

<!-- Screen recording of the app: put it here, e.g. ![Demo recording](docs/demo.gif) -->

![The Recommend tab: an account, its neighbourhood and the suggested accounts](app/assets/demo-recommend.jpg)

A Streamlit app: pick an account, see its follow neighbourhood as a graph with the suggested
accounts, compare two models, and read the recorded benchmarks. It needs a serving bundle
([see below](#1-build-a-bundle)).

```bash
# the model inside the app
FBLP_BACKEND=local FBLP_BUNDLE_DIR=artifacts/serving/<run_id> \
  uv run streamlit run app/streamlit_app.py                       # http://localhost:8501

# the app calling the API, both in Docker
FBLP_BUNDLE=./artifacts/serving/<run_id> docker compose up --build  # http://localhost:8501

# the app image alone
docker build -f docker/app.Dockerfile -t fblp-app .
docker run --rm -p 127.0.0.1:7860:7860 -e FBLP_BUNDLE_DIR=/bundle \
  -v "$(pwd)/artifacts/serving/<run_id>:/bundle:ro" fblp-app        # http://localhost:7860
```

| variable | meaning |
|---|---|
| `FBLP_BACKEND` | `local` (default): the model runs in the app; `api`: it calls the API |
| `FBLP_API_URL` | the API's address in `api` mode (default `http://localhost:8000`) |
| `FBLP_BUNDLE_DIR`, `FBLP_BUNDLE_DIRS` | `local` mode: the bundle(s); two or more enable the comparison |
| `FBLP_BUNDLE_REPO` | `local` mode without a folder: a Hugging Face model repository holding one bundle |
| `FBLP_RESULTS_DIR` | the results CSVs and figures (default `results/`) |

A bundle contains a pickled model, so only load bundles you built or trust.

The app has no login, so it listens only on your machine (`.streamlit/config.toml`; the
Docker commands above publish their ports on `127.0.0.1` too).

**Hosting on Streamlit Community Cloud** isn't set up. Before deploying, the project needs a
tested way to install the `demo` and `serve` packages there, a place to download the bundle
from (it isn't in this repository), and a check that the local-only address setting works
there.

**Known limits:** a graph built from every known edge may have no account without
connections, in which case "Random new user" has nobody to show (this is so for the
`fb_sample` bundle). Very popular accounts can dominate the suggestions, above all for
accounts with few connections (see Limitations).

## API

A small FastAPI service that serves one trained model (or several) from a **serving bundle**:
one folder with the model, the graph and precomputed node scores. It needs no raw data and no
training cache.

### 1. Build a bundle

Pick a saved run (`artifacts/<run_id>/`; the model chosen for serving is recorded in
notebook 02), then:

```bash
uv run python -m fblp.serve.bundle run_id=<run_id>
# -> artifacts/serving/<run_id>/
```

The bundle holds every known edge of the run's dataset (`serve.graph=full`). The model was
trained on a sparser graph (`train_mp`); features and GNN embeddings are recomputed on the
fuller one, with the training statistics. Nothing is retrained. Settings such as the number
of candidates are in `configs/serve/default.yaml` and are copied into the bundle.

### 2. Run the server

Locally:

```bash
FBLP_BUNDLE_DIR=artifacts/serving/<run_id> uv run uvicorn fblp.serve.api:app --port 8000
```

In Docker (CPU image; the bundle is mounted, never built into the image):

```bash
FBLP_BUNDLE=./artifacts/serving/<run_id> docker compose up --build api
```

Then open <http://localhost:8000/docs> for the interactive documentation.

| variable | meaning |
|---|---|
| `FBLP_BUNDLE_DIR` | the bundle to serve |
| `FBLP_BUNDLE_DIRS` | several bundles, comma-separated; the first is the default |
| `FBLP_TORCH_THREADS` | PyTorch threads (default 2) |
| `FBLP_BUNDLE` | Docker Compose only: the bundle folder on your machine |

### 3. Ask it

```bash
# two accounts to ask about
random_node() { curl -s "http://localhost:8000/nodes/random?bucket=warm&seed=$1" |
  python3 -c 'import sys, json; print(json.load(sys.stdin)["node_id"])'; }
NODE=$(random_node 1)
OTHER=$(random_node 2)

curl -s http://localhost:8000/health
curl -s "http://localhost:8000/nodes/$NODE"
curl -s -X POST http://localhost:8000/predict_friends \
  -H 'content-type: application/json' -d "{\"node_id\": $NODE, \"k\": 10}"
curl -s -X POST http://localhost:8000/score_pairs \
  -H 'content-type: application/json' -d "{\"pairs\": [[$NODE, $OTHER], [$OTHER, $NODE]]}"
curl -s "http://localhost:8000/nodes/$NODE/ego?hops=1&max_neighbors=20"
```

| endpoint | returns |
|---|---|
| `GET /health` | status, default model, graph size |
| `GET /models` | the manifest of every loaded bundle, with its recorded validation and test metrics |
| `GET /nodes/random?bucket=warm\|lowdeg\|cold&seed=` | a random account of that kind (404 if there is none) |
| `GET /nodes/{node_id}` | followers, followees, PageRank, whether it has no edge |
| `GET /nodes/{node_id}/ego?hops=1&max_neighbors=50` | its neighbourhood, for drawing |
| `POST /predict_friends` | up to `k` (1–100) accounts to follow, with scores and reasons |
| `POST /score_pairs` | a score for each of up to 1000 `[source, destination]` pairs |

Node IDs are the raw IDs of the dataset. An unknown ID or model gives 404, an invalid request
422.

### How a recommendation is made

1. **Candidates:** accounts two steps away (ignoring direction) and the nearest by
   embedding (Node2Vec and GNN models only). The most-followed ones join only when there are
   fewer than `serve.cand.min_candidates` (100) others
   (`serve.cand.popular_policy=fill`). With `always` they compete for every account. The
   policy is stored in the bundle; one built without it uses `always`.
2. **Re-ranking:** the model scores every candidate with the same code that evaluated it.
3. An account **without any edge** gets the most-followed accounts, marked
   `strategy: popularity_fallback`. These aren't model predictions.

### What the scores and reasons mean

- A **score** is the model's raw output. Higher is better. It isn't a probability, and scores
  of different models can't be compared.
- **Reasons** describe the pair in the graph: common followees and followers, paths of length
  2, Adamic-Adar, whether the candidate already follows back, and the shortest directed path
  (`null` if longer than the search limit). They are **not** an explanation of why the model
  gave that score.

### Quality of the suggestions

The ranking metrics in `results/fb_results.csv` score fixed candidate lists. A live service
also has to find the right accounts among all of them. That is measured separately, with test
edges hidden:

```bash
uv run python -m fblp.serve.evaluate run_id=<run_id>   # appends rows with protocol=retrieval_fill
# compare settings on validation data, never on test:
uv run python -m fblp.serve.evaluate run_id=<run_id> serve.retrieval.split=val \
  serve.cand.popular_policy=always                       # protocol=retrieval
```

Served model `20261127-1554-heuristic-h-6f5f` on `fb_sample` with the default `fill`
popularity policy, from the `split=test`, `protocol=retrieval_fill` rows of
`results/fb_results.csv` (commit `472d854`). `all` is every sampled source, `warm` those with
an edge in the graph with test edges hidden, `lowdeg` those with at most two. Candidate
recall is over test positives (`n`), the other metrics over sources.

| sources | candidate recall | Recall@10 | Recall@50 | MRR |
|---|---|---|---|---|
| all | 0.543 (n = 1,713) | 0.339 (n = 1,000) | 0.450 (n = 1,000) | 0.167 (n = 1,000) |
| warm | 0.551 (n = 1,691) | 0.346 (n = 979) | 0.459 (n = 979) | 0.170 (n = 979) |
| lowdeg | 0.241 (n = 112) | 0.176 (n = 105) | 0.246 (n = 105) | 0.037 (n = 105) |

The three accounts suggested most often take 13.1% of all places in the top 10 lists
(n = 979 sources the model served), and 28.8% for `lowdeg` sources
(n = 84).

The earlier `always` policy (`protocol=retrieval`, commit `1ae1a8f`) gave, for `all`:
candidate recall 0.546, Recall@10 0.319, Recall@50 0.440, MRR 0.097.
The policy was chosen on validation data (`split=val` rows) before this test run.

### Latency

```bash
uv run python scripts/bench_api.py --url http://localhost:8000 --n 200
```

The target is p50 < 100 ms and p95 < 300 ms for uncached `predict_friends` requests with
`k=10` in the Docker container. The server caches answers, so recreate the container before
measuring again (`docker compose up -d --force-recreate --wait api`).

Served model `20261127-1554-heuristic-h-6f5f` on `fb_sample` (100,000 nodes, 606,063 edges),
Docker container on a MacBook M3 Pro (CPU, 2 PyTorch threads), 2026-11-28, 200 uncached
requests for different warm accounts (with the earlier `always` popularity policy; not
measured again since):

| time | p50 | p95 | max |
|---|---|---|---|
| client, with HTTP | 45.8 ms | 62.2 ms | 106.6 ms |
| server only | 43.0 ms | 57.8 ms | 101.7 ms |

The bundle loaded in 0.3 s (target < 30 s). The `fblp-api` image takes 2.9 GB on disk
(655 MB compressed content, as reported by `docker images`).

### Limitations

- **Popular accounts can rank very high.** The served model can put a most-followed account
  first, even without any connection to the source. The `fill` policy offers these accounts
  only when there are fewer than 100 other candidates, which still happens for accounts with
  few connections. A likely cause is that the model was trained against uniformly random
  non-edges, where a popular destination signals an edge.
- The graph is a fixed snapshot: new accounts and follows aren't seen until a new bundle is
  built.
- Features were learned on a sparser graph than the one served.
- With `exclude_existing=false`, and in `score_pairs`, an existing edge is scored with that
  edge in the graph, which the model never saw in training.
- Cold accounts get popularity, not predictions.
- **No authentication or rate limiting** (future work). Don't expose the server to the
  internet; Docker Compose binds it to this machine only.
- Directed graphs only: the ogbl-collab benchmark models can't be served.
