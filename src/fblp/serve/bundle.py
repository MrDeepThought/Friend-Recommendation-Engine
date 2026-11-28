"""Build and load the serving bundle: one folder with everything a server needs.

Usage::

    uv run python -m fblp.serve.bundle run_id=<run_id> serve.graph=full
    # -> artifacts/serving/<run_id>/

``run_id`` names a run saved by training (``artifacts/<run_id>/``). Further arguments are
Hydra overrides of the current config (``serve.*`` and ``paths.*``); the data, features and
model come from the run's own saved config.

=====================  ============================================================
``manifest.json``      the run, its features, serving settings and recorded metrics
``config.yaml``        the run's config, without local folders
model files            ``model.joblib``, or ``model.pt`` (+ ``scaler.pkl``)
``graph.npz``          the serving graph: out-edges (CSR) and in-edges, int32
``node_scores.npz``    PageRank, Katz, HITS, SVD factors and components of the graph
``id_map.npy``         node number -> raw node ID
``node_table.parquet`` per node: raw ID, degrees, PageRank, whether it has no edge
``node_features.pt``   GNN only: node features of the serving graph
``embeddings.npy``     Node2Vec and GNN only: one vector per node
=====================  ============================================================

The model was trained on ``train_mp``. Features and GNN embeddings are recomputed on the
serving graph, with the training statistics, anchors and singular vector orientation.
Nothing is retrained.
"""

import json
import logging
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from omegaconf import DictConfig, OmegaConf

from fblp.config import load_cfg
from fblp.data.build import build_link_splits
from fblp.data.split import LinkSplits
from fblp.eval.results import dataset_name, git_info, load_results
from fblp.features.graph_ops import GraphParams, SplitGraph
from fblp.features.store import FeatureStore
from fblp.models import train_gnn
from fblp.utils import cache
from fblp.utils.env import get_versions

logger = logging.getLogger(__name__)

BUNDLE_VERSION = 1
SERVING_GRAPHS = ("full", "test_mp")
CLASSICAL_MODELS = ("heuristic", "node2vec")
GNN_MODELS = ("graphsage", "gatv2")
MANIFEST = "manifest.json"


def run_config(cfg: DictConfig, folder: Path) -> DictConfig:
    """Return a saved run's config, pointed at this machine's folders and serve settings."""
    saved = OmegaConf.load(folder / "config.yaml")
    OmegaConf.set_struct(saved, False)
    saved.paths = OmegaConf.to_container(cfg.paths, resolve=True)
    saved.serve = OmegaConf.to_container(cfg.serve, resolve=True)
    saved.data.force_rebuild = False
    saved.link_features.runtime.force_rebuild = False
    results = Path(saved.eval.results_file).name
    saved.eval.results_file = str(Path(cfg.paths.results) / results)
    return saved


def recorded_metrics(results_file: str | Path, run_id: str) -> dict[str, float]:
    """Return a run's recorded metrics as ``{"split/protocol[/bucket]/metric": value}``."""
    rows = load_results(results_file)
    rows = rows[rows["run_id"] == run_id]
    metrics = {}
    for row in rows.itertuples(index=False):
        bucket = [] if row.bucket == "all" else [row.bucket]
        name = "/".join([row.split, row.protocol, *bucket, row.metric])
        if pd.notna(row.value):
            metrics[name] = float(row.value)
    return metrics


def _check_run(folder: Path, model: str) -> list[str]:
    """Return the files of a saved model, insisting that they are all there."""
    if model in GNN_MODELS:
        files = ["model.pt"]
        if (folder / "scaler.pkl").is_file():
            files.append("scaler.pkl")
    elif model in CLASSICAL_MODELS:
        files = ["model.joblib"]
    else:
        raise ValueError(f"Can't serve model {model!r}")
    needed = [*files, *(["embeddings.pt"] if model == "node2vec" else [])]
    if missing := [name for name in needed if not (folder / name).is_file()]:
        raise FileNotFoundError(f"{folder} lacks {missing}; train the run with model.save_model")
    return files


def _check_data(splits: LinkSplits, results: pd.DataFrame, run_id: str) -> None:
    """Refuse to serve a model on data other than the data it was trained on."""
    recorded = set(results.loc[results["run_id"] == run_id, "data_key"])
    if recorded and splits.meta["data_key"] not in recorded:
        raise ValueError(
            f"Run {run_id} was trained on data {sorted(recorded)}, but its config now builds "
            f"{splits.meta['data_key']}"
        )


def _save_config(folder: Path, cfg: DictConfig) -> None:
    """Write the run's config without local folders.

    They hold the user name, and a bundle may be published (spec 09). The server doesn't
    read them.
    """
    from fblp.utils.logging import shareable_config  # imports W&B, which serving doesn't need

    shared = shareable_config(cfg)
    del shared["paths"]
    shared.pop("serve", None)  # the manifest holds the serving settings
    shared["eval"]["results_file"] = Path(cfg.eval.results_file).name
    OmegaConf.save(OmegaConf.create(shared), folder / "config.yaml")


def _save_graph(folder: Path, graph: SplitGraph) -> None:
    out_edges, in_edges = graph.adj, graph.adj_t
    cache.save_npz(
        folder / "graph.npz",
        {
            "out_indptr": out_edges.indptr.astype(np.int32),
            "out_indices": out_edges.indices.astype(np.int32),
            "in_indptr": in_edges.indptr.astype(np.int32),
            "in_indices": in_edges.indices.astype(np.int32),
        },
    )
    cache.save_npz(folder / "node_scores.npz", graph.node_scores())


def _gnn_files(
    folder: Path, source: Path, cfg: DictConfig, store: FeatureStore, graph: SplitGraph
) -> list[str]:
    """Write the node features and embeddings of the serving graph; return the feature names."""
    model, _, payload = train_gnn.load_checkpoint(source)
    if list(payload["node_feature_names"]) != list(store.node_feature_names):
        raise ValueError("The run's node features don't match its saved config")
    # Standardise with exactly what the checkpoint stored.
    statistics = payload["node_statistics"]
    for name in ("mean", "std", "anchors"):
        if not torch.allclose(statistics[name].double(), store.node_statistics()[name].double()):
            raise ValueError(
                f"The training {name} of the node features differ from the checkpoint's; "
                "the data or feature cache isn't the one the model was trained on"
            )
    x = store.node_features_for(graph)
    edges = torch.from_numpy(np.stack(graph.adj.nonzero()).astype(np.int64))
    chunk = cfg.trainer.neighbor.eval_chunk_size
    with torch.inference_mode():
        z = model.encoder.inference(x, edges, chunk)
    cache.save_tensors(x, folder / "node_features.pt")
    np.save(folder / "embeddings.npy", z.numpy().astype(np.float32))
    return list(store.node_feature_names)


def build_bundle(cfg: DictConfig, run_id: str, folder: str | Path | None = None) -> Path:
    """Build the serving bundle of a saved run.

    Args:
        cfg: A composed config; gives ``paths`` and ``serve``.
        run_id: The run in ``<paths.artifacts>/<run_id>/``.
        folder: Where to write it; ``<serve.output_dir>/<run_id>`` if omitted.

    Returns:
        The bundle folder.

    Raises:
        FileNotFoundError: If the run or one of its files is missing.
        ValueError: If the settings are invalid, or the data differs from the run's.
    """
    started = time.perf_counter()
    source = Path(cfg.paths.artifacts) / run_id
    if not (source / "config.yaml").is_file():
        raise FileNotFoundError(f"No saved run at {source}")
    if cfg.serve.graph not in SERVING_GRAPHS:
        raise ValueError(f"Unknown serve.graph {cfg.serve.graph!r}; use one of {SERVING_GRAPHS}")
    run_cfg = run_config(cfg, source)
    model = run_cfg.model.name
    files = _check_run(source, model)

    splits = build_link_splits(run_cfg)
    if not splits.directed:
        raise ValueError("Serving supports directed graphs only (spec 08)")
    results = load_results(run_cfg.eval.results_file)
    _check_data(splits, results, run_id)
    store = FeatureStore(run_cfg, splits)
    edges = splits.full if cfg.serve.graph == "full" else splits.test_mp
    graph = store.graph_for(edges)

    folder = Path(folder) if folder else Path(cfg.serve.output_dir) / run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MANIFEST).unlink(missing_ok=True)  # written last: it marks completion

    for name in files:
        shutil.copyfile(source / name, folder / name)
    _save_config(folder, run_cfg)
    _save_graph(folder, graph)
    np.save(folder / "id_map.npy", np.asarray(splits.raw_ids, dtype=np.int64))
    table = pd.DataFrame(
        {
            "node_id": splits.raw_ids,
            "in_degree": graph.in_degree,
            "out_degree": graph.out_degree,
            "pagerank": graph.pagerank,
            "is_isolated": graph.total_degree == 0,
        }
    )
    cache.save_parquet(table, folder / "node_table.parquet")

    use_heuristics = True if model == "heuristic" else bool(run_cfg.use_heuristics)
    node_feature_names: list[str] = []
    if model in GNN_MODELS:
        node_feature_names = _gnn_files(folder, source, run_cfg, store, graph)
        classifier = train_gnn.CLASSIFIER
    else:
        from fblp.models.classical import load_model

        classifier = load_model(source)["classifier"]
    if model == "node2vec":
        z = cache.load_tensors(source / "embeddings.pt")
        np.save(folder / "embeddings.npy", np.asarray(z, dtype=np.float32))

    sha, dirty = git_info()
    heuristics = "-h" if use_heuristics and model != "heuristic" else ""
    manifest = {
        "bundle_version": BUNDLE_VERSION,
        "run_id": run_id,
        "name": f"{model}-{classifier}{heuristics}",
        "model": model,
        "classifier": classifier,
        "use_heuristics": use_heuristics,
        "dataset": dataset_name(run_cfg),
        "data_key": splits.meta["data_key"],
        "features_key": store.features_key,
        "link_feature_names": list(store.link_feature_names),
        "node_feature_names": node_feature_names,
        "graph_params": {"svd_k": graph.params.svd_k},
        "link_params": {
            name: getattr(store.link_params, name)
            for name in ("ppr_alpha", "ppr_max_iter", "path_limit")
        },
        "serve": {
            name: OmegaConf.to_container(cfg.serve, resolve=True)[name]
            for name in ("graph", "cand", "fallback_size", "cache_size", "ego")
        },
        "lowdeg_threshold": int(run_cfg.eval.lowdeg_threshold),
        "n_nodes": int(graph.num_nodes),
        "n_edges": int(graph.adj.nnz),
        "git_sha": sha,
        "git_dirty": dirty,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "versions": get_versions(),
        "metrics": recorded_metrics(run_cfg.eval.results_file, run_id),
    }
    if not manifest["metrics"]:
        logger.warning("No result rows of %s in %s", run_id, run_cfg.eval.results_file)
    manifest["size_bytes"] = sum(path.stat().st_size for path in folder.iterdir())
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info(
        "Bundle of %s: %d nodes, %d edges, %.1f MB in %.1f s at %s",
        run_id,
        manifest["n_nodes"],
        manifest["n_edges"],
        manifest["size_bytes"] / 1e6,
        time.perf_counter() - started,
        folder,
    )
    return folder


@dataclass
class Bundle:
    """A loaded serving bundle.

    Attributes:
        folder: Where it was read from.
        manifest: ``manifest.json``.
        graph: The serving graph, with its node scores restored.
        raw_ids: Raw node ID of every node number.
        embeddings: ``[N, D]`` node vectors, or ``None``.
    """

    folder: Path
    manifest: dict[str, Any]
    graph: SplitGraph
    raw_ids: np.ndarray
    embeddings: np.ndarray | None


def load_bundle(folder: str | Path) -> Bundle:
    """Read a bundle written by :func:`build_bundle`. The model files are loaded separately.

    Raises:
        FileNotFoundError: If the folder holds no complete bundle.
        ValueError: If it was written by another bundle version.
    """
    folder = Path(folder)
    if not (folder / MANIFEST).is_file():
        raise FileNotFoundError(f"No serving bundle at {folder} (no {MANIFEST})")
    manifest = json.loads((folder / MANIFEST).read_text())
    if manifest.get("bundle_version") != BUNDLE_VERSION:
        raise ValueError(f"{folder} was written by another bundle version; build it again")
    arrays = cache.load_npz(folder / "graph.npz")
    num_nodes = manifest["n_nodes"]
    adjacency = sp.csr_array(
        (
            np.ones(arrays["out_indices"].size, dtype=np.int8),
            arrays["out_indices"],
            arrays["out_indptr"],
        ),
        shape=(num_nodes, num_nodes),
    )
    edges = torch.from_numpy(np.stack(adjacency.nonzero()).astype(np.int64))
    graph = SplitGraph(edges, num_nodes, GraphParams(**manifest["graph_params"]))
    graph.set_node_scores(cache.load_npz(folder / "node_scores.npz"))
    embeddings = folder / "embeddings.npy"
    return Bundle(
        folder=folder,
        manifest=manifest,
        graph=graph,
        raw_ids=np.load(folder / "id_map.npy"),
        embeddings=np.load(embeddings) if embeddings.is_file() else None,
    )


def split_arguments(argv: Sequence[str]) -> tuple[str, list[str]]:
    """Separate ``run_id=<id>`` from the Hydra overrides of a command line.

    Raises:
        SystemExit: Without exactly one ``run_id``.
    """
    chosen = [a.removeprefix("run_id=") for a in argv if a.startswith("run_id=")]
    if len(chosen) != 1 or not chosen[0]:
        raise SystemExit("Give the run to serve as run_id=<run_id> (see artifacts/)")
    return chosen[0], [a for a in argv if not a.startswith("run_id=")]


def main(argv: list[str] | None = None) -> None:
    """Build a bundle from the command line and print its manifest."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_id, overrides = split_arguments(sys.argv[1:] if argv is None else argv)
    folder = build_bundle(load_cfg(overrides), run_id)
    manifest = json.loads((folder / MANIFEST).read_text())
    shown = {k: v for k, v in manifest.items() if not k.endswith("_names") and k != "metrics"}
    print(json.dumps(shown, indent=2))
    print(f"Bundle folder: {folder}")


if __name__ == "__main__":
    main()
