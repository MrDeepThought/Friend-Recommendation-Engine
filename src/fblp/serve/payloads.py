"""The JSON answers of the service, shared by the API and the demo's in-process backend.

Both build their answers here, so that the two can't drift apart. Nothing in this module
needs FastAPI.
"""

import os
from collections.abc import Mapping
from dataclasses import asdict

from fblp.serve.engine import EgoGraph, Recommendation, Recommender

BUNDLE_VARIABLE = "FBLP_BUNDLE_DIR"
BUNDLES_VARIABLE = "FBLP_BUNDLE_DIRS"
THREADS_VARIABLE = "FBLP_TORCH_THREADS"


def bundle_dirs_from_environment() -> list[str]:
    """Return the bundle folders named by the environment, the default model's first.

    Raises:
        RuntimeError: If neither variable names a folder.
    """
    listed = os.environ.get(BUNDLES_VARIABLE, "")
    folders = [part.strip() for part in listed.split(",") if part.strip()]
    if not folders and (single := os.environ.get(BUNDLE_VARIABLE, "").strip()):
        folders = [single]
    if not folders:
        raise RuntimeError(
            f"Set {BUNDLE_VARIABLE} to a serving bundle folder (or {BUNDLES_VARIABLE} to several), "
            "e.g. artifacts/serving/<run_id>; build one with python -m fblp.serve.bundle"
        )
    return folders


def choose_model(models: Mapping[str, Recommender], name: str | None) -> Recommender | None:
    """Return the model named by run_id or name, the first if none is named, else ``None``."""
    if name is None:
        return next(iter(models.values()))
    if name in models:
        return models[name]
    return next((model for model in models.values() if model.name == name), None)


def predict_payload(found: Recommendation, latency_ms: float) -> dict:
    """Return the body of ``POST /predict_friends``."""
    return {
        "node_id": found.node_id,
        "model": found.model,
        "run_id": found.run_id,
        "strategy": found.strategy,
        "latency_ms": round(latency_ms, 3),
        "recommendations": [asdict(item) for item in found.items],
    }


def ego_payload(found: EgoGraph) -> dict:
    """Return the body of ``GET /nodes/{node_id}/ego``."""
    return {
        "center": found.center,
        "nodes": [{"node_id": node, "role": role} for node, role in found.nodes],
        "edges": [{"source": source, "target": target} for source, target in found.edges],
        "truncated": found.truncated,
    }
