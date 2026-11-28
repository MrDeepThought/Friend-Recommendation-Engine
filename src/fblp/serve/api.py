"""The FastAPI service over one or several serving bundles.

Run it with a bundle folder in the environment::

    FBLP_BUNDLE_DIR=artifacts/serving/<run_id> uv run uvicorn fblp.serve.api:app --port 8000

``FBLP_BUNDLE_DIRS`` (comma-separated) loads several models; the first is the default.
``FBLP_TORCH_THREADS`` (default 2) limits PyTorch's threads. Interactive docs are at
``/docs``. There is no authentication or rate limiting: don't expose it to the internet.
"""

import json
import logging
import os
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Annotated

import torch
from fastapi import FastAPI, HTTPException, Query, Request

from fblp.serve import schemas
from fblp.serve.engine import EmptyBucketError, Recommender, UnknownNodeError

logger = logging.getLogger("fblp.serve")

BUNDLE_VARIABLE = "FBLP_BUNDLE_DIR"
BUNDLES_VARIABLE = "FBLP_BUNDLE_DIRS"
THREADS_VARIABLE = "FBLP_TORCH_THREADS"
_NOT_FOUND = {404: {"model": schemas.ErrorResponse}}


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


def _configure_logging() -> None:
    """Show the request log under uvicorn, which configures only its own loggers."""
    if not logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def _log_request(endpoint: str, started: float, **fields: object) -> float:
    """Log one structured line and return the milliseconds since ``started``."""
    elapsed = 1000 * (time.perf_counter() - started)
    record = {"endpoint": endpoint, **fields, "latency_ms": round(elapsed, 2)}
    logger.info(json.dumps(record))
    return elapsed


def create_app(bundle_dir: str | Path | Sequence[str | Path] | None = None) -> FastAPI:
    """Return the application; its bundles are loaded when it starts.

    Args:
        bundle_dir: One bundle folder or several (the first is the default). From the
            environment if omitted, see :func:`bundle_dirs_from_environment`.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _configure_logging()
        if bundle_dir is None:
            folders = bundle_dirs_from_environment()
        elif isinstance(bundle_dir, str | Path):
            folders = [bundle_dir]
        else:
            folders = list(bundle_dir)
        torch.set_num_threads(int(os.environ.get(THREADS_VARIABLE, "2")))
        models: dict[str, Recommender] = {}
        for folder in folders:
            started = time.perf_counter()
            recommender = Recommender.load(folder)
            if recommender.run_id in models:
                raise RuntimeError(f"Two bundles hold the run {recommender.run_id}")
            models[recommender.run_id] = recommender
            logger.info(
                "Loaded %s (%s) from %s in %.1f s",
                recommender.run_id,
                recommender.name,
                folder,
                time.perf_counter() - started,
            )
        if not models:
            raise RuntimeError("No serving bundle to load")
        app.state.models = models
        app.state.loaded_at = datetime.now().astimezone().isoformat(timespec="seconds")
        yield

    app = FastAPI(
        title="Friend recommendation API",
        summary="Who should this account follow? Link prediction on a directed follower graph.",
        description=(
            "Scores are model outputs on a fixed snapshot of the graph: higher is better, and "
            "they are comparable only within one model. `reasons` describe a pair (common "
            "followees, paths, ...); they are not attributions of the model's score. An "
            "account without any edge gets the most-followed accounts, marked "
            "`popularity_fallback`."
        ),
        lifespan=lifespan,
    )

    def models(request: Request) -> dict[str, Recommender]:
        return request.app.state.models

    def default(request: Request) -> Recommender:
        return next(iter(models(request).values()))

    def chosen(request: Request, model: str | None) -> Recommender:
        """Return the model named by run_id or name; the default if none is named."""
        if model is None:
            return default(request)
        loaded = models(request)
        if model in loaded:
            return loaded[model]
        for recommender in loaded.values():  # the first with that name
            if recommender.name == model:
                return recommender
        raise HTTPException(404, f"unknown model {model!r}; see GET /models")

    @app.get("/health", response_model=schemas.Health)
    def health(request: Request) -> dict:
        recommender = default(request)
        return {
            "status": "ok",
            "run_id": recommender.run_id,
            "model": recommender.name,
            "n_nodes": recommender.manifest["n_nodes"],
            "n_edges": recommender.manifest["n_edges"],
            "loaded_at": request.app.state.loaded_at,
        }

    @app.get("/models", response_model=list[schemas.ModelInfo])
    def list_models(request: Request) -> list[dict]:
        return [recommender.manifest for recommender in models(request).values()]

    # Declared before /nodes/{node_id}, which would otherwise claim the word "random".
    @app.get("/nodes/random", response_model=schemas.RandomNode, responses=_NOT_FOUND)
    def random_node(
        request: Request, bucket: schemas.Bucket = "warm", seed: int | None = None
    ) -> dict:
        if seed is not None and seed < 0:
            raise HTTPException(422, "seed must not be negative")
        try:
            node = default(request).random_node(bucket, seed)
        except EmptyBucketError as error:
            raise HTTPException(404, str(error)) from error
        return {"node_id": node, "bucket": bucket}

    @app.get("/nodes/{node_id}", response_model=schemas.NodeSummary, responses=_NOT_FOUND)
    def node(request: Request, node_id: int) -> dict:
        try:
            return asdict(default(request).node_info(node_id))
        except UnknownNodeError as error:
            raise HTTPException(404, str(error)) from error

    @app.get("/nodes/{node_id}/ego", response_model=schemas.EgoResponse, responses=_NOT_FOUND)
    def ego(
        request: Request,
        node_id: int,
        hops: Annotated[int, Query(ge=1, le=2)] = 1,
        max_neighbors: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> dict:
        started = time.perf_counter()
        try:
            found = default(request).ego_graph(node_id, hops, max_neighbors)
        except UnknownNodeError as error:
            raise HTTPException(404, str(error)) from error
        _log_request("ego", started, node=node_id, hops=hops)
        return {
            "center": found.center,
            "nodes": [{"node_id": n, "role": role} for n, role in found.nodes],
            "edges": [{"source": s, "target": t} for s, t in found.edges],
            "truncated": found.truncated,
        }

    @app.post("/predict_friends", response_model=schemas.PredictResponse, responses=_NOT_FOUND)
    def predict_friends(request: Request, body: schemas.PredictRequest) -> dict:
        started = time.perf_counter()
        recommender = chosen(request, body.model)
        try:
            found, hit = recommender.lookup(
                body.node_id, body.k, body.exclude_existing, body.explain
            )
        except UnknownNodeError as error:
            raise HTTPException(404, str(error)) from error
        elapsed = _log_request(
            "predict_friends",
            started,
            node=body.node_id,
            k=body.k,
            strategy=found.strategy,
            run_id=found.run_id,
            cache_hit=hit,
        )
        return {
            "node_id": found.node_id,
            "model": found.model,
            "run_id": found.run_id,
            "strategy": found.strategy,
            "latency_ms": round(elapsed, 3),
            "recommendations": [asdict(item) for item in found.items],
        }

    @app.post("/score_pairs", response_model=schemas.ScorePairsResponse, responses=_NOT_FOUND)
    def score_pairs(request: Request, body: schemas.ScorePairsRequest) -> dict:
        started = time.perf_counter()
        recommender = chosen(request, body.model)
        try:
            scores = recommender.score_pairs(body.pairs)
        except UnknownNodeError as error:
            raise HTTPException(404, str(error)) from error
        _log_request("score_pairs", started, pairs=len(body.pairs), run_id=recommender.run_id)
        return {"scores": scores.tolist(), "run_id": recommender.run_id}

    return app


app = create_app()
