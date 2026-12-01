"""How the demo reaches a model: over the HTTP API, or in its own process.

Both clients return the same JSON shapes. The environment chooses (see
:func:`client_from_environment`):

======================  ===============================================================
``FBLP_BACKEND``        ``local`` (default) or ``api``
``FBLP_API_URL``        ``api``: the server, default ``http://localhost:8000``
``FBLP_BUNDLE_DIR(S)``  ``local``: serving bundle folder(s), the default model's first
``FBLP_BUNDLE_REPO``    ``local``, if no folder is given: a Hugging Face model repo that
                        holds one bundle; downloaded at startup
``FBLP_CACHE_DIR``      where to keep that download (the Hugging Face cache if unset)
``FBLP_TORCH_THREADS``  ``local``: PyTorch threads (default 2)
======================  ===============================================================

A bundle holds a pickled model, and loading a pickle runs code: point ``FBLP_BUNDLE_REPO``
only at a repository you control.
"""

import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

import httpx
from pydantic import ValidationError

from fblp.serve import schemas

DEFAULT_API_URL = "http://localhost:8000"
TIMEOUT_SECONDS = 10.0
BACKENDS = ("local", "api")
MAX_EGO_NEIGHBORS = 200


class DemoError(Exception):
    """Something the user of the demo should be told, in words they can act on."""


class BackendError(DemoError):
    """The backend can't be reached, or failed."""


class NotFoundError(DemoError):
    """An unknown node or model, or no node of the wanted kind."""


class DemoClient(Protocol):
    """What the demo needs from a model."""

    cache_key: str

    def models(self) -> list[dict]: ...

    def random_node(self, bucket: str, seed: int | None = None) -> int: ...

    def node_info(self, node_id: int) -> dict: ...

    def ego(self, node_id: int, hops: int = 1, max_neighbors: int = 50) -> dict: ...

    def recommend(
        self, node_id: int, k: int = 10, model: str | None = None, explain: bool = True
    ) -> dict: ...


class ApiClient:
    """Calls the service of spec 08.

    Args:
        base_url: Where it listens.
        timeout: Seconds to wait for an answer.
        http: An ``httpx``-like client to use instead (for the tests).
    """

    def __init__(
        self, base_url: str = DEFAULT_API_URL, timeout: float = TIMEOUT_SECONDS, http: Any = None
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_key = f"api:{self.base_url}"
        self._http = http or httpx.Client(base_url=self.base_url, timeout=timeout)

    def _request(self, method: str, path: str, **arguments: Any) -> Any:
        try:
            reply = self._http.request(method, path, **arguments)
        except httpx.TimeoutException as error:
            raise BackendError(f"The API at {self.base_url} didn't answer in time.") from error
        except httpx.HTTPError as error:
            raise BackendError(
                f"Can't reach the API at {self.base_url}. Is it running? (docker compose up api)"
            ) from error
        if reply.status_code < 400:
            return reply.json()
        try:
            detail = reply.json()["detail"]
        except (ValueError, KeyError, TypeError):
            detail = f"HTTP {reply.status_code}"
        if reply.status_code == 404:
            raise NotFoundError(str(detail))
        if reply.status_code == 422:
            raise DemoError(f"The API rejected the request: {detail}")
        raise BackendError(f"The API failed: {detail}")

    def models(self) -> list[dict]:
        return self._request("GET", "/models")

    def random_node(self, bucket: str, seed: int | None = None) -> int:
        params = {"bucket": bucket} | ({} if seed is None else {"seed": seed})
        return self._request("GET", "/nodes/random", params=params)["node_id"]

    def node_info(self, node_id: int) -> dict:
        return self._request("GET", f"/nodes/{int(node_id)}")

    def ego(self, node_id: int, hops: int = 1, max_neighbors: int = 50) -> dict:
        params = {"hops": hops, "max_neighbors": max_neighbors}
        return self._request("GET", f"/nodes/{int(node_id)}/ego", params=params)

    def recommend(
        self, node_id: int, k: int = 10, model: str | None = None, explain: bool = True
    ) -> dict:
        body = {"node_id": int(node_id), "k": k, "model": model, "explain": explain}
        return self._request("POST", "/predict_friends", json=body)


def _dump(schema: type, payload: Mapping) -> dict:
    """Return a payload as the API would send it: filtered and typed by its response model."""
    return schema.model_validate(payload).model_dump(mode="json")


class LocalClient:
    """Runs the engine of spec 08 in this process.

    Args:
        bundle_dirs: Serving bundle folders; the first is the default model.

    Raises:
        DemoError: If a bundle can't be loaded.
    """

    def __init__(self, bundle_dirs: str | Path | Sequence[str | Path]) -> None:
        # Imported here: the engine pulls in the model libraries, which ``api`` mode
        # doesn't need.
        from fblp.serve.engine import Recommender

        if isinstance(bundle_dirs, str | Path):
            bundle_dirs = [bundle_dirs]
        self._models: dict[str, Any] = {}
        for folder in bundle_dirs:
            try:
                model = Recommender.load(folder)
            except (OSError, ValueError) as error:
                raise DemoError(f"Can't load the bundle at {folder}: {error}") from error
            if model.run_id in self._models:
                raise DemoError(f"Two bundles hold the run {model.run_id}")
            self._models[model.run_id] = model
        if not self._models:
            raise DemoError("No serving bundle to load")
        self.cache_key = "local:" + ",".join(str(folder) for folder in bundle_dirs)

    @property
    def _default(self):
        return next(iter(self._models.values()))

    def _node_call(self, call, *arguments):
        """Call an engine method, translating its errors."""
        from fblp.serve.engine import EmptyBucketError, UnknownNodeError

        try:
            return call(*arguments)
        except (UnknownNodeError, EmptyBucketError) as error:
            raise NotFoundError(str(error)) from error
        except ValueError as error:
            raise DemoError(str(error)) from error

    def models(self) -> list[dict]:
        return [_dump(schemas.ModelInfo, model.manifest) for model in self._models.values()]

    def random_node(self, bucket: str, seed: int | None = None) -> int:
        if seed is not None and seed < 0:
            raise DemoError("seed must not be negative")
        return self._node_call(self._default.random_node, bucket, seed)

    def node_info(self, node_id: int) -> dict:
        info = self._node_call(self._default.node_info, int(node_id))
        return _dump(schemas.NodeSummary, asdict(info))

    def ego(self, node_id: int, hops: int = 1, max_neighbors: int = 50) -> dict:
        from fblp.serve.payloads import ego_payload

        if not 1 <= max_neighbors <= MAX_EGO_NEIGHBORS:
            raise DemoError(f"max_neighbors must be between 1 and {MAX_EGO_NEIGHBORS}")
        found = self._node_call(self._default.ego_graph, int(node_id), hops, max_neighbors)
        return _dump(schemas.EgoResponse, ego_payload(found))

    def recommend(
        self, node_id: int, k: int = 10, model: str | None = None, explain: bool = True
    ) -> dict:
        from fblp.serve.payloads import choose_model, predict_payload

        started = time.perf_counter()
        try:
            request = schemas.PredictRequest(node_id=node_id, k=k, model=model, explain=explain)
        except ValidationError as error:
            raise DemoError(f"Invalid request: {error}") from error
        recommender = choose_model(self._models, request.model)
        if recommender is None:
            raise NotFoundError(f"unknown model {model!r}")
        found = self._node_call(
            recommender.recommend,
            request.node_id,
            request.k,
            request.exclude_existing,
            request.explain,
        )
        elapsed = 1000 * (time.perf_counter() - started)
        return _dump(schemas.PredictResponse, predict_payload(found, elapsed))


def download_bundle(repo_id: str, cache_dir: str | None = None) -> str:
    """Download a bundle from a Hugging Face model repository and return its folder.

    A private repository needs the ``HF_TOKEN`` environment variable.

    Raises:
        DemoError: If the download fails.
    """
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo_id=repo_id, cache_dir=cache_dir or None)
    except Exception as error:  # network, authentication and repository errors
        raise DemoError(
            f"Can't download the bundle from {repo_id}: {type(error).__name__}. "
            "Check FBLP_BUNDLE_REPO and, for a private repository, HF_TOKEN."
        ) from error


def client_from_environment() -> DemoClient:
    """Return the client chosen by the environment (see the module docstring).

    Raises:
        DemoError: If the settings are incomplete or the bundle can't be loaded.
    """
    backend = os.environ.get("FBLP_BACKEND", "local").strip() or "local"
    if backend not in BACKENDS:
        raise DemoError(f"Unknown FBLP_BACKEND {backend!r}; use one of {BACKENDS}")
    if backend == "api":
        return ApiClient(os.environ.get("FBLP_API_URL", "").strip() or DEFAULT_API_URL)

    import torch

    from fblp.serve.payloads import THREADS_VARIABLE, bundle_dirs_from_environment

    torch.set_num_threads(int(os.environ.get(THREADS_VARIABLE, "2")))
    try:
        folders = bundle_dirs_from_environment()
    except RuntimeError as error:
        repo = os.environ.get("FBLP_BUNDLE_REPO", "").strip()
        if not repo:
            raise DemoError(f"{error}. Or set FBLP_BUNDLE_REPO.") from error
        folders = [download_bundle(repo, os.environ.get("FBLP_CACHE_DIR"))]
    return LocalClient(folders)
