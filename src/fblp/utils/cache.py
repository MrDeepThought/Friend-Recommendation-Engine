"""Config-hash keyed caches under ``data/processed/<name>/<key>/``."""

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

KEY_LENGTH = 10


def cache_key(cfg_subtree: Any) -> str:
    """Return a short SHA1 of the resolved YAML of a config subtree.

    Keys are sorted, so the order in which fields were written doesn't matter.

    Args:
        cfg_subtree: An OmegaConf node, or a plain dict or list.

    Returns:
        The first ``KEY_LENGTH`` hex characters of the digest.
    """
    cfg = cfg_subtree if OmegaConf.is_config(cfg_subtree) else OmegaConf.create(cfg_subtree)
    text = OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:KEY_LENGTH]


def cache_dir(processed_root: str | Path, name: str, key: str) -> Path:
    """Return ``<processed_root>/<name>/<key>``, creating it if needed."""
    path = Path(processed_root) / name / key
    path.mkdir(parents=True, exist_ok=True)
    return path


def _prepare(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_tensors(obj: Any, path: str | Path) -> None:
    """Save a tensor, or a container of tensors and plain Python values."""
    torch.save(obj, _prepare(path))


def load_tensors(path: str | Path) -> Any:
    """Load a file written by :func:`save_tensors` onto the CPU.

    Uses ``weights_only=True``, so arbitrary pickled objects are rejected.
    """
    return torch.load(path, map_location="cpu", weights_only=True)


def save_parquet(df: pd.DataFrame, path: str | Path) -> None:
    """Save a DataFrame as parquet."""
    df.to_parquet(_prepare(path), engine="pyarrow")


def load_parquet(path: str | Path) -> pd.DataFrame:
    """Load a parquet file into a DataFrame."""
    return pd.read_parquet(path, engine="pyarrow")


def save_npz(path: str | Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Save named arrays to a compressed ``.npz`` file at exactly ``path``."""
    # Writing through a file handle stops NumPy from appending ".npz" to the name.
    with _prepare(path).open("wb") as handle:
        np.savez_compressed(handle, **arrays)


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Load every array of an ``.npz`` file into a dict."""
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}
