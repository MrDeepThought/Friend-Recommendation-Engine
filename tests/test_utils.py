"""Tests for seeding, device selection, caching and the environment report."""

import os
import random
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

import fblp
from fblp.utils import cache, env
from fblp.utils.device import get_device
from fblp.utils.seed import seed_everything

HAS_MPS = torch.backends.mps.is_available()


# --- seed ---------------------------------------------------------------------------


def _draw():
    return random.random(), np.random.rand(3).tolist(), torch.rand(3).tolist()


def test_seed_everything_is_reproducible():
    seed_everything(123)
    first = _draw()
    seed_everything(123)
    assert _draw() == first
    seed_everything(124)
    assert _draw() != first


# --- device -------------------------------------------------------------------------


def test_cpu_override():
    assert get_device("cpu") == torch.device("cpu")
    assert get_device(" CPU ") == torch.device("cpu")


def test_unknown_device_is_rejected():
    with pytest.raises(ValueError, match="Unknown device"):
        get_device("tpu")


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_preference_order(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert get_device("auto").type == expected


@pytest.mark.parametrize("pref", ["cuda", "mps"])
def test_unavailable_accelerator_raises(monkeypatch, pref):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="isn't available"):
        get_device(pref)


def test_mps_warns_when_fallback_is_too_late(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(fblp, "MPS_FALLBACK_TOO_LATE", True)
    with pytest.warns(RuntimeWarning, match="has no effect"):
        get_device("mps")


def test_mps_does_not_warn_when_fallback_is_in_time(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(fblp, "MPS_FALLBACK_TOO_LATE", False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        get_device("mps")


def _run_python(code: str, **env_vars: str) -> str:
    """Run ``code`` in a fresh interpreter without an inherited MPS fallback setting."""
    environment = {k: v for k, v in os.environ.items() if k != fblp.MPS_FALLBACK_VAR}
    environment.update(env_vars)
    result = subprocess.run(
        [sys.executable, "-c", code], env=environment, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


@pytest.mark.parametrize(
    ("code", "env_vars", "expected"),
    [
        ("import fblp", {}, "1 False"),
        ("import fblp", {"PYTORCH_ENABLE_MPS_FALLBACK": "0"}, "0 False"),
        ("import torch, fblp", {}, "1 True"),
        ("import torch, fblp", {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}, "1 False"),
    ],
)
def test_mps_fallback_set_on_import(code, env_vars, expected):
    report = "import os; print(os.environ[fblp.MPS_FALLBACK_VAR], fblp.MPS_FALLBACK_TOO_LATE)"
    assert _run_python(f"{code}; {report}", **env_vars) == expected


@pytest.mark.skipif(not HAS_MPS, reason="needs Apple MPS")
def test_unsupported_mps_operator_falls_back_to_cpu():
    code = (
        "import fblp, torch; "
        "torch.linalg.eig(torch.eye(2, device='mps')); "  # not implemented on MPS
        "print('ok')"
    )
    assert _run_python(code) == "ok"


# --- cache --------------------------------------------------------------------------


def test_cache_key_is_short_and_ignores_field_order():
    key = cache.cache_key(OmegaConf.create({"a": 1, "b": {"c": 2, "d": 3}}))
    assert len(key) == cache.KEY_LENGTH
    int(key, 16)
    assert cache.cache_key({"b": {"d": 3, "c": 2}, "a": 1}) == key
    assert cache.cache_key({"a": 2, "b": {"c": 2, "d": 3}}) != key


def test_cache_key_uses_resolved_values():
    cfg = OmegaConf.create({"seed": 1, "data": {"seed": "${seed}"}})
    assert cache.cache_key(cfg.data) == cache.cache_key({"seed": 1})
    cfg.seed = 2
    assert cache.cache_key(cfg.data) == cache.cache_key({"seed": 2})


def test_cache_dir(tmp_path):
    path = cache.cache_dir(tmp_path, "fb", "abc123")
    assert path == tmp_path / "fb" / "abc123"
    assert path.is_dir()


def test_tensor_round_trip(tmp_path):
    path = tmp_path / "nested" / "splits.pt"
    cache.save_tensors({"edges": torch.arange(6).reshape(2, 3), "num_nodes": 3}, path)
    loaded = cache.load_tensors(path)
    assert torch.equal(loaded["edges"], torch.arange(6).reshape(2, 3))
    assert loaded["num_nodes"] == 3


def test_parquet_round_trip(tmp_path):
    df = pd.DataFrame({"src": [1, 2], "score": [0.5, 0.25], "bucket": ["warm", "cold"]})
    path = tmp_path / "nested" / "table.parquet"
    cache.save_parquet(df, path)
    pd.testing.assert_frame_equal(cache.load_parquet(path), df)


@pytest.mark.parametrize("filename", ["arrays.npz", "arrays.bin"])
def test_npz_round_trip(tmp_path, filename):
    path = tmp_path / "nested" / filename
    cache.save_npz(path, {"ids": np.arange(4), "weights": np.ones((2, 2))})
    loaded = cache.load_npz(path)
    assert set(loaded) == {"ids", "weights"}
    np.testing.assert_array_equal(loaded["ids"], np.arange(4))
    np.testing.assert_array_equal(loaded["weights"], np.ones((2, 2)))


# --- environment report -------------------------------------------------------------


@pytest.mark.parametrize(
    ("installed", "sampling", "walks"),
    [
        (set(), False, False),
        ({"pyg_lib"}, True, True),
        ({"torch_sparse"}, True, False),
        ({"torch_cluster"}, False, True),
    ],
)
def test_capability_flags(monkeypatch, installed, sampling, walks):
    monkeypatch.setattr(env, "import_error", lambda name: None if name in installed else "missing")
    capabilities = env.get_capabilities()
    assert capabilities["neighbor_sampling_available"] is sampling
    assert capabilities["pyg_random_walk_available"] is walks


def test_import_error():
    assert env.import_error("math") is None
    assert "ModuleNotFoundError" in env.import_error("fblp_no_such_module")


def test_report_mentions_every_item():
    report = env.format_report()
    expected = [*env.get_versions(), *env.PYG_EXTENSIONS, "mps_available", "cuda_available"]
    expected += ["neighbor_sampling_available", "pyg_random_walk_available"]
    assert all(item in report for item in expected)
