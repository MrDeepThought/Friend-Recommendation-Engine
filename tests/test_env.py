"""Environment smoke tests: imports, config composition, devices and repo hygiene."""

import importlib
import shutil
import subprocess

import pytest
import torch
from conftest import REPO_ROOT

from fblp.config import load_cfg
from fblp.utils.device import get_device

MODULES = [
    "fblp",
    "fblp.config",
    "fblp.data",
    "fblp.features",
    "fblp.eval",
    "fblp.models",
    "fblp.utils.cache",
    "fblp.utils.device",
    "fblp.utils.env",
    "fblp.utils.logging",
    "fblp.utils.seed",
]


def options(group: str) -> list[str]:
    return sorted(path.stem for path in (REPO_ROOT / "configs" / group).glob("*.yaml"))


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    importlib.import_module(module)


def test_expected_config_options_exist():
    assert options("data") == ["fb_full", "fb_legacy_like", "fb_sample", "fb_tiny", "ogb_collab"]
    assert options("model") == ["gatv2", "graphsage", "heuristic", "node2vec"]


@pytest.mark.parametrize("name", options("data"))
def test_every_data_config_composes(name):
    assert load_cfg([f"data={name}"]).data.name == name


@pytest.mark.parametrize("name", options("model"))
def test_every_model_config_composes(name):
    assert load_cfg([f"model={name}"]).model.name == name


def test_auto_device_is_usable():
    device = get_device("auto")
    assert device.type in {"cpu", "mps", "cuda"}
    assert torch.ones(2, device=device).sum().item() == 2


@pytest.mark.skipif(shutil.which("git") is None, reason="git isn't installed")
@pytest.mark.parametrize(
    ("path", "ignored"),
    [
        ("data/train.csv", True),
        ("data/processed/fb/abc/splits.pt", True),
        ("artifacts/run/config.yaml", True),
        ("configs/data/fb_new.yaml", False),
        ("src/fblp/data/new_module.py", False),
        ("src/fblp/data/__pycache__/new_module.pyc", True),
    ],
)
def test_gitignore_rules(repo_root, path, ignored):
    if not (repo_root / ".git").exists():
        pytest.skip("not a git checkout")
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", "--no-index", path], cwd=repo_root, check=False
    )
    assert result.returncode == (0 if ignored else 1)
