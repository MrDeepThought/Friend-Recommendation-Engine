"""Tests for the Hydra compose helpers."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from fblp.config import find_repo_root, load_cfg


def test_find_repo_root(repo_root):
    assert find_repo_root() == repo_root
    assert find_repo_root(repo_root / "tests") == repo_root


def test_find_repo_root_fails_outside_a_project(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_repo_root(tmp_path)


def test_default_config(repo_root):
    cfg = load_cfg()
    assert (cfg.seed, cfg.device, cfg.use_heuristics) == (42, "auto", False)
    assert cfg.data.name == "fb_sample"
    assert cfg.model.name == "graphsage"
    assert cfg.node_features.name == "node_default"
    assert cfg.link_features.name == "link_default"
    assert Path(cfg.paths.root) == repo_root
    assert Path(cfg.paths.raw_edges) == repo_root / "data" / "train.csv"
    assert Path(cfg.paths.processed) == repo_root / "data" / "processed"
    assert Path(cfg.paths.results) == repo_root / "results"


def test_config_resolves_completely():
    container = OmegaConf.to_container(load_cfg(["data=fb_tiny"]), resolve=True)
    assert all(Path(value).is_absolute() for value in container["paths"].values())


def test_paths_do_not_depend_on_the_working_directory(tmp_path, monkeypatch, repo_root):
    monkeypatch.chdir(tmp_path)
    assert Path(load_cfg().paths.root) == repo_root


def test_value_overrides():
    cfg = load_cfg(["seed=7", "device=cpu", "use_heuristics=true"])
    assert (cfg.seed, cfg.device, cfg.use_heuristics) == (7, "cpu", True)


def test_absolute_root_override(tmp_path):
    cfg = load_cfg([f"paths.root='{tmp_path}'"])
    assert Path(cfg.paths.processed) == tmp_path.resolve() / "data" / "processed"


def test_absolute_data_path_override_is_kept(tmp_path):
    cfg = load_cfg([f"paths.raw_edges='{tmp_path / 'edges.csv'}'"])
    assert Path(cfg.paths.raw_edges) == tmp_path / "edges.csv"


def test_relative_root_override_is_relative_to_the_repo(repo_root):
    cfg = load_cfg(["paths.root=sub"])
    assert Path(cfg.paths.root) == repo_root / "sub"
