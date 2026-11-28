"""The files of the Hugging Face Space (spec 09)."""

import importlib.util

import pytest
from omegaconf import OmegaConf


@pytest.fixture
def space(repo_root):
    spec = importlib.util.spec_from_file_location(
        "build_hf_space", repo_root / "scripts" / "build_hf_space.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_space_holds_code_and_results_only(space, tmp_path, repo_root):
    target = tmp_path / "space"
    files = space.build(target)
    assert {"README.md", "Dockerfile", "pyproject.toml", "uv.lock"} <= set(files)
    assert "app/streamlit_app.py" in files and "src/fblp/demo/client.py" in files
    assert "results/fb_results.csv" in files and ".streamlit/config.toml" in files
    tops = {name.split("/")[0] for name in files}
    assert not tops & {"data", "artifacts", "notebooks", ".claude", ".env"}
    banned = (".pt", ".joblib", ".npz", ".npy", ".parquet", ".pyc")
    assert not [name for name in files if name.endswith(banned) or "secrets" in name]
    # Everything the Dockerfile copies is there.
    for line in (target / "Dockerfile").read_text().splitlines():
        if line.startswith("COPY ") and "--from=" not in line:
            for source in line.split()[1:-1]:
                assert (target / source).exists(), source
    header = (target / "README.md").read_text().split("---")[1]
    settings = OmegaConf.create(header)
    assert settings.sdk == "docker" and settings.app_port == 7860
    assert space.build(target) == files  # a rebuild replaces it


def test_refuses_a_folder_it_did_not_build(space, tmp_path):
    (tmp_path / "keep.txt").write_text("mine")
    with pytest.raises(SystemExit, match="wasn't built"):
        space.build(tmp_path)
    assert (tmp_path / "keep.txt").read_text() == "mine"
