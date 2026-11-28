"""Hydra compose helpers, so notebooks and the CLI share the same configs."""

from collections.abc import Sequence
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

_HYDRA_PREFIX = "${hydra:"


def find_repo_root(start: Path | None = None) -> Path:
    """Return the closest folder at or above ``start`` that contains ``pyproject.toml``.

    Args:
        start: File or folder to search from. Defaults to this module's location.

    Raises:
        FileNotFoundError: If no parent folder contains ``pyproject.toml``.
    """
    start = Path(start or __file__).resolve()
    for folder in (start, *start.parents):
        if (folder / "pyproject.toml").is_file():
            return folder
    raise FileNotFoundError(f"No pyproject.toml found at or above {start}")


def resolve_paths(cfg: DictConfig, root: Path | None = None) -> DictConfig:
    """Make every entry of ``cfg.paths`` absolute, modifying ``cfg`` in place.

    ``paths.root`` defaults to ``${hydra:runtime.cwd}``, which isn't available under
    ``compose()``, so that default is replaced with the repository root. A root set by
    the user is kept. Relative paths are taken relative to the root.

    Args:
        cfg: A config with a ``paths`` section.
        root: Repository root. Found from this module's location if omitted.

    Returns:
        The same config object.
    """
    root = Path(root) if root else find_repo_root()
    raw_root = OmegaConf.to_container(cfg.paths, resolve=False)["root"]
    if not str(raw_root).startswith(_HYDRA_PREFIX):
        root = root / Path(cfg.paths.root).expanduser()  # an absolute value replaces root
    cfg.paths.root = str(root.resolve())

    for key in cfg.paths:
        if key != "root":
            path = Path(cfg.paths[key]).expanduser()
            cfg.paths[key] = str(Path(cfg.paths.root) / path)
    return cfg


# The data seeds of the Facebook presets and of ``data=ogb_collab``.
FB_DATA_SEEDS = ("seed", "graph_sample.seed", "split.seed", "ranking.seed")
OGB_DATA_SEEDS = ("seed", "ogb.seed", "ranking.seed")


def seed_overrides(seed: int, data_seed: int, fields: Sequence[str] = FB_DATA_SEEDS) -> list[str]:
    """Return overrides that change the model seed while keeping the data.

    ``seed`` also drives the graph sample, the split and the ranking sets. Pinning those to
    ``data_seed`` reuses the same data and cached features, so a rerun measures only what the
    model seed changes: initialisation, batch order, walks, the parameter search and the draw
    of training negatives.

    Args:
        seed: The model seed.
        data_seed: The seed the data was built with.
        fields: The data config's seeds: ``FB_DATA_SEEDS`` or ``OGB_DATA_SEEDS``.
    """
    data = fields
    return [f"seed={seed}", *(f"data.{name}={data_seed}" for name in data)]


def load_cfg(overrides: list[str] | None = None) -> DictConfig:
    """Compose ``configs/config.yaml`` with Hydra overrides and absolute paths.

    Args:
        overrides: Hydra override strings, e.g. ``["data=fb_tiny", "seed=1"]``.

    Returns:
        The composed config.
    """
    root = find_repo_root()
    with initialize_config_dir(config_dir=str(root / "configs"), version_base="1.3"):
        cfg = compose(config_name="config", overrides=list(overrides or []))
    return resolve_paths(cfg, root)
