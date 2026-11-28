"""One small trained run of every kind of model, and their serving bundles, for the tests."""

from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig
from synthetic import config_factory

from fblp import train
from fblp.serve.bundle import build_bundle

# name -> (model, overrides)
RUNS = {
    "heuristic-rf": ("heuristic", ["model.classifier=rf", "model.rf.search.n_estimators.high=110"]),
    "heuristic-mlp": ("heuristic", ["model.classifier=mlp", "+model.mlp.fixed.max_iter=10"]),
    "node2vec": ("node2vec", ["model.classifier=xgb"]),
    "node2vec-h": ("node2vec", ["model.classifier=xgb", "use_heuristics=true"]),
    "graphsage": ("graphsage", []),
    "gatv2-h": ("gatv2", ["use_heuristics=true"]),
}


@dataclass
class Serving:
    """Trained runs and the bundles built from them.

    Attributes:
        configs: The config each run was trained with.
        run_ids: ``{name: run_id}``.
        full: ``{name: bundle folder}`` on the full graph.
        test: ``{name: bundle folder}`` on ``test_mp``.
    """

    root: Path
    configs: dict[str, DictConfig]
    run_ids: dict[str, str]
    full: dict[str, Path]
    test: dict[str, Path]


def build(root: Path) -> Serving:
    """Train every run on one synthetic graph under ``root`` and bundle it twice."""
    factory = config_factory(root, pendants=60)

    def make(*overrides: str, model: str = "heuristic") -> DictConfig:
        return factory(
            "data.graph_sample.mode=none",
            "device=cpu",
            f"serve.output_dir='{root / 'serving'}'",
            *overrides,
            model=model,
        )

    configs, run_ids, full, test = {}, {}, {}, {}
    for name, (model, overrides) in RUNS.items():
        extra = {
            "heuristic": ["model.n_iter=1"],
            "node2vec": ["model.n_iter=1", "model.epochs=1", "model.walks_per_node=2"],
        }.get(model, ["trainer.max_epochs=1"])
        configs[name] = make(*overrides, *extra, model=model)
        run_ids[name] = train.run(configs[name])["run_id"]
        for graph, bundles in (("full", full), ("test_mp", test)):
            cfg = make(f"serve.graph={graph}")
            bundles[name] = build_bundle(
                cfg, run_ids[name], root / "serving" / f"{run_ids[name]}-{graph}"
            )
    return Serving(root, configs, run_ids, full, test)
