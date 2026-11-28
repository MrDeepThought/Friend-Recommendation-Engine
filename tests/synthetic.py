"""A small synthetic graph and configs that write only to a temporary folder."""

from pathlib import Path

import numpy as np
import pandas as pd

from fblp.config import load_cfg


def random_edges(num_nodes: int, num_edges: int, seed: int = 0) -> list[tuple[int, int]]:
    """Edges with communities, so that there is something to learn."""
    rng = np.random.default_rng(seed)
    chosen: set[tuple[int, int]] = set()
    while len(chosen) < num_edges:
        u = int(rng.integers(0, num_nodes))
        if rng.random() < 0.9:  # mostly within a block of 20 nodes
            v = int(u // 20 * 20 + rng.integers(0, 20))
        else:
            v = int(rng.integers(0, num_nodes))
        if u != v and v < num_nodes:
            chosen.add((u, v))
    return sorted(chosen)


def config_factory(root: Path, pendants: int = 0):
    """Return ``make(*overrides, model=...)`` composing configs for a graph under ``root``.

    ``pendants`` extra nodes each follow one other node and have no other edge, so some of
    them have no edge at all in a message-passing graph.
    """
    raw = root / "edges.csv"
    edges = random_edges(300, 2500) + [(300 + i, i) for i in range(pendants)]
    pd.DataFrame(edges, columns=["source_node", "destination_node"]).to_csv(raw, index=False)

    def make(*overrides: str, model: str = "heuristic"):
        return load_cfg(
            [
                "data=fb_tiny",
                "data.graph_sample.n_nodes=250",
                "data.graph_sample.n_seeds=5",
                "data.ranking.n_neg=10",
                "data.ranking.n_queries=40",
                f"model={model}",
                "logger.wandb.mode=disabled",
                "eval.latency_queries=5",
                f"paths.raw_edges='{raw}'",
                f"paths.processed='{root / 'processed'}'",
                f"paths.results='{root / 'results'}'",
                f"paths.artifacts='{root / 'artifacts'}'",
                *overrides,
            ]
        )

    return make
