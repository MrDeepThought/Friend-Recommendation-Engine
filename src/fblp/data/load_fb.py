"""Load the raw directed follower edge list into a PyG graph with contiguous node IDs."""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

logger = logging.getLogger(__name__)

COLUMNS = ("source_node", "destination_node")


@dataclass(frozen=True)
class LoadedGraph:
    """A directed graph plus the mapping between raw and contiguous node IDs.

    Attributes:
        data: ``Data(edge_index=[2, E], num_nodes=N)``. Edge ``u -> v`` means u follows v.
        id_map: ``id_map[raw_id]`` is the new ID, or -1 if the raw ID isn't in the graph.
        inv_map: ``inv_map[new_id]`` is the raw ID.
        n_self_loops: Self-loops dropped while loading.
        n_duplicates: Repeated directed edges dropped while loading.
    """

    data: Data
    id_map: np.ndarray
    inv_map: np.ndarray
    n_self_loops: int
    n_duplicates: int


def make_id_map(inv_map: np.ndarray) -> np.ndarray:
    """Return the raw -> new lookup array for a new -> raw array (-1 where absent)."""
    size = int(inv_map.max()) + 1 if inv_map.size else 0
    id_map = np.full(size, -1, dtype=np.int64)
    id_map[inv_map] = np.arange(inv_map.size, dtype=np.int64)
    return id_map


def load_fb(path: str | Path) -> LoadedGraph:
    """Read a ``source_node,destination_node`` CSV as a directed graph.

    Self-loops and duplicate directed edges are dropped, then raw node IDs are remapped to
    ``0..N-1`` in increasing raw-ID order. The first occurrence of each edge is kept, in
    file order.

    Args:
        path: The CSV file. It is only read.

    Returns:
        The graph and its ID maps.

    Raises:
        ValueError: If the columns are wrong, an ID is negative or no edge remains.
    """
    df = pd.read_csv(path, engine="pyarrow")
    if tuple(df.columns) != COLUMNS:
        raise ValueError(f"{path} must have the header {','.join(COLUMNS)}, got {list(df.columns)}")
    if not all(pd.api.types.is_integer_dtype(df[column]) for column in COLUMNS):
        raise ValueError(f"{path} must hold integer node IDs without missing values")
    df = df.astype("int64")
    if len(df) and df.to_numpy().min() < 0:
        raise ValueError(f"{path} contains negative node IDs")

    n_rows = len(df)
    df = df[df[COLUMNS[0]] != df[COLUMNS[1]]]
    n_self_loops = n_rows - len(df)
    df = df.drop_duplicates()
    n_duplicates = n_rows - n_self_loops - len(df)
    if df.empty:
        raise ValueError(f"{path} contains no edges after cleaning")

    raw = np.concatenate([df[COLUMNS[0]].to_numpy(), df[COLUMNS[1]].to_numpy()])
    inv_map, new = np.unique(raw, return_inverse=True)
    edge_index = torch.from_numpy(new.reshape(2, -1).astype(np.int64))

    logger.info(
        "Loaded %s: %d rows, dropped %d self-loops and %d duplicates; %d nodes, %d edges",
        path,
        n_rows,
        n_self_loops,
        n_duplicates,
        inv_map.size,
        edge_index.size(1),
    )
    return LoadedGraph(
        data=Data(edge_index=edge_index, num_nodes=int(inv_map.size)),
        id_map=make_id_map(inv_map),
        inv_map=inv_map,
        n_self_loops=n_self_loops,
        n_duplicates=n_duplicates,
    )
