"""Cold-start bucket labels for evaluation pairs (reused by spec 07)."""

import logging

import numpy as np
import pandas as pd
import torch

logger = logging.getLogger(__name__)

BUCKETS = ("warm", "mixed", "cold")


def node_degrees(mp: torch.Tensor, num_nodes: int) -> np.ndarray:
    """Return in-degree plus out-degree of every node in a message-passing graph."""
    return np.bincount(mp.numpy().ravel(), minlength=num_nodes)


def label_pairs(src: np.ndarray, dst: np.ndarray, degrees: np.ndarray) -> pd.DataFrame:
    """Label pairs by how many endpoints have at least one edge in the feature graph.

    Args:
        src, dst: The pair endpoints.
        degrees: Total degree of every node in the split's message-passing graph.

    Returns:
        ``src, dst, deg_src, deg_dst, min_deg, bucket``, with ``bucket`` one of ``warm``
        (both endpoints have edges), ``mixed`` (exactly one) or ``cold`` (neither).
    """
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    deg_src, deg_dst = degrees[src], degrees[dst]
    n_isolated = (deg_src == 0).astype(np.int8) + (deg_dst == 0).astype(np.int8)
    return pd.DataFrame(
        {
            "src": src,
            "dst": dst,
            "deg_src": deg_src,
            "deg_dst": deg_dst,
            "min_deg": np.minimum(deg_src, deg_dst),
            "bucket": np.array(BUCKETS)[n_isolated],
        }
    )


def binary_buckets(pos: torch.Tensor, neg: torch.Tensor, degrees: np.ndarray) -> pd.DataFrame:
    """Label a binary set. Rows are the positives followed by the negatives."""
    pairs = torch.cat([pos, neg], dim=1).numpy()
    table = label_pairs(pairs[0], pairs[1], degrees)
    table.insert(2, "label", np.repeat(np.array([1, 0], dtype=np.int8), [pos.size(1), neg.size(1)]))
    return table


def ranking_buckets(queries: pd.DataFrame, degrees: np.ndarray) -> pd.DataFrame:
    """Label each ranking query with the bucket of its positive pair."""
    table = label_pairs(queries["src"].to_numpy(), queries["dst"].to_numpy(), degrees)
    table.insert(0, "query_id", queries["query_id"].to_numpy())
    table["n_hard_actual"] = queries["n_hard_actual"].to_numpy()
    return table


def bucket_counts(table: pd.DataFrame) -> dict[str, int]:
    """Count rows per bucket, including empty buckets."""
    counts = table["bucket"].value_counts()
    return {bucket: int(counts.get(bucket, 0)) for bucket in BUCKETS}


def log_bucket_counts(name: str, table: pd.DataFrame, min_positives: int) -> dict[str, int]:
    """Log the positives per bucket and warn about buckets too small to report reliably.

    Args:
        name: Evaluation set name, used in the messages.
        table: A binary or ranking bucket table.
        min_positives: Warn below this many positives.

    Returns:
        Positives per bucket. Every row of a ranking table is one positive.
    """
    positives = table[table["label"] == 1] if "label" in table else table
    counts = bucket_counts(positives)
    logger.info("%s positives per bucket: %s", name, counts)
    for bucket, count in counts.items():
        if count < min_positives:
            logger.warning(
                "%s: only %d positives in the %s bucket; its metrics are unreliable",
                name,
                count,
                bucket,
            )
    return counts
