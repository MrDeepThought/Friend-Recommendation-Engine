"""The asymmetric link decoder and the scaling of its heuristic inputs (spec 06, 3.1 and 3.3)."""

from collections.abc import Sequence

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn


class LinkDecoder(nn.Module):
    """``MLP([z_s, z_d, z_s * z_d] (+ h_sd)) -> logit``.

    The concatenation keeps the order of the pair, so ``s -> d`` and ``d -> s`` score
    differently. The variants with and without heuristics differ only in ``h_sd``. A
    ``symmetric`` decoder, for undirected graphs, averages the logits of both orders, each
    with the same ``h_sd``.

    Args:
        embedding_dim: Width of the node embeddings.
        n_heuristics: Number of link heuristics per pair; 0 for none.
        hidden_dim: Width of the hidden layers.
        num_layers: Number of hidden layers.
        dropout: Dropout after each hidden layer.
        symmetric: Score ``(f(s, d) + f(d, s)) / 2``.
    """

    def __init__(
        self,
        embedding_dim: int,
        n_heuristics: int = 0,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        symmetric: bool = False,
    ) -> None:
        super().__init__()
        self.n_heuristics = n_heuristics
        self.symmetric = bool(symmetric)
        layers: list[nn.Module] = []
        width = 3 * embedding_dim + n_heuristics
        for _ in range(num_layers):
            layers += [nn.Linear(width, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            width = hidden_dim
        layers.append(nn.Linear(width, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, z_src: Tensor, z_dst: Tensor, h: Tensor | None = None) -> Tensor:
        """Return one logit per pair.

        Args:
            z_src, z_dst: ``[P, D]`` embeddings of the sources and the destinations.
            h: ``[P, n_heuristics]`` scaled heuristics; ``None`` if the decoder takes none.

        Raises:
            ValueError: If ``h`` doesn't match ``n_heuristics``.
        """
        given = 0 if h is None else h.size(1)
        if given != self.n_heuristics:
            raise ValueError(f"The decoder takes {self.n_heuristics} heuristics, got {given}")
        logits = self._logits(z_src, z_dst, h)
        if self.symmetric:
            logits = (logits + self._logits(z_dst, z_src, h)) / 2
        return logits

    def _logits(self, z_src: Tensor, z_dst: Tensor, h: Tensor | None) -> Tensor:
        """Return one logit per pair, in the given order."""
        parts = [z_src, z_dst, z_src * z_dst]
        if h is not None:
            parts.append(h)
        return self.mlp(torch.cat(parts, dim=1)).squeeze(1)


class HeuristicScaler:
    """``log1p`` on the heavy-tailed columns, then standardisation fitted on the train pool.

    The fitted object is saved with the model, so serving scales pairs the same way.

    Args:
        feature_names: Columns of the matrices, in order.
        log1p_columns: Columns compressed with ``log1p`` first. Names that aren't among the
            features are ignored (a preset may leave a feature out).

    Raises:
        ValueError: From :meth:`fit`, if a ``log1p`` column holds negative values.
    """

    def __init__(self, feature_names: Sequence[str], log1p_columns: Sequence[str]) -> None:
        self.feature_names = list(feature_names)
        chosen = set(log1p_columns)
        self.log1p_columns = [name for name in self.feature_names if name in chosen]
        self._log = np.array([name in chosen for name in self.feature_names])
        self._scaler: StandardScaler | None = None

    def _compress(self, x: np.ndarray) -> np.ndarray:
        x = np.array(x, dtype=np.float64)  # a copy: the caller's matrix isn't changed
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected [P, {len(self.feature_names)}] heuristics, got {x.shape}")
        if (x[:, self._log] < 0).any():
            bad = [n for n in self.log1p_columns if (x[:, self.feature_names.index(n)] < 0).any()]
            raise ValueError(f"log1p needs non-negative values; negative in {bad}")
        x[:, self._log] = np.log1p(x[:, self._log])
        return x

    def fit(self, x: np.ndarray) -> "HeuristicScaler":
        """Learn the mean and standard deviation of every (compressed) column."""
        self._scaler = StandardScaler().fit(self._compress(x))
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Return the scaled ``[P, K]`` matrix as float32."""
        if self._scaler is None:
            raise ValueError("The scaler isn't fitted")
        return self._scaler.transform(self._compress(x)).astype(np.float32)
