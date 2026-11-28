"""The directional GNN encoder (spec 06, section 3.3).

Edge direction matters (``u`` follows ``v`` isn't ``v`` follows ``u``), so every layer
aggregates in-neighbours and out-neighbours separately. Both message directions come from one
directed ``edge_index``: ``E`` carries messages from in-neighbours and ``E.flip(0)`` from
out-neighbours. A sampled subgraph gives the two edge sets explicitly.

On an undirected graph (spec 07), where ``edge_index`` holds both directions of every edge,
the two would be the same: ``directional=False`` uses one plain convolution per layer.
"""

import copy

import torch
from torch import Tensor, nn
from torch_geometric.nn import GATv2Conv, SAGEConv
from torch_geometric.nn.aggr import Aggregation
from torch_geometric.nn.conv import MessagePassing

CONVS = ("sage", "gatv2")
# Convolutions whose memory grows with edges x width, which the memory guard watches.
ATTENTION_CONVS = ("gatv2",)


class IndexAddMean(Aggregation):
    """The ``"mean"`` aggregation written with ``index_add_``.

    Same values as PyG's, but on MPS an epoch of GraphSAGE runs several times faster than
    with the scatter operations behind ``aggr="mean"``.
    """

    def forward(
        self,
        x: Tensor,
        index: Tensor | None = None,
        ptr: Tensor | None = None,
        dim_size: int | None = None,
        dim: int = -2,
        max_num_elements: int | None = None,
    ) -> Tensor:
        """Average the ``[E, C]`` messages by destination; nodes without any get zeros."""
        if index is None or dim_size is None or x.dim() != 2 or dim not in (0, -2):
            raise ValueError("IndexAddMean averages [E, C] messages over an index")
        summed = x.new_zeros(dim_size, x.size(1)).index_add_(0, index, x)
        counts = x.new_zeros(dim_size).index_add_(0, index, x.new_ones(index.size(0)))
        return summed / counts.clamp(min=1).unsqueeze(1)


class DirectionalConv(nn.Module):
    """``h' = alpha * conv_in(h, E) + (1 - alpha) * conv_out(h, E_rev) + lin_root(h)``.

    Like PyG's ``DirGNNConv`` (Rossi et al., 2023), but the root layer is sized for the real
    output width: with concatenated attention heads ``DirGNNConv`` sizes it per head. Note
    that PyG's ``alpha`` weights the *reversed* direction, so it equals ``1 - alpha`` here.

    Args:
        conv: The convolution used for in-neighbours; an independently initialised copy
            serves out-neighbours. It mustn't add self-loops or a root term of its own.
        in_channels: Input width.
        out_channels: Output width of ``conv``, after any concatenation of heads.
        alpha: Weight of the in-neighbour aggregation, in ``[0, 1]``.

    Raises:
        ValueError: If ``alpha`` is outside ``[0, 1]``.
    """

    def __init__(
        self, conv: MessagePassing, in_channels: int, out_channels: int, alpha: float = 0.5
    ) -> None:
        super().__init__()
        if not 0 <= alpha <= 1:
            raise ValueError(f"model.alpha must be in [0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.conv_in = conv
        self.conv_out = copy.deepcopy(conv)
        self.conv_out.reset_parameters()
        self.lin_root = nn.Linear(in_channels, out_channels)

    def forward(
        self,
        x: Tensor | tuple[Tensor, Tensor],
        edge_index: Tensor,
        edge_index_rev: Tensor | None = None,
    ) -> Tensor:
        """Aggregate both neighbourhoods of every node.

        Args:
            x: ``[N, C]`` node states, or ``(source, destination)`` states for a bipartite
                step, where row 0 of the edges indexes the sources and row 1 the
                destinations.
            edge_index: ``[2, E]`` messages from in-neighbours, ``neighbour -> node``.
            edge_index_rev: ``[2, E']`` messages from out-neighbours, ``neighbour -> node``;
                ``edge_index`` reversed if omitted (not allowed for a bipartite step).

        Raises:
            ValueError: If a bipartite step doesn't give ``edge_index_rev``.
        """
        if edge_index_rev is None:
            if isinstance(x, tuple):
                raise ValueError("A bipartite step needs both edge sets")
            edge_index_rev = edge_index.flip(0)
        root = x[1] if isinstance(x, tuple) else x
        incoming = self.conv_in(x, edge_index)
        outgoing = self.conv_out(x, edge_index_rev)
        return self.alpha * incoming + (1 - self.alpha) * outgoing + self.lin_root(root)


class UndirectedConv(nn.Module):
    """``h' = conv(h, E) + lin_root(h)``, for edges that already run both ways.

    Args:
        conv: The convolution. It mustn't add self-loops or a root term of its own.
        in_channels: Input width.
        out_channels: Output width of ``conv``, after any concatenation of heads.
    """

    def __init__(self, conv: MessagePassing, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = conv
        self.lin_root = nn.Linear(in_channels, out_channels)

    def forward(self, x: Tensor | tuple[Tensor, Tensor], edge_index: Tensor) -> Tensor:
        """Aggregate the neighbours of every node; arguments as in :class:`DirectionalConv`."""
        root = x[1] if isinstance(x, tuple) else x
        return self.conv(x, edge_index) + self.lin_root(root)


def make_conv(conv: str, hidden_dim: int, heads: int, attention_dropout: float) -> MessagePassing:
    """Return the inner convolution of one direction, ``hidden_dim`` wide in and out.

    Raises:
        ValueError: If the convolution is unknown, or the width doesn't divide into heads.
    """
    if conv == "sage":
        return SAGEConv(hidden_dim, hidden_dim, aggr=IndexAddMean(), root_weight=False)
    if conv == "gatv2":
        if heads < 1 or hidden_dim % heads:
            raise ValueError(f"model.hidden_dim {hidden_dim} must be a multiple of heads {heads}")
        return GATv2Conv(
            hidden_dim,
            hidden_dim // heads,
            heads=heads,
            concat=True,
            add_self_loops=False,
            dropout=attention_dropout,
        )
    raise ValueError(f"Unknown model.conv {conv!r}; use one of {CONVS}")


class GNNEncoder(nn.Module):
    """``Linear -> [conv -> LayerNorm -> ReLU -> Dropout] x L`` with residuals.

    The conv is a :class:`DirectionalConv`, or an :class:`UndirectedConv` with
    ``directional=False``.

    Args:
        in_channels: Number of node features.
        conv: ``"sage"`` or ``"gatv2"``.
        hidden_dim: Width of every layer and of the embeddings.
        num_layers: Number of message-passing layers.
        alpha: Weight of the in-neighbour aggregation.
        dropout: Dropout after each layer.
        heads: Attention heads (``gatv2`` only).
        attention_dropout: Dropout on attention weights (``gatv2`` only).
        directional: Aggregate in- and out-neighbours separately. ``False`` expects edges
            that run both ways, and ``alpha`` has no effect.
    """

    def __init__(
        self,
        in_channels: int,
        conv: str,
        hidden_dim: int,
        num_layers: int,
        alpha: float = 0.5,
        dropout: float = 0.2,
        heads: int = 4,
        attention_dropout: float = 0.1,
        directional: bool = True,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("model.num_layers must be at least 1")
        self.hidden_dim = hidden_dim
        self.directional = bool(directional)
        self.input = nn.Linear(in_channels, hidden_dim)

        def layer() -> nn.Module:
            inner = make_conv(conv, hidden_dim, heads, attention_dropout)
            if self.directional:
                return DirectionalConv(inner, hidden_dim, hidden_dim, alpha)
            return UndirectedConv(inner, hidden_dim, hidden_dim)

        self.convs = nn.ModuleList(layer() for _ in range(num_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)

    def _update(self, layer: int, state: Tensor, aggregated: Tensor) -> Tensor:
        """Apply the norm, activation, dropout and residual of one layer."""
        return state + self.dropout(torch.relu(self.norms[layer](aggregated)))

    def forward(
        self, x: Tensor, edge_index: Tensor, edge_index_rev: Tensor | None = None
    ) -> Tensor:
        """Return the ``[N, hidden_dim]`` embeddings; arguments as in :class:`DirectionalConv`.

        An undirected encoder ignores ``edge_index_rev``.
        """
        if not self.directional:
            edges = (edge_index,)
        elif edge_index_rev is None:
            edges = (edge_index, edge_index.flip(0))
        else:
            edges = (edge_index, edge_index_rev)
        h = self.input(x)
        for layer, conv in enumerate(self.convs):
            h = self._update(layer, h, conv(h, *edges))
        return h

    @torch.no_grad()
    def inference(self, x: Tensor, edge_index: Tensor, chunk_size: int) -> Tensor:
        """Embed every node layer by layer, ``chunk_size`` destination nodes at a time.

        Every node sees its full neighbourhood, so in evaluation mode the result equals
        :meth:`forward` while only one chunk's messages are in memory.

        Args:
            x: ``[N, C]`` node features on the model's device.
            edge_index: ``[2, E]`` the graph, on any device.
            chunk_size: Destination nodes per step.

        Raises:
            ValueError: If ``chunk_size`` isn't positive.
        """
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        num_nodes = x.size(0)
        edges = edge_index.cpu()
        sorted_sets = []
        for direction in (edges, edges.flip(0)) if self.directional else (edges,):
            order = torch.argsort(direction[1], stable=True)
            counts = torch.bincount(direction[1], minlength=num_nodes)
            starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
            sorted_sets.append((direction[:, order], starts))

        h = self.input(x)
        for layer, conv in enumerate(self.convs):
            out = torch.empty_like(h)
            for first in range(0, num_nodes, chunk_size):
                last = min(first + chunk_size, num_nodes)
                chunk = []
                for ordered, starts in sorted_sets:
                    part = ordered[:, starts[first] : starts[last]].clone()
                    part[1] -= first
                    chunk.append(part.to(x.device))
                aggregated = conv((h, h[first:last]), *chunk)
                out[first:last] = self._update(layer, h[first:last], aggregated)
            h = out
        return h
