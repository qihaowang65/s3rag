import torch
from torch import nn
import torch.nn.functional as F


@torch.no_grad()
def build_graph_inputs(num_nodes, edge_index):
    """Build binary undirected mean adjacency and two degree features on CPU."""
    if not isinstance(num_nodes, int) or num_nodes < 0:
        raise ValueError("num_nodes must be a non-negative integer")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape (2, num_edges)")
    if edge_index.dtype not in (torch.int32, torch.int64):
        raise ValueError("edge_index must contain integer node indices")
    edges = edge_index.detach().to(device="cpu", dtype=torch.long)
    if edges.numel() and (edges.min().item() < 0 or edges.max().item() >= num_nodes):
        raise ValueError("edge_index contains a node outside [0, num_nodes)")

    # GraphSAGE already has a separate self-node transform.
    edges = edges[:, edges[0] != edges[1]]
    edges = torch.cat((edges, edges.flip(0)), dim=1)
    adjacency = torch.sparse_coo_tensor(
        edges, torch.ones(edges.shape[1], dtype=torch.float32), (num_nodes, num_nodes)
    ).coalesce()
    row, _ = adjacency.indices()
    degree = torch.zeros(num_nodes, dtype=torch.float32)
    degree.scatter_add_(0, row, torch.ones(row.numel(), dtype=torch.float32))
    mean_adjacency = torch.sparse_coo_tensor(
        adjacency.indices(), degree[row].clamp_min(1).reciprocal(),
        (num_nodes, num_nodes),
    ).coalesce()
    node_stats = torch.stack((degree.log1p(), (degree == 0).float()), dim=1)
    return mean_adjacency, node_stats


class GraphSAGELayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.self_projection = nn.Linear(hidden_dim, hidden_dim)
        self.neighbor_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, features, mean_adjacency):
        neighbors = torch.sparse.mm(mean_adjacency, features)
        return self.self_projection(features) + self.neighbor_projection(neighbors)


class GraphSAGEEncoder(nn.Module):
    """Learn node encodings from text, degree statistics, and graph neighbors.

    All weights are shared across nodes and graphs. The output stays attached to
    autograd so the retrieval objective can train every message-passing layer.
    """

    def __init__(self, input_dim, output_dim=64, hidden_dim=128, num_layers=2, dropout=0.1):
        super().__init__()
        if input_dim <= 0 or output_dim <= 0 or hidden_dim < 2:
            raise ValueError("input_dim and output_dim must be positive; hidden_dim must be at least 2")
        if not isinstance(num_layers, int) or num_layers < 1:
            raise ValueError("num_layers must be a positive integer")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.input_projection = nn.Linear(input_dim + 2, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList(GraphSAGELayer(hidden_dim) for _ in range(num_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)
        self.output_projection = nn.Linear(hidden_dim, output_dim)

    def forward(self, text_features, mean_adjacency, node_stats):
        inputs = torch.cat((F.normalize(text_features, p=2, dim=1), node_stats), dim=1)
        hidden = self.input_norm(F.gelu(self.input_projection(inputs)))
        for layer, norm in zip(self.layers, self.norms):
            update = self.dropout(F.gelu(layer(hidden, mean_adjacency)))
            hidden = norm(hidden + update)
        return self.output_projection(hidden)
