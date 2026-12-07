import math

import torch
from torch import nn
import torch.nn.functional as F

from graph_encoding import GraphSAGEEncoder, build_graph_inputs


GNN_ENCODING_TYPE = 'learned_graphsage_v1'


class S3PE(nn.Module):
    def __init__(self, num_nodes, pe_dim=64, hidden_dim=768, alpha=0.7):
        super().__init__()
        self.proj = nn.Linear(pe_dim, hidden_dim, bias=False)
        position = torch.arange(hidden_dim, dtype=torch.float32)
        frequency = 1.0 / (10000 ** (position / hidden_dim))
        theta = torch.outer(torch.arange(num_nodes), frequency).float()
        self.alpha = alpha
        self.register_buffer('cos_theta', torch.cos(theta), persistent=False)
        self.register_buffer('sin_theta', torch.sin(theta), persistent=False)

    def forward(self, features, structural_pe):
        return features * self.cos_theta - self.alpha * self.proj(structural_pe) * self.sin_theta


class GraphRAG(nn.Module):
    def __init__(self, n_paragraphs, edge_index, n_dim=768, n_pe=64, hidden1=768,
                 drop1=0.1, drop2=0.1, alpha=1.0,
                 gnn_hidden=128, gnn_layers=2, gnn_dropout=0.1):
        super().__init__()
        adjacency, node_stats = build_graph_inputs(n_paragraphs, edge_index)
        # Rebuild graph-specific buffers for each input graph, including new sizes.
        self.register_buffer('mean_adjacency', adjacency, persistent=False)
        self.register_buffer('node_stats', node_stats, persistent=False)
        self.graph_encoder = GraphSAGEEncoder(
            n_dim, n_pe, gnn_hidden, gnn_layers, gnn_dropout
        )
        self.PELayer = S3PE(n_paragraphs, n_pe, n_dim, alpha)
        self.conv1 = nn.Linear(n_dim, hidden1)
        self.conv2 = nn.Linear(hidden1, n_dim)
        self.drop1 = nn.Dropout(drop1)
        self.drop2 = nn.Dropout(drop2)
        self.Q = nn.Linear(n_dim, n_dim)
        self.K = nn.Linear(n_dim, n_dim)
        self.scale = 1 / math.sqrt(n_dim)
        self.output = nn.Sequential(
            nn.Linear(n_dim, 4 * n_dim), nn.GELU(), nn.Linear(4 * n_dim, n_dim)
        )
        self.question = nn.Sequential(
            nn.Linear(n_dim, 4 * n_dim), nn.GELU(), nn.Linear(4 * n_dim, n_dim)
        )

    def forward(self, features):
        structural_pe = self.graph_encoder(features, self.mean_adjacency, self.node_stats)
        encoded = self.PELayer(features, structural_pe)
        encoded = self.drop1(self.conv1(encoded).relu())
        encoded = self.drop2(self.conv2(encoded))
        attended = self.scale * (self.Q(features) @ self.K(features).T) @ encoded
        return self.output(attended)

    def encode(self, question_features):
        return self.question(question_features)


def dpr_loss(q_embeddings, p_embeddings, positive_mask):
    scores = q_embeddings @ p_embeddings.T
    log_probs = F.log_softmax(scores, dim=1)
    positive_weights = positive_mask.float()
    return -((log_probs * positive_weights).sum(dim=1) / positive_weights.sum(dim=1)).mean()
