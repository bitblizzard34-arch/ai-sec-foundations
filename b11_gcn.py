"""两层图卷积网络。"""

import torch
from torch import nn
from torch.nn import functional as F


class GraphConvolution(nn.Module):

    def __init__(self, input_dim, output_dim):
        super().__init__()

        self.weight = nn.Parameter(
            torch.FloatTensor(input_dim, output_dim)
        )
        self.bias = nn.Parameter(
            torch.FloatTensor(output_dim)
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        support = torch.mm(x, self.weight)
        return torch.mm(adj, support) + self.bias


class GCN(nn.Module):

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()

        self.gc1 = GraphConvolution(input_dim, hidden_dim)
        self.gc2 = GraphConvolution(hidden_dim, output_dim)

    def forward(self, x, adj):
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, training=self.training)
        return self.gc2(x, adj)


def normalize_adjacency(adjacency):
    """对称归一化 D^(-1/2) (A+I) D^(-1/2)。"""
    adjacency = adjacency + torch.eye(
        len(adjacency), dtype=adjacency.dtype, device=adjacency.device
    )
    inv_sqrt_degree = adjacency.sum(1).clamp_min(1).rsqrt()
    return inv_sqrt_degree[:, None] * adjacency * inv_sqrt_degree[None, :]


def train_step(model, optimizer, x, adjacency, labels, train_mask):
    model.train()
    optimizer.zero_grad()
    logits = model(x, adjacency)
    loss = F.cross_entropy(logits[train_mask], labels[train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()
