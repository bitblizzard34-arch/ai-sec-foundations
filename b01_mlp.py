"""Iris 前馈网络。"""

from torch import nn


class FeedForwardNN(nn.Module):

    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim1: int = 16,
        hidden_dim2: int = 8,
        output_dim: int = 3,
    ):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1), nn.ReLU(),
            nn.Linear(hidden_dim1, hidden_dim2), nn.ReLU(),
            nn.Linear(hidden_dim2, output_dim))

    def forward(self, x):
        return self.network(x)
