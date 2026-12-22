"""
models/base.py
==============
GNN загварын abstract base class.
Бүх загвар энэ классаас удамшина.
"""

from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from torch_geometric.data import Data


class BaseGNN(ABC, nn.Module):
    """
    GNN загварын нийтлэг интерфэйс.

    Subclass бүр дараахийг хэрэгжүүлэх ёстой:
      - forward(x, edge_index, edge_attr, **kw) → [N, out_dim] logit
      - embed(x, edge_index, edge_attr, **kw)   → [N, hidden_dim] embedding
    """

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        **kw,
    ) -> torch.Tensor:
        """[N, out_dim] logit буцаана."""

    @abstractmethod
    def embed(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        **kw,
    ) -> torch.Tensor:
        """[N, hidden_dim] embedding буцаана."""

    def predict(self, data: Data) -> torch.Tensor:
        """Data объектоос logit гаргаж авна."""
        return self.forward(data.x, data.edge_index,
                            edge_attr=getattr(data, "edge_attr", None),
                            edge_type=getattr(data, "edge_type", None))

    def get_embedding(self, data: Data) -> torch.Tensor:
        """Data объектоос embedding гаргаж авна."""
        return self.embed(data.x, data.edge_index,
                          edge_attr=getattr(data, "edge_attr", None),
                          edge_type=getattr(data, "edge_type", None))
