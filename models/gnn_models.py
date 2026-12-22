"""
models/gnn_models.py
====================
GraphSAGE / RGCN / GIN / GraphTransformer / VGAESemi загварууд.

Бүх загвар:
  - BaseGNN-с удамшина
  - forward(x, edge_index, edge_attr, **kw) → [N, 2] logit
  - embed(...)                              → [N, hidden] embedding
  - edge_dim параметрийг дэмжинэ (T1=4, T2/T3=5)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    SAGEConv,
    FastRGCNConv,
    GINConv,
    TransformerConv,
    GATv2Conv,
    GCNConv,
)


from .base import BaseGNN


# ─────────────────────────────────────────────────────────────
# GraphSAGE
# ─────────────────────────────────────────────────────────────

class GraphSAGEModel(BaseGNN):
    """
    GraphSAGE backbone.
    edge_attr-г тооцохгүй (SAGEConv); edge_dim параметр зөвхөн
    интерфэйсийн тулд авна.

    АНХААР: T1/T2/T3 variant бүгд ижил үр дүн гаргана —
    SAGEConv нь edge feature дэмждэггүй тул variant харьцуулалтад
    энэ загварыг T1 variant-д л тооцох хэрэгтэй.
    """

    def __init__(
        self, in_dim: int, hidden: int = 128, out_dim: int = 2,
        n_layers: int = 2, dropout: float = 0.5, **kw,
    ):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_dim, hidden))
        for _ in range(n_layers - 2):
            self.convs.append(SAGEConv(hidden, hidden))
        self.convs.append(SAGEConv(hidden, out_dim))
        self.dropout = dropout

    def _body(self, x, edge_index):
        for conv in self.convs[:-1]:
            x = F.dropout(F.relu(conv(x, edge_index)),
                          p=self.dropout, training=self.training)
        return x

    def forward(self, x, edge_index, edge_attr=None, **kw):
        x = self._body(x, edge_index)
        return self.convs[-1](x, edge_index)

    def embed(self, x, edge_index, edge_attr=None, **kw):
        return self._body(x, edge_index)


# ─────────────────────────────────────────────────────────────
# RGCN
# ─────────────────────────────────────────────────────────────

class RGCNModel(BaseGNN):
    """
    Relational GCN (edge_type 기반).
    num_relations=4 (Generalization/Realization/Association/Dependency).
    """

    NUM_REL = 4   # default; bi чиглэлд build_model num_rel=8 дамжуулна

    def __init__(
        self, in_dim: int, hidden: int = 128, out_dim: int = 2,
        n_layers: int = 2, dropout: float = 0.5, num_rel: int = None, **kw,
    ):
        super().__init__()
        self.NUM_REL = num_rel or RGCNModel.NUM_REL
        self.convs = nn.ModuleList()
        self.convs.append(FastRGCNConv(in_dim, hidden, self.NUM_REL))
        for _ in range(n_layers - 2):
            self.convs.append(FastRGCNConv(hidden, hidden, self.NUM_REL))
        self.convs.append(FastRGCNConv(hidden, out_dim, self.NUM_REL))
        self.dropout = dropout

    def _body(self, x, edge_index, edge_type):
        et = edge_type if edge_type is not None \
             else torch.zeros(edge_index.size(1), dtype=torch.long,
                              device=edge_index.device)
        for conv in self.convs[:-1]:
            x = F.dropout(F.relu(conv(x, edge_index, et)),
                          p=self.dropout, training=self.training)
        return x, et

    def forward(self, x, edge_index, edge_attr=None, edge_type=None, **kw):
        x, et = self._body(x, edge_index, edge_type)
        return self.convs[-1](x, edge_index, et)

    def embed(self, x, edge_index, edge_attr=None, edge_type=None, **kw):
        x, _ = self._body(x, edge_index, edge_type)
        return x


# ─────────────────────────────────────────────────────────────
# GIN
# ─────────────────────────────────────────────────────────────

class GINModel(BaseGNN):
    """Graph Isomorphism Network.

    АНХААР: T1/T2/T3 variant бүгд ижил үр дүн гаргана —
    GINConv нь edge feature дэмждэггүй тул variant харьцуулалтад
    энэ загварыг T1 variant-д л тооцох хэрэгтэй.
    """

    def __init__(
        self, in_dim: int, hidden: int = 128, out_dim: int = 2,
        n_layers: int = 2, dropout: float = 0.5, **kw,
    ):
        super().__init__()
        self.convs = nn.ModuleList()

        def _mlp(in_d, out_d):
            return nn.Sequential(
                nn.Linear(in_d, out_d), nn.BatchNorm1d(out_d), nn.ReLU(),
                nn.Linear(out_d, out_d),
            )

        self.convs.append(GINConv(_mlp(in_dim, hidden), train_eps=True))
        for _ in range(n_layers - 2):
            self.convs.append(GINConv(_mlp(hidden, hidden), train_eps=True))
        self.convs.append(GINConv(_mlp(hidden, out_dim), train_eps=True))
        self.dropout = dropout

    def _body(self, x, edge_index):
        for conv in self.convs[:-1]:
            x = F.dropout(F.relu(conv(x, edge_index)),
                          p=self.dropout, training=self.training)
        return x

    def forward(self, x, edge_index, edge_attr=None, **kw):
        x = self._body(x, edge_index)
        return self.convs[-1](x, edge_index)

    def embed(self, x, edge_index, edge_attr=None, **kw):
        return self._body(x, edge_index)


# ─────────────────────────────────────────────────────────────
# GraphTransformer
# ─────────────────────────────────────────────────────────────

class GraphTransformerModel(BaseGNN):
    """
    TransformerConv backbone.
    edge_dim : 4 (T1) эсвэл 5 (T2/T3).
    """

    def __init__(
        self, in_dim: int, hidden: int = 128, out_dim: int = 2,
        heads: int = 4, n_layers: int = 2, edge_dim: int = 4,
        dropout: float = 0.5, **kw,
    ):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(
            TransformerConv(in_dim, hidden // heads, heads=heads,
                            edge_dim=edge_dim, dropout=dropout, concat=True))
        for _ in range(n_layers - 2):
            self.convs.append(
                TransformerConv(hidden, hidden // heads, heads=heads,
                                edge_dim=edge_dim, dropout=dropout, concat=True))
        self.convs.append(
            TransformerConv(hidden, out_dim, heads=1,
                            edge_dim=edge_dim, dropout=dropout, concat=False))
        self.dropout = dropout

    def _body(self, x, edge_index, edge_attr):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index, edge_attr=edge_attr)
            x = F.elu(x)
            # [ЗАСВАР] feature dropout нэмэв.
            # Өмнөх код: dropout нь TransformerConv дотор attention weight-д л
            # хэрэглэгддэг байсан — GraphSAGE/GIN/RGCN-тай dropout semantics
            # өөр байсан тул HP тохируулалт тэгш биш байсан.
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def forward(self, x, edge_index, edge_attr=None, **kw):
        x = self._body(x, edge_index, edge_attr)
        return self.convs[-1](x, edge_index, edge_attr=edge_attr)

    def embed(self, x, edge_index, edge_attr=None, **kw):
        return self._body(x, edge_index, edge_attr)

class GATModel(BaseGNN):
    """
    GATv2 backbone [Veličković et al., 2018; Brody et al., 2022].
    edge_dim : 4 (T1) эсвэл 5 (T2/T3).
 
    GraphTransformerModel-тэй ижил бүтэцтэй: GATv2Conv нь edge_attr-г
    attention тооцоололд оруулдаг тул T1/T2/T3 variant дээр утга учиртайгаар
    ажиллана. Multi-head concat, дараа нь сүүлийн давхаргад heads=1, concat=False.
    """
 
    def __init__(
        self, in_dim: int, hidden: int = 128, out_dim: int = 2,
        heads: int = 4, n_layers: int = 2, edge_dim: int = 4,
        dropout: float = 0.5, **kw,
    ):
        super().__init__()
        self.convs = nn.ModuleList()
        # Эхний давхарга: in_dim → hidden (heads concat хийснээр hidden)
        self.convs.append(
            GATv2Conv(in_dim, hidden // heads, heads=heads,
                      edge_dim=edge_dim, dropout=dropout, concat=True))
        # Дунд давхаргууд: hidden → hidden
        for _ in range(n_layers - 2):
            self.convs.append(
                GATv2Conv(hidden, hidden // heads, heads=heads,
                          edge_dim=edge_dim, dropout=dropout, concat=True))
        # Сүүлийн давхарга: hidden → out_dim (heads=1, concat=False)
        self.convs.append(
            GATv2Conv(hidden, out_dim, heads=1,
                      edge_dim=edge_dim, dropout=dropout, concat=False))
        self.dropout = dropout
 
    def _body(self, x, edge_index, edge_attr):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index, edge_attr=edge_attr)
            x = F.elu(x)
            # GraphTransformer-тэй ижил feature dropout — бусад загвартай
            # dropout semantics тэгш байлгана.
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x
 
    def forward(self, x, edge_index, edge_attr=None, **kw):
        x = self._body(x, edge_index, edge_attr)
        return self.convs[-1](x, edge_index, edge_attr=edge_attr)
 
    def embed(self, x, edge_index, edge_attr=None, **kw):
        return self._body(x, edge_index, edge_attr)
 
 
# ─────────────────────────────────────────────────────────────
# VGAE Semi (vgae_semi арга)
# ─────────────────────────────────────────────────────────────

class VGAESemiModel(nn.Module):
    """
    Variational Graph Autoencoder + classifier.
    forward() → (logit [N,2], mu [N,D], lv [N,D])
    embed()   → mu [N,D]
    """

    def __init__(
        self, in_dim: int, hidden: int = 128, latent_dim: int = 64,
        out_dim: int = 2, dropout: float = 0.5, **kw,
    ):
        super().__init__()
        self.conv1   = GCNConv(in_dim, hidden)
        self.mu_conv = GCNConv(hidden, latent_dim)
        self.lv_conv = GCNConv(hidden, latent_dim)
        self.clf     = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def encode(self, x, edge_index):
        h = F.relu(self.conv1(x, edge_index))
        return self.mu_conv(h, edge_index), self.lv_conv(h, edge_index)

    def reparameterize(self, mu, lv):
        if self.training:
            return mu + (0.5 * lv).exp() * torch.randn_like(mu)
        return mu

    def forward(self, x, edge_index, edge_attr=None, **kw):
        mu, lv = self.encode(x, edge_index)
        z      = self.reparameterize(mu, lv)
        return self.clf(z), mu, lv

    def predict(self, data) -> torch.Tensor:
        """Data объектоос logit гаргаж авна (BaseGNN.predict-тэй нийцтэй)."""
        return self.forward(data.x, data.edge_index,
                            edge_attr=getattr(data, "edge_attr", None))

    def embed(self, x, edge_index, edge_attr=None, **kw):
        mu, _ = self.encode(x, edge_index)
        return mu

    def recon_loss(self, z, edge_index, n):
        dec      = torch.sigmoid(z @ z.t())
        pos_loss = -torch.log(dec[edge_index[0], edge_index[1]] + 1e-8).mean()
        ns = torch.randint(0, n, (edge_index.size(1),), device=z.device)
        nd = torch.randint(0, n, (edge_index.size(1),), device=z.device)
        neg_loss = -torch.log(1 - dec[ns, nd] + 1e-8).mean()
        return pos_loss + neg_loss

    def kl_loss(self, mu, lv):
        # [ЗАСВАР] lv.clamp(-4, 4) нэмэв.
        # Өмнөх код: lv хязгаарлалтгүй байсан тул lv том болоход
        # lv.exp() explode → KL loss NaN болж сургалт зогсдог байсан.
        # Стандарт VAE-д log variance-г [-4, 4]-т хязгаарладаг.
        lv = lv.clamp(-4, 4)
        return -0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(dim=1).mean()