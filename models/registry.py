"""
models/registry.py
==================
загварын нэрээр instance үүсгэх factory.

Хэрэглээ:
    from models.registry import build_model
    model = build_model("GraphTransformer", in_dim=30, hp=hp, variant="T2_attr_weight")
"""

import torch.nn as nn

from .gnn_models import (
    GraphSAGEModel,
    RGCNModel,
    GINModel,
    GraphTransformerModel,
    GATModel,
    VGAESemiModel,
)
from data.data_utils import get_edge_dim, get_num_rel

# ── Registry ────────────────────────────────────────────────
_MODEL_REGISTRY: dict[str, type] = {
    "GraphSAGE"        : GraphSAGEModel,
    "RGCN"             : RGCNModel,
    "GIN"              : GINModel,
    "GraphTransformer" : GraphTransformerModel,
    "GAT"              : GATModel,
    #"VGAESemi"         : VGAESemiModel,
}

GNN_MODELS = list(_MODEL_REGISTRY.keys())


def build_model(
    model_name: str,
    in_dim: int,
    hp: dict,
    device,
    variant: str = "T1_no_weight",
    out_dim: int = 2,
) -> nn.Module:
    """
    model_name, hp, variant-аас загвар үүсгэж device руу шилжүүлнэ.

    hp дотор байх түлхүүрүүд:
      hidden, n_layers, dropout, lr, heads (GT-д), latent_dim (VGAE-д)
    """
    if model_name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available: {list(_MODEL_REGISTRY.keys())}"
        )

    cls       = _MODEL_REGISTRY[model_name]
    edge_dim  = get_edge_dim(variant)

    kwargs = dict(
        in_dim    = in_dim,
        hidden    = hp.get("hidden", 128),
        out_dim   = out_dim,
        n_layers  = hp.get("n_layers", 2),
        dropout   = hp.get("dropout", 0.5),
        heads     = hp.get("heads", 4),
        edge_dim  = edge_dim,
        num_rel   = get_num_rel(),     # RGCN: fwd/rev=4, bi=8
        latent_dim= hp.get("latent_dim", 64),
    )

    return cls(**kwargs).to(device)


def list_models() -> list[str]:
    return list(_MODEL_REGISTRY.keys())
