"""
tuning/search_space.py
=======================
Загвар болон арга бүрийн гиперпараметрийн хайлтын орон зайг
тодорхойлно.

Default HP болон random search-д ашиглах range-уудыг хадгална.
"""

import random
from typing import Any

# ── Default HP ───────────────────────────────────────────────
DEFAULT_BACKBONE: dict[str, Any] = {
    "hidden"  : 128,
    "n_layers": 2,
    "dropout" : 0.5,
    "lr"      : 0.005,
    "heads"   : 4,
    "edge_dim": 4,
}

DEFAULT_SS_HP: dict[str, dict] = {
    "iterative_pseudo" : {"iter_thresholds": [0.7, 0.8, 0.9]},
    "mean_teacher"     : {"ema_decay": 0.99, "consist_w": 0.5},
    "label_propagation": {"lp_alpha": 0.7, "lp_iters": 10},
}

# ── Random search орон зай ────────────────────────────────────
BACKBONE_SEARCH_SPACE = {
    "hidden"  : [64, 128, 256],
    "n_layers": [2, 3, 4],
    "dropout" : [0.3, 0.4, 0.5, 0.6],
    "lr"      : [0.001, 0.003, 0.005, 0.01],
    "heads"   : [2, 4, 8],
}

# RGCN: FastRGCNConv weight matrix 크기 = hidden² × num_rel → 8GB VRAM 초과 방지
RGCN_SEARCH_SPACE = {
    "hidden"  : [64, 128],
    "n_layers": [2, 3],
    "dropout" : [0.3, 0.4, 0.5, 0.6],
    "lr"      : [0.001, 0.003, 0.005, 0.01],
    "heads"   : [2, 4, 8],
}

SS_SEARCH_SPACE = {
    "iterative_pseudo": {
        "iter_thresholds": [
            [0.6, 0.7, 0.8],
            [0.7, 0.8, 0.9],
            [0.65, 0.75, 0.85],
            [0.8, 0.85, 0.9],
        ],
    },
    "mean_teacher": {
        "ema_decay" : [0.9, 0.95, 0.99, 0.999],
        "consist_w" : [0.1, 0.3, 0.5, 1.0],
    },
    "label_propagation": {
        "lp_alpha" : [0.7],
        "lp_iters" : [5, 10, 15, 20],
        "lp_weight": [0.1, 0.2, 0.3, 0.5],
    },
}

def sample_backbone_hp(rng: random.Random | None = None,
                       model_name: str = "") -> dict:
    """Backbone HP-г random sample хийнэ."""
    _rng  = rng or random.Random()
    space = RGCN_SEARCH_SPACE if model_name == "RGCN" else BACKBONE_SEARCH_SPACE
    return {k: _rng.choice(v) for k, v in space.items()}

def sample_ss_hp(method: str, rng: random.Random | None = None) -> dict:
    """SS арга HP-г random sample хийнэ."""
    _rng  = rng or random.Random()
    space = SS_SEARCH_SPACE.get(method, {})
    return {k: _rng.choice(v) for k, v in space.items()}

def get_default_backbone() -> dict:
    return dict(DEFAULT_BACKBONE)

def get_default_ss_hp(method: str) -> dict:
    return dict(DEFAULT_SS_HP.get(method, {}))