"""
data/scaling.py
===============
StandardScaler-г graph dict жагсаалтад хэрэглэх туслах функцүүд.

Scaling дүрэм (data leakage-аас сэргийлнэ):
  - scaler.fit() → зөвхөн TRAIN графуудын x дээр
  - scaler.transform() → train, val, test бүгдэд

Хэрэглээ:
    from data.scaling import fit_scaler, apply_scaler, scale_split
"""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler


def fit_scaler(graphs: list[dict]) -> StandardScaler:
    """Graphs-ийн x feature-уудаас StandardScaler fit хийнэ."""
    all_x = np.vstack([g["x"].numpy() for g in graphs])
    scaler = StandardScaler()
    scaler.fit(all_x)
    return scaler


def apply_scaler(graphs: list[dict], scaler: StandardScaler) -> list[dict]:
    """
    Fit хийсэн scaler-аар graphs-ийн x-г transform хийнэ.
    Эх graph dict-г өөрчлөхгүй — шинэ dict жагсаалт буцаана.
    """
    scaled = []
    for g in graphs:
        g2 = dict(g)
        x_scaled = scaler.transform(g["x"].numpy()).astype(np.float32)
        g2["x"] = torch.from_numpy(x_scaled)
        scaled.append(g2)
    return scaled


def scale_split(
    train_graphs: list[dict],
    *other_graphs_lists: list[dict],
) -> tuple:
    """
    train_graphs-аас scaler fit хийж, бүх группт transform хийнэ.

    Хэрэглээ:
        tr_sc, val_sc        = scale_split(tr_g, val_g)
        tr_sc, te_sc         = scale_split(train_g, test_g)
        tr_sc, val_sc, te_sc = scale_split(tr_g, val_g, test_g)

    Returns: (scaled_train, *scaled_others)
    """
    scaler = fit_scaler(train_graphs)
    result = [apply_scaler(train_graphs, scaler)]
    for grp in other_graphs_lists:
        result.append(apply_scaler(grp, scaler))
    return tuple(result)