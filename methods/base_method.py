"""
methods/base_method.py
======================
Semi-supervised аргын abstract base class.

Бүх арга энэ классаас удамшиж:
  - train(train_graphs, val_graphs, variant, device) → trained model
  - predict(model, graphs, variant, device)          → (yt, yp, ypr)

Онцлог:
  - _class_weight : n_total/(2*n_c) — sklearn "balanced"-тай ижил жин
  - train_one_graph: AMP + grad_clip + class weight + VGAE recon/kl loss
  - supervised_loss / train_loss_total: weighted CE
"""

from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch_geometric.data import Data

from data.data_utils import graph_to_data, evaluate, METRIC_COLS


# ─────────────────────────────────────────────────────────────
# НИЙТЛЭГ GPU СУРГАЛТЫН HELPER
# ─────────────────────────────────────────────────────────────

def _class_weight(y: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    y-н {0, 1} шошгоноос [w0, w1] жин тооцоолно.
    Томъёо: w_c = n_total / (2 * n_c)  — sklearn "balanced"-тай ижил.
    Аль нэг класс байхгүй бол тэнцүү жин [1.0, 1.0] буцаана.
    """
    n1 = (y == 1).sum().float()
    n0 = (y == 0).sum().float()
    if n0 == 0 or n1 == 0:
        return torch.ones(2, device=device)
    total = n0 + n1
    return torch.stack([total / (2 * n0), total / (2 * n1)]).to(device)


def train_one_graph(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    scaler: "GradScaler | None",
    data: "Data",
    lm: torch.Tensor,
    device: torch.device,
    extra_loss: "torch.Tensor | None" = None,
    vgae_beta: float = 0.5,
    vgae_gamma: float = 0.01,
    _valid_labels: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """
    Нэг графийн supervised loss + optional extra_loss тооцоолж
    backward/step хийнэ.

    - AMP (autocast + GradScaler) : GPU байвал автоматаар идэвхжинэ
    - grad_clip                   : norm 1.0-р хязгаарлана
    - extra_loss                  : consistency / LP loss нэмж болно
    - class weight                : n_total/(2*n_c) — "balanced" жин
    - vgae_beta                   : recon_loss-ийн жин (VGAESemi-д)
    - vgae_gamma                  : kl_loss-ийн жин (VGAESemi-д)
    - _valid_labels               : torch.tensor([0,1]) урьдчилан үүсгэсэн (hot-loop)

    VGAESemiModel-д: predict() нь (logit, mu, lv) tuple буцаадаг.
    [ЗАСВАР 1] recon_loss-д mu биш reparameterized z дамжуулна.
    Бусад загваруудад (GraphSAGE, RGCN, GIN, GT) нөлөө байхгүй.

    Returns: detached loss tensor
    """
    # [ЗАСВАР 6] hot-loop дотор дуудалт бүрт шинэ tensor үүсгэхгүйн тулд
    # _valid_labels-г гадаас дамжуулж болно; дамжуулаагүй бол нэг удаа үүсгэнэ.
    if _valid_labels is None:
        _valid_labels = torch.tensor([0, 1], device=device)

    use_amp = (scaler is not None)
    opt.zero_grad()

    with autocast("cuda", enabled=use_amp):
        out = model.predict(data)

        # VGAESemi: (logit, mu, lv) tuple буцаана → recon + kl loss нэмнэ
        vgae_loss = torch.tensor(0.0, device=device)
        if isinstance(out, tuple):
            logit, mu, lv = out
            if hasattr(model, "recon_loss") and hasattr(model, "kl_loss"):
                # [ЗАСВАР 1] mu биш reparameterized z ашиглана.
                # Өмнөх код: model.recon_loss(mu, ...) → variational онол зөрчдөг.
                # mu нь latent distribution-ийн mean; recon_loss нь
                # stochastic z = mu + eps*std дээр хийгдэх ёстой.
                z = model.reparameterize(mu, lv)
                n = data.x.size(0)
                vgae_loss = (
                    vgae_beta  * model.recon_loss(z, data.edge_index, n)
                    + vgae_gamma * model.kl_loss(mu, lv)
                )
            out = logit

        y     = data.y[lm]
        valid = torch.isin(y, _valid_labels)
        if valid.sum() > 0:
            y_valid = y[valid]
            cw      = _class_weight(y_valid, device)
            loss    = F.cross_entropy(out[lm][valid], y_valid, weight=cw)
        else:
            loss = torch.tensor(0.0, device=device)

        loss = loss + vgae_loss
        if extra_loss is not None:
            loss = loss + extra_loss

    if use_amp:
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    return loss.detach()


def make_scaler(device: torch.device) -> "GradScaler | None":
    """GPU бол GradScaler үүсгэнэ, CPU бол None."""
    return GradScaler("cuda") if device.type == "cuda" else None


# ─────────────────────────────────────────────────────────────
# BASE CLASS
# ─────────────────────────────────────────────────────────────

class BaseMethod(ABC):
    """
    Semi-supervised сургалтын аргын нийтлэг интерфэйс.

    Аргументууд (конструктор):
        hp   : арга-специфик гиперпараметр dict
        seed : random seed
    """

    def __init__(self, hp: dict, seed: int = 42):
        self.hp   = hp
        self.seed = seed

    @abstractmethod
    def train(
        self,
        model: nn.Module,
        train_graphs: list[dict],
        val_graphs: list[dict],
        variant: str,
        device: torch.device,
        backbone_hp: "dict | None" = None,
    ) -> nn.Module:
        """
        Загварыг сургана. Сургасан загварыг буцаана.
        val_graphs хоосон байж болно (train loss plateau early stop).

        backbone_hp : optimizer-ийн lr-г exp_config policy-ийн дагуу
                      шийдэхэд хэрэглэнэ (lr_source='tuned' үед hp['lr']).
        """

    # ── нийтлэг predict (дарж бичиж болно) ──────────────────

    @torch.no_grad()
    def predict(
        self,
        model: nn.Module,
        graphs: list[dict],
        variant: str,
        device: torch.device,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns: (y_true, y_pred, y_prob_pos)
        """
        model.eval()
        yt_all, yp_all, ypr_all = [], [], []

        for g in graphs:
            lm = g["labeled_mask"]
            if lm.sum() == 0:
                continue
            data = graph_to_data(g, device, variant)
            out  = model.predict(data)

            # VGAE: tuple (logit, mu, lv) байж болно
            if isinstance(out, tuple):
                out = out[0]

            prob = F.softmax(out, dim=-1)[:, 1]
            m    = lm.to(device)

            yt  = data.y[m].cpu().numpy()
            yp  = out[m].argmax(-1).cpu().numpy()
            ypr = prob[m].cpu().numpy()

            valid = np.isin(yt, [0, 1])
            if valid.sum() > 0:
                yt_all.append(yt[valid])
                yp_all.append(yp[valid])
                ypr_all.append(ypr[valid])

        if not yt_all:
            empty = np.array([])
            return empty, empty, empty

        return (
            np.concatenate(yt_all),
            np.concatenate(yp_all),
            np.concatenate(ypr_all),
        )

    # ── нийтлэг туслах функцүүд ──────────────────────────────

    @staticmethod
    def supervised_loss(
        out: torch.Tensor,
        y: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Зөвхөн {0,1} шошготой node-уудын weighted cross-entropy."""
        # [ЗАСВАР 6] дуудалт бүрт шинэ tensor үүсгэхгүй
        valid_labels = torch.tensor([0, 1], device=device)
        valid = torch.isin(y, valid_labels)
        if valid.sum() == 0:
            return torch.tensor(0.0, device=device)
        y_valid = y[valid]
        cw      = _class_weight(y_valid, device)
        return F.cross_entropy(out[valid], y_valid, weight=cw)

    @staticmethod
    def train_loss_total(
        model: nn.Module,
        graphs: list[dict],
        variant: str,
        device: torch.device,
    ) -> float:
        """Train графуудын нийт weighted supervised loss тооцоолно."""
        model.eval()
        total = 0.0
        # [ЗАСВАР 6] loop гадна нэг удаа үүсгэнэ
        valid_labels = torch.tensor([0, 1], device=device)
        with torch.no_grad():
            for g in graphs:
                lm = g["labeled_mask"].to(device)
                if lm.sum() == 0:
                    continue
                data = graph_to_data(g, device, variant)
                out  = model.predict(data)
                if isinstance(out, tuple):
                    out = out[0]
                y   = data.y[lm]
                vld = torch.isin(y, valid_labels)
                if vld.sum() > 0:
                    y_vld = y[vld]
                    cw    = _class_weight(y_vld, device)
                    total += F.cross_entropy(
                        out[lm][vld], y_vld, weight=cw
                    ).item()
                # [ЗАСВАР 2b] GPU tensor хуримтлагдахаас сэргийлж del хийнэ
                del data
        return total