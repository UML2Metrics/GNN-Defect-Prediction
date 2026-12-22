"""
methods/iterative_pseudo.py
============================
Iterative Pseudo-labeling semi-supervised арга.

T2/T3 variant-д хөрш edge жингээр confidence нэмэгдүүлнэ
(neighbor confidence boost).

Засварууд:
  - _get_pseudo: data үүсгэлгүй continue хийх үед del data → NameError засав
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from exp_config import (make_optimizer, early_stop_overrides,
                        early_stop_params, get_ip_best_state)
from data.data_utils import graph_to_data, get_lp_weight, LP_REL_WEIGHTS
from .base_method import BaseMethod, train_one_graph, make_scaler

# ── Default HP ───────────────────────────────────────────────
DEFAULT_HP = {
    "iter_thresholds": [0.7, 0.8, 0.9],
    # [ЗАСВАР A] pretrain_epochs 80 → 50
    # Pre-train хэт урт байх шаардлагагүй — pseudo phase-д дахин сургана.
    "pretrain_epochs": 50,
    # [ЗАСВАР A] max_epochs 300 → 200
    # patience=10, log_step=5 тул хамгийн ихдээ 50 eval → 50 epoch хүлээнэ.
    # Өмнөх: patience=30, log_step=10 → 300 epoch хүлээдэг байсан — max_epochs-тай
    # яг тэнцүү тул early stopping практикт огт ажиллахгүй байсан.
    "max_epochs"     : 200,
    # [ЗАСВАР A] log_step 10 → 5: eval давтамжийг нэмж early stopping мэдрэмжтэй болно.
    "log_step"       : 5,
    # [ЗАСВАР A] patience 30 → 10: бодит хүлээлт 10 × 5 = 50 epoch — хангалттай.
    "patience"       : 10,
    "boost_alpha"    : 0.3,
}


class IterativePseudo(BaseMethod):
    """
    Алгоритм:
      1. Labeled data-аар pre-train
      2. Threshold ихсэх дарааллаар pseudo label нэмж давтана
      3. Val байхгүй → train loss plateau early stopping
    """

    def train(self, model, train_graphs, val_graphs, variant, device,
              backbone_hp: dict | None = None):
        # exp_config.EARLY_STOP_MODE == "paper" үед epoch тутамд үнэлж
        # patience 30 (§III-D1). "legacy" үед DEFAULT_HP хэвээр.
        hp = {**DEFAULT_HP, **early_stop_overrides("iterative_pseudo"), **self.hp}
        torch.manual_seed(self.seed)

        opt    = make_optimizer(model.parameters(), backbone_hp)
        sched  = optim.lr_scheduler.ReduceLROnPlateau(
            opt, patience=early_stop_params("iterative_pseudo")["plateau_patience"],
            factor=0.5)
        scaler = make_scaler(device)

        # ── Pre-train ────────────────────────────────────────
        best_loss, best_state, no_imp = 1e9, None, 0
        cur_train = list(train_graphs)

        for ep in range(1, hp["pretrain_epochs"] + 1):
            _train_step(model, opt, scaler, cur_train, variant, device)
            if ep % hp["log_step"] == 0:
                total = self.train_loss_total(model, cur_train, variant, device)
                # [ЗАСВАР B] model.train() мөрийг устгав.
                # train_loss_total() дотор model.eval() дуудагддаг тул
                # буцааж train() болгох шаардлагатай мэт боловч
                # _train_step() эхэнд model.train() дуудагддаг тул
                # дараагийн epoch эхлэхэд автоматаар зөв горимд орно.
                # Илүүц дуудалт нь mean_teacher.py-д засварласантай ижил зарчим.
                sched.step(total)
                if total < best_loss - 1e-4:
                    best_loss, best_state, no_imp = (
                        total, _clone_state(model), 0)
                else:
                    no_imp += 1
                    if no_imp >= hp["patience"]:
                        break

        # ── Iterative pseudo-labeling ─────────────────────────
        for thr in hp["iter_thresholds"]:
            if best_state:
                model.load_state_dict(best_state)

            # [ЗАСВАР Fresh] Threshold бүрт АНХНЫ train_graphs-аас эхлэнэ.
            # Өмнөх код: cur_train-г дамжуулж байсан тул thr=0.6-д нэмсэн
            # pseudo label-ууд thr=0.7-д ч хадгалагддаг байсан.
            # Харин model нь best_state руу буцдаг — data буцахгүй байсан тул
            # model↔data зөрчил үүсч thr=0.7+ дээр pseudo=0 гардаг байсан.
            # Шинэ: model буцдаг шиг data ч анхны төлөвөөс эхэлнэ.
            # → threshold бүрийн pseudo count бие даасан, харьцуулах боломжтой.
            cur_train = _get_pseudo(
                model, train_graphs, device, variant, thr,
                hp["boost_alpha"])
            n_ps = sum(
                (g["labeled_mask"] & ~train_graphs[j]["labeled_mask"]).sum().item()
                for j, g in enumerate(cur_train))
            print(f"      thr={thr} pseudo={n_ps}", end=" ")

            # legacy: -1.0 (reported behaviour, see exp_config 3b)
            best_f1 = (-float("inf") if get_ip_best_state() == "fixed"
                       else -1.0)
            no_imp = 0
            for ep in range(1, hp["max_epochs"] + 1):
                _train_step(model, opt, scaler, cur_train, variant, device)
                if ep % hp["log_step"] == 0:
                    total = self.train_loss_total(model, cur_train, variant, device)
                    # [ЗАСВАР B] model.train() устгав — _train_step эхэнд дуудагддаг.
                    sched.step(total)
                    monitor = -total
                    if monitor > best_f1 + 1e-4:
                        best_f1, best_state, no_imp = (
                            monitor, _clone_state(model), 0)
                    else:
                        no_imp += 1
                        if no_imp >= hp["patience"]:
                            break

        if best_state:
            model.load_state_dict(best_state)
        return model


# ── Туслах функцүүд ─────────────────────────────────────────

def _clone_state(model):
    return {k: v.cpu().clone() for k, v in model.state_dict().items()}


def _train_step(model, opt, scaler, graphs, variant, device):
    model.train()
    for g in graphs:
        lm = g["labeled_mask"].to(device)
        if lm.sum() == 0:
            continue
        data = graph_to_data(g, device, variant)
        train_one_graph(model, opt, scaler, data, lm, device)
        del data


def _neighbor_confidence_boost(
    conf: torch.Tensor,
    g: dict,
    device: torch.device,
    variant: str,
    alpha: float = 0.3,
) -> torch.Tensor:
    """
    Edge жингээр хөршийн confidence нэмэгдүүлнэ.
    conf[i] += alpha * Σ_j ew[j→i] * conf[j]
    """
    ew_raw = get_lp_weight(g, variant)
    if ew_raw is None:
        et = g["edge_type"]
        ew_raw = torch.zeros(et.size(0))
        for rt, w in LP_REL_WEIGHTS.items():
            ew_raw[(et % 4) == rt] = w      # bi: урвуу төрөл (t+4) ижил жин

    ei  = g["edge_index"].to(device)
    ew  = ew_raw.to(device)
    ew  = ew / (ew.max() + 1e-8)

    n   = conf.size(0)
    agg = torch.zeros(n, device=device)
    deg = torch.zeros(n, device=device)
    src, dst = ei
    agg.index_add_(0, dst, conf[src] * ew)
    deg.index_add_(0, dst, ew)
    deg.clamp_(min=1e-8)

    return (conf + alpha * (agg / deg)).clamp(0.0, 1.0)


@torch.no_grad()
def _get_pseudo(
    model, graphs, device, variant, threshold, boost_alpha=0.3,
):
    model.eval()
    use_boost = (variant != "T1_no_weight")
    result = []
    for g in graphs:
        g2   = dict(g)
        unlm = g["unlabeled_mask"]
        if not unlm.any():
            result.append(g2)
            continue                          # data үүсгэхгүй → del data алдаагүй

        data = graph_to_data(g, device, variant)
        out  = model.predict(data)
        if isinstance(out, tuple):
            out = out[0]
        prob         = F.softmax(out, dim=-1)
        conf, pseudo = prob.max(-1)

        if use_boost:
            conf = _neighbor_confidence_boost(conf, g, device, variant, boost_alpha)

        high  = unlm.to(device) & (conf > threshold)
        y_new = g["y"].clone()
        y_new[high.cpu()] = pseudo[high].cpu()
        g2["labeled_mask"]   = g["labeled_mask"] | high.cpu()
        g2["unlabeled_mask"] = ~g2["labeled_mask"]
        g2["y"] = y_new
        result.append(g2)

        del data                              # data үүссэн газарт л del хийнэ

    return result