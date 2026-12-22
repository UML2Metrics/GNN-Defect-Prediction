"""
methods/label_propagation.py
=============================
Label Propagation semi-supervised арга.

LP-р unlabeled node-уудын pseudo probability тооцоолж
training-д нэмдэг.

T1/T2/T3 variant-аар жинлэсэн adjacency матриц ашиглана.

Засварууд:
  - logits [N,2] → softmax prob[:,1] авч target [N]-тэй shape тааруулав
  - давхар forward pass арилгав (LP loss-ийг train_one_graph-ийн
    extra_loss-оор нэгтгэв)
  - lp_loss тооцоолол train_one_graph-ийн autocast дотор шилжив
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import autocast

from exp_config import (make_optimizer, early_stop_overrides,
                        early_stop_params)
from data.data_utils import (
    graph_to_data,
    build_lp_weight_matrix,
    label_propagation,
)
from .base_method import BaseMethod, train_one_graph, make_scaler, _class_weight

DEFAULT_HP = {
    "lp_alpha"      : 0.7,
    "lp_iters"      : 10,
    "lp_weight"     : 0.3,
    "max_epochs"    : 500,
    # [ЗАСВАР] patience 30→10, log_step 10→5
    "log_step"      : 5,
    "patience"      : 10,
    # [ЗАСВАР] LP cache-г хэдэн epoch бүрт шинэчлэх (0 = нэг удаа)
    "lp_refresh"    : 50,
}


class LabelPropagation(BaseMethod):
    """
    Loss = CE(labeled) + lp_weight × BCE(unlabeled, LP_prob)
    LP adjacency: variant-аар жинлэсэн.
    """

    def train(self, model, train_graphs, val_graphs, variant, device,
              backbone_hp: dict | None = None):

        # exp_config.EARLY_STOP_MODE == "paper" үед epoch тутамд үнэлж
        # patience 30 (§III-D1). "legacy" үед DEFAULT_HP хэвээр.
        hp = {**DEFAULT_HP, **early_stop_overrides("label_propagation"), **self.hp}
        torch.manual_seed(self.seed)

        opt    = make_optimizer(model.parameters(), backbone_hp)
        sched  = optim.lr_scheduler.ReduceLROnPlateau(
            opt, patience=early_stop_params("label_propagation")["plateau_patience"],
            factor=0.5)
        scaler = make_scaler(device)
        use_amp = (scaler is not None)

        def _build_lp_cache():
            # [ЗАСВАР] LP cache-г функц болгон гаргав — дахин дуудах боломжтой болов.
            # Өмнөх код: нэг удаа тооцоолж хэзээ ч шинэчилдэггүй байсан.
            # Шинэ: lp_refresh epoch бүрт дахин тооцоолно.
            cache: dict[int, torch.Tensor] = {}
            for i, g in enumerate(train_graphs):
                n  = g["n_nodes"]
                lm = g["labeled_mask"]
                if lm.sum() == 0 or not g["unlabeled_mask"].any():
                    continue
                S    = build_lp_weight_matrix(g, device, variant)
                y_lp = torch.zeros(n, device=device)
                y_lp[lm] = g["y"][lm].float().to(device).clamp(0, 1)
                pseudo = label_propagation(
                    y_lp, lm.to(device), S,
                    hp["lp_alpha"], hp["lp_iters"]
                )
                cache[i] = pseudo.detach().cpu()
            return cache

        lp_cache = _build_lp_cache()

        best_monitor, best_state, no_imp = -1e9, None, 0

        for ep in range(1, hp["max_epochs"] + 1):
            model.train()

            # [ЗАСВАР] lp_refresh epoch бүрт LP cache шинэчлэнэ
            if hp["lp_refresh"] > 0 and ep > 1 and (ep - 1) % hp["lp_refresh"] == 0:
                lp_cache = _build_lp_cache()

            for i, g in enumerate(train_graphs):
                lm   = g["labeled_mask"].to(device)
                unlm = g["unlabeled_mask"].to(device)
                if lm.sum() == 0:
                    continue

                data    = graph_to_data(g, device, variant)
                lp_prob = lp_cache.get(i)

                if lp_prob is not None and unlm.sum() > 0:
                    lp_t = lp_prob.to(device)[unlm].clamp(0.0, 1.0)

                    opt.zero_grad()
                    with autocast("cuda", enabled=use_amp):
                        out_full = model.predict(data)
                        if isinstance(out_full, tuple):
                            out_full = out_full[0]

                        # [ЗАСВАР] F.binary_cross_entropy(softmax_prob) →
                        # F.binary_cross_entropy_with_logits(logit) болгов.
                        # autocast горимд F.binary_cross_entropy нь float16-д
                        # ажилладаггүй — PyTorch-ийн аюулгүй байдлын хязгаарлалт.
                        # logit[:,1] (positive class score) шууд ашиглах нь
                        # тооцооллын хувьд ч илүү тогтвортой.
                        logit_unl = out_full[unlm][:, 1]
                        raw_lp    = F.binary_cross_entropy_with_logits(
                            logit_unl, lp_t, reduction="mean"
                        ) * hp["lp_weight"]

                        y_lm  = data.y[lm]
                        valid = torch.isin(y_lm, torch.tensor([0, 1], device=device))
                        if valid.sum() > 0:
                            y_v = y_lm[valid]
                            cw  = _class_weight(y_v, device)
                            ce  = F.cross_entropy(out_full[lm][valid], y_v, weight=cw)
                        else:
                            ce = torch.tensor(0.0, device=device)

                        loss = ce + raw_lp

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
                else:
                    train_one_graph(model, opt, scaler, data, lm, device)

                del data

            if ep % hp["log_step"] == 0:
                total = self.train_loss_total(model, train_graphs, variant, device)
                # [ЗАСВАР] model.train() устгав — loop эхэнд дуудагддаг
                sched.step(total)
                monitor = -total
                if monitor > best_monitor + 1e-4:
                    best_monitor = monitor
                    best_state   = {k: v.cpu().clone()
                                    for k, v in model.state_dict().items()}
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= hp["patience"]:
                        break

        if best_state:
            model.load_state_dict(
                {k: v.to(device) for k, v in best_state.items()})
        return model