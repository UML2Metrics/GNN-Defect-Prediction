"""
methods/mean_teacher.py
========================
Mean Teacher semi-supervised арга.

Student + Teacher (EMA) загвар.
Unlabeled node-уудад consistency loss нэмнэ.
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from exp_config import (make_optimizer, early_stop_overrides,
                        early_stop_params)
from data.data_utils import graph_to_data
from .base_method import BaseMethod, make_scaler, _class_weight

DEFAULT_HP = {
    "ema_decay"  : 0.99,
    "consist_w"  : 0.5,
    "max_epochs" : 500,
    # [ЗАСВАР] patience 30→10, log_step 10→5
    "log_step"   : 5,
    "patience"   : 10,
}


class MeanTeacher(BaseMethod):
    """
    Student EMA → Teacher.
    Loss = CE(labeled) + consist_w × MSE(unlabeled softmax)
    """

    def train(self, model, train_graphs, val_graphs, variant, device,
              backbone_hp: dict | None = None):
        # exp_config.EARLY_STOP_MODE == "paper" үед epoch тутамд үнэлж
        # patience 30 (§III-D1). "legacy" үед DEFAULT_HP хэвээр.
        hp = {**DEFAULT_HP, **early_stop_overrides("mean_teacher"), **self.hp}
        torch.manual_seed(self.seed)

        student = model
        teacher = copy.deepcopy(model).to(device)
        for p in teacher.parameters():
            p.requires_grad_(False)

        opt    = make_optimizer(student.parameters(), backbone_hp)
        sched  = optim.lr_scheduler.ReduceLROnPlateau(
            opt, patience=early_stop_params("mean_teacher")["plateau_patience"],
            factor=0.5)
        scaler = make_scaler(device)
        use_amp = (scaler is not None)

        best_monitor, best_state, no_imp = -1e9, None, 0

        # [ЗАСВАР] Consistency weight sigmoid ramp-up.
        # Tarvainen & Valpola(2017): эхэн үед teacher муу таамаглал өгдөг тул
        # consistency cost-г 0-аас эхний хэдэн epoch-д аажим нэмэгдүүлнэ.
        # w(t) = max_w * exp(-5 * (1 - t/rampup)^2)  — paper-ийн sigmoid shape.
        rampup_len = max(1, int(0.1 * hp["max_epochs"]))   # эхний 10% epoch

        def _consist_weight(ep: int) -> float:
            if ep >= rampup_len:
                return hp["consist_w"]
            phase = 1.0 - ep / rampup_len
            import math
            return hp["consist_w"] * math.exp(-5.0 * phase * phase)

        for ep in range(1, hp["max_epochs"] + 1):
            student.train()
            teacher.eval()
            cur_consist_w = _consist_weight(ep)   # энэ epoch-ийн ramp-up жин

            for g in train_graphs:
                lm   = g["labeled_mask"].to(device)
                unlm = g["unlabeled_mask"].to(device)
                data = graph_to_data(g, device, variant)
                opt.zero_grad()

                from torch.amp import autocast
                with autocast("cuda", enabled=use_amp):
                    s_out = student.predict(data)
                    if isinstance(s_out, tuple):
                        s_out = s_out[0]

                    # CE loss: labeled node байвал тооцоолно
                    ce = torch.tensor(0.0, device=device)
                    if lm.sum() > 0:
                        y     = data.y[lm]
                        valid = torch.isin(y, torch.tensor([0, 1], device=device))
                        if valid.sum() > 0:
                            y_v = y[valid]
                            cw  = _class_weight(y_v, device)
                            ce  = F.cross_entropy(s_out[lm][valid], y_v, weight=cw)

                    # Consistency loss: unlabeled node байвал тооцоолно
                    consist = torch.tensor(0.0, device=device)
                    if unlm.sum() > 0:
                        with torch.no_grad():
                            t_out = teacher.predict(data)
                            if isinstance(t_out, tuple):
                                t_out = t_out[0]
                        s_p = F.softmax(s_out[unlm], dim=-1)
                        t_p = F.softmax(t_out[unlm], dim=-1).detach()
                        consist = F.mse_loss(s_p, t_p)

                    # [ЗАСВАР] ramp-up жин ашиглана (fixed consist_w биш)
                    loss = ce + cur_consist_w * consist

                # CE도 consist도 0이면 backward skip
                if loss.item() == 0.0:
                    del data
                    continue

                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    opt.step()
                del data

            # [ЗАСВАР] EMA update-г graph loop гадна, epoch эцэст нэг удаа хийнэ.
            # Өмнөх код: граф бүрт дуудаж байсан тул 100 граф байвал
            # effective decay = 0.99^100 ≈ 0.37 болж teacher хэт хурдан
            # шинэчлэгдэж EMA-ийн temporal ensemble үр нөлөө алдагддаг байсан.
            _update_ema(student, teacher, hp["ema_decay"])

            if ep % hp["log_step"] == 0:
                total = self.train_loss_total(teacher, train_graphs, variant, device)
                # [ЗАСВАР] teacher.train() устгав — EMA загвар eval горимд байх ёстой
                sched.step(total)
                monitor = -total
                if monitor > best_monitor + 1e-4:
                    best_monitor = monitor
                    best_state   = {k: v.cpu().clone()
                                    for k, v in teacher.state_dict().items()}
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= hp["patience"]:
                        break

        if best_state:
            teacher.load_state_dict(
                {k: v.to(device) for k, v in best_state.items()})
        return teacher


def _update_ema(student, teacher, alpha):
    # [ЗАСВАР] parameters() → state_dict()-аар давтана.
    # Өмнөх код: parameters() зөвхөн weight/bias шинэчилдэг байсан —
    # BatchNorm-ийн running_mean, running_var (buffers) орхигддог байсан.
    # GIN загварт BatchNorm1d байдаг тул teacher-ийн BN stats буруу байсан.
    with torch.no_grad():
        s_sd = student.state_dict()
        t_sd = teacher.state_dict()
        for key in t_sd:
            if t_sd[key].dtype.is_floating_point:
                t_sd[key].mul_(alpha).add_(s_sd[key].to(t_sd[key].device),
                                           alpha=1.0 - alpha)
        teacher.load_state_dict(t_sd)