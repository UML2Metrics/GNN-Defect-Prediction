"""
methods/registry.py
====================
Аргын нэрээр instance үүсгэх factory.
labeled_only / zero_label baseline-уудыг мөн агуулна.

Засварууд:
  - run_baseline: class weight нэмэв (base_method-тай нийцүүлэв)
"""

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from exp_config import (make_optimizer, early_stop_params,
                        get_early_stop_mode, get_train_loop)
from data.data_utils import (
    graph_to_data, evaluate, prepare_zero_label, METRIC_COLS,
)
from .iterative_pseudo  import IterativePseudo
from .mean_teacher      import MeanTeacher
from .label_propagation import LabelPropagation
from .base_method       import (BaseMethod, _class_weight,
                                train_one_graph, make_scaler)

# ── Registry ─────────────────────────────────────────────────
_METHOD_REGISTRY: dict[str, type] = {
    "iterative_pseudo" : IterativePseudo,
    "mean_teacher"     : MeanTeacher,
    "label_propagation": LabelPropagation,
}

SS_METHODS  = list(_METHOD_REGISTRY.keys())
ALL_METHODS = SS_METHODS + ["labeled_only", "zero_label"]


def build_method(method_name: str, hp: dict, seed: int = 42) -> BaseMethod:
    if method_name not in _METHOD_REGISTRY:
        raise ValueError(
            f"Unknown method '{method_name}'. "
            f"SS methods: {SS_METHODS}"
        )
    return _METHOD_REGISTRY[method_name](hp=hp, seed=seed)

# ── Baseline сургалт (labeled_only / zero_label) ─────────────

_BASELINE_HP = {
    "max_epochs": 500,
    "log_step"  : 10,
    "patience"  : 30,
}


def _baseline_hp() -> dict:
    """
    exp_config.EARLY_STOP_MODE-ийн дагуу early-stopping параметр.
      "legacy" → _BASELINE_HP (архивын 10 / 30 = 300 epoch)
      "paper"  → epoch тутам үнэлж, patience 30 (§III-D1)
    Тестэд _BASELINE_HP-г дарж бичих боломж хэвээр үлдэнэ.
    """
    p = early_stop_params("baseline")
    if get_early_stop_mode() == "legacy":
        return {**p, **_BASELINE_HP}
    return {**_BASELINE_HP, **p}


def run_baseline(
    method: str,
    model: nn.Module,
    train_graphs: list[dict],
    test_graphs: list[dict],
    variant: str,
    device: torch.device,
    fold_id: int,
    seed: int = 42,
    backbone_hp: dict | None = None,
) -> dict:
    """
    labeled_only : шошгогүй node-уудыг орхино
    zero_label   : шошгогүйг 0 (clean) гэж таамаглана

    Returns: result row dict
    """
    torch.manual_seed(seed)
    t0 = time.time()

    tr_g = prepare_zero_label(train_graphs) if method == "zero_label" \
           else train_graphs

    hp       = _baseline_hp()
    unified  = (get_train_loop() == "unified")

    opt   = make_optimizer(model.parameters(), backbone_hp)
    sched = optim.lr_scheduler.ReduceLROnPlateau(
        opt, patience=hp["plateau_patience"], factor=0.5)
    # "unified" горимд semi-supervised аргуудтай ижил AMP хэрэглэнэ
    scaler = make_scaler(device) if unified else None
    _valid = torch.tensor([0, 1], device=device)

    best_loss, best_state, no_imp = 1e9, None, 0

    for ep in range(1, hp["max_epochs"] + 1):
        model.train()
        total_loss = 0.0

        if unified:
            # TRAIN_LOOP="unified": граф тутамд нэг optimizer step,
            # mixed precision, grad clipping, class weight — өөрөөр
            # хэлбэл гурван semi-supervised аргатай ЯГ ижил механик.
            # Ингэснээр таван стратеги зөвхөн нэмэлт loss гишүүнээрээ
            # ялгаатай болно (§III-D1-тэй нийцнэ).
            for g in tr_g:
                lm = g["labeled_mask"].to(device)
                if lm.sum() == 0:
                    continue
                data = graph_to_data(g, device, variant)
                try:
                    total_loss += float(train_one_graph(
                        model, opt, scaler, data, lm, device,
                        _valid_labels=_valid))
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    raise
                finally:
                    del data
        else:
            # TRAIN_LOOP="legacy" (архивын зан төлөв):
            # epoch-ийн эцэст НЭГ step, бүх графын gradient хуримтлуулна,
            # mixed precision хэрэглэхгүй.
            opt.zero_grad()
            for g in tr_g:
                lm = g["labeled_mask"].to(device)
                if lm.sum() == 0:
                    continue
                data = graph_to_data(g, device, variant)
                try:
                    out   = model.predict(data)
                    if isinstance(out, tuple):
                        out = out[0]
                    y     = data.y[lm]
                    valid = torch.isin(y, _valid)
                    if valid.sum() == 0:
                        continue
                    y_v  = y[valid]
                    cw   = _class_weight(y_v, device)
                    loss = F.cross_entropy(out[lm][valid], y_v, weight=cw)
                    loss.backward()
                    total_loss += loss.detach().item()
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    raise
                finally:
                    del data

            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if ep % hp["log_step"] == 0:
            tl = total_loss
            sched.step(tl)
            if tl < best_loss - 1e-4:
                best_loss = tl
                best_state = {k: v.cpu().clone()
                              for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= hp["patience"]:
                    break

    if best_state:
        model.load_state_dict(
            {k: v.to(device) for k, v in best_state.items()})

    # ── Predict ──────────────────────────────────────────────
    model.eval()
    yt_all, yp_all, ypr_all = [], [], []
    with torch.no_grad():
        for g in test_graphs:
            lm = g["labeled_mask"]
            if lm.sum() == 0:
                continue
            data = graph_to_data(g, device, variant)
            out  = model.predict(data)
            if isinstance(out, tuple):
                out = out[0]
            prob = F.softmax(out, dim=-1)[:, 1]
            m    = lm.to(device)
            yt   = data.y[m].cpu().numpy()
            yp   = out[m].argmax(-1).cpu().numpy()
            ypr  = prob[m].cpu().numpy()
            valid = np.isin(yt, [0, 1])
            if valid.sum() > 0:
                yt_all.append(yt[valid])
                yp_all.append(yp[valid])
                ypr_all.append(ypr[valid])

    if yt_all:
        yt  = np.concatenate(yt_all)
        yp  = np.concatenate(yp_all)
        ypr = np.concatenate(ypr_all)
    else:
        yt = yp = ypr = np.array([])

    metrics = evaluate(yt, yp, ypr)
    elapsed = round(time.time() - t0, 1)

    print(f"  {method:20s} variant={variant:16s} fold={fold_id} "
          f"AUC={metrics.get('AUC', float('nan')):.3f} "
          f"F1m={metrics.get('F1_macro', float('nan')):.3f} "
          f"MCC={metrics.get('MCC', float('nan')):.3f} [{elapsed}s]")

    return {
        "model"  : "model",
        "method" : method,
        "variant": variant,
        "fold"   : fold_id,
        "N_train": sum(int(g["labeled_mask"].sum()) for g in train_graphs),
        "N_test" : int(len(yt)),
        "elapsed": elapsed,
        **metrics,
    }