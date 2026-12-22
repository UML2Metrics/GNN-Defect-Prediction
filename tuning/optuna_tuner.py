"""
tuning/optuna_tuner.py
=======================
Optuna-д тулгуурласан гиперпараметрийн хайлт.

optuna_db зааж өгвөл SQLite-д хадгалж resume боломжтой болно.
Зааж өгөхгүй бол санах ойд ажиллана (тасарвал алдагдана).
"""

import warnings
from typing import Optional

import torch

warnings.filterwarnings("ignore")

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False
    warnings.warn("optuna суулгаагүй — random search горим ашиглана")

from data.data_utils import evaluate, split_val, METRIC_COLS
from data.scaling import scale_split
from models.registry import build_model
from methods.registry import build_method
from tuning.search_space import (
    get_default_backbone, get_default_ss_hp,
    sample_backbone_hp, sample_ss_hp,
)
from exp_config import get_seed_policy, set_global_seed

TUNE_METRIC = "AUC"


# ─────────────────────────────────────────────────────────────
# Backbone HP тааруулах
# ─────────────────────────────────────────────────────────────

def tune_backbone(
    model_name : str,
    graphs     : list[dict],
    device     : torch.device,
    variant    : str = "T1_no_weight",
    n_trials   : int = 20,
    seed       : int = 42,
    val_ratio  : float = 0.15,
    optuna_db  : Optional[str] = None,
) -> dict:
    """
    Backbone HP-г Optuna эсвэл random search-ээр тааруулна.

    optuna_db : "path/to/study.db"  →  SQLite-д хадгалж resume боломжтой
                None                →  санах ойд л ажиллана
    """
    tr_g, val_g = split_val(graphs, val_ratio, seed)
    # train-аас fit → tr_g, val_g transform (inner split)
    tr_g, val_g = scale_split(tr_g, val_g)

    if HAS_OPTUNA:
        return _optuna_backbone(
            model_name, tr_g, val_g, device, variant, n_trials, seed, optuna_db)
    else:
        return _random_backbone(
            model_name, tr_g, val_g, device, variant, n_trials, seed)


def _optuna_backbone(model_name, tr_g, val_g, device, variant,
                     n_trials, seed, optuna_db):
    study_name = f"backbone_{model_name}_{variant}"
    storage    = f"sqlite:///{optuna_db}" if optuna_db else None

    study = optuna.create_study(
        study_name     = study_name,
        storage        = storage,
        load_if_exists = True,          # resume: 이미 있으면 이어서
        direction      = "maximize",
        sampler        = optuna.samplers.TPESampler(seed=seed),
    )

    # 이미 완료된 trial 수 확인 → 남은 만큼만 실행
    already_done = len([t for t in study.trials
                        if t.state == optuna.trial.TrialState.COMPLETE])
    remaining    = max(0, n_trials - already_done)
    if remaining == 0:
        print(f"  [tune] {study_name} 이미 {already_done}회 완료 — skip")
        return study.best_params

    def objective(trial):
        # RGCN: FastRGCNConv weight matrix O(hidden² × num_rel) → VRAM хязгаарлана
        if model_name == "RGCN":
            hidden_choices = [64, 128]
            n_layers_max   = 3
        else:
            hidden_choices = [64, 128, 256]
            n_layers_max   = 4

        hp = {
            "hidden"  : trial.suggest_categorical("hidden",   hidden_choices),
            "n_layers": trial.suggest_int("n_layers", 2, n_layers_max),
            "dropout" : trial.suggest_float("dropout", 0.3, 0.6, step=0.1),
            "lr"      : trial.suggest_float("lr", 1e-3, 1e-2, log=True),
            "heads"   : trial.suggest_categorical("heads", [2, 4, 8]),
        }
        return _eval_backbone(model_name, hp, tr_g, val_g, device, variant, seed)

    study.optimize(objective, n_trials=remaining, show_progress_bar=False)
    best = study.best_params
    print(f"  [tune] {study_name}  best {TUNE_METRIC}={study.best_value:.4f}"
          f"  HP={best}")
    return best


def _random_backbone(model_name, tr_g, val_g, device, variant, n_trials, seed):
    import random
    rng      = random.Random(seed)
    best_hp  = get_default_backbone()
    best_val = -1.0

    for i in range(n_trials):
        hp  = sample_backbone_hp(rng, model_name)
        val = _eval_backbone(model_name, hp, tr_g, val_g, device, variant, seed)
        if val > best_val:
            best_val, best_hp = val, hp

    print(f"  [tune] backbone_{model_name}_{variant}  "
          f"best {TUNE_METRIC}={best_val:.4f}  HP={best_hp}  (random)")
    return best_hp


def _eval_backbone(model_name, hp, tr_g, val_g, device, variant, seed):
    import torch
    in_dim = tr_g[0]["x"].shape[1]
    try:
        # strict policy: загвар үүсгэхийн ӨМНӨ seed тавих
        if get_seed_policy()["mode"] == "strict":
            set_global_seed(seed)
        model = build_model(model_name, in_dim, hp, device, variant)
        from methods.registry import run_baseline
        row = run_baseline(
            "labeled_only", model,
            tr_g, val_g, variant, device, fold_id=-1, seed=seed,
            backbone_hp=hp)
        return float(row.get(TUNE_METRIC) or 0.0)
    except torch.OutOfMemoryError:
        # VRAM хүрэлцэхгүй HP → trial-г 0.0-р бүтэлгүйтүүлнэ (study үргэлжилнэ)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return 0.0
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────
# SS method HP тааруулах
# ─────────────────────────────────────────────────────────────

def tune_ss_method(
    method_name : str,
    model_name  : str,
    backbone_hp : dict,
    graphs      : list[dict],
    device      : torch.device,
    variant     : str = "T1_no_weight",
    n_trials    : int = 15,
    seed        : int = 42,
    val_ratio   : float = 0.15,
    optuna_db   : Optional[str] = None,
) -> dict:
    """
    SS арга HP-г random search-ээр тааруулна.
    optuna_db зааж өгвөл Optuna + SQLite ашиглана.
    """
    tr_g, val_g = split_val(graphs, val_ratio, seed)
    # train-аас fit → tr_g, val_g transform (inner split)
    tr_g, val_g = scale_split(tr_g, val_g)

    if HAS_OPTUNA and optuna_db:
        return _optuna_ss(
            method_name, model_name, backbone_hp,
            tr_g, val_g, device, variant, n_trials, seed, optuna_db)
    else:
        return _random_ss(
            method_name, model_name, backbone_hp,
            tr_g, val_g, device, variant, n_trials, seed)


def _optuna_ss(method_name, model_name, backbone_hp,
               tr_g, val_g, device, variant, n_trials, seed, optuna_db):
    from tuning.search_space import SS_SEARCH_SPACE
    study_name = f"ss_{method_name}_{model_name}_{variant}"
    storage    = f"sqlite:///{optuna_db}"

    study = optuna.create_study(
        study_name     = study_name,
        storage        = storage,
        load_if_exists = True,
        direction      = "maximize",
        sampler        = optuna.samplers.TPESampler(seed=seed),
    )
    already_done = len([t for t in study.trials
                        if t.state == optuna.trial.TrialState.COMPLETE])
    remaining    = max(0, n_trials - already_done)
    if remaining == 0:
        print(f"  [tune] {study_name} 이미 {already_done}회 완료 — skip")
        return study.best_params

    space = SS_SEARCH_SPACE.get(method_name, {})

    def objective(trial):
        hp = {}
        for k, choices in space.items():
            hp[k] = trial.suggest_categorical(k, choices)
        return _eval_ss(method_name, model_name, backbone_hp, hp,
                        tr_g, val_g, device, variant, seed)

    study.optimize(objective, n_trials=remaining, show_progress_bar=False)
    best = study.best_params
    print(f"  [tune] {study_name}  best {TUNE_METRIC}={study.best_value:.4f}"
          f"  HP={best}")
    return best


def _random_ss(method_name, model_name, backbone_hp,
               tr_g, val_g, device, variant, n_trials, seed):
    import random
    rng      = random.Random(seed)
    best_hp  = get_default_ss_hp(method_name)
    best_val = -1.0

    for _ in range(n_trials):
        hp  = sample_ss_hp(method_name, rng)
        val = _eval_ss(method_name, model_name, backbone_hp, hp,
                       tr_g, val_g, device, variant, seed)
        if val > best_val:
            best_val, best_hp = val, hp

    print(f"  [tune] ss_{method_name}_{model_name}_{variant}  "
          f"best {TUNE_METRIC}={best_val:.4f}  HP={best_hp}")
    return best_hp


def _eval_ss(method_name, model_name, backbone_hp, ss_hp,
             tr_g, val_g, device, variant, seed):
    import torch
    in_dim = tr_g[0]["x"].shape[1]
    try:
        if get_seed_policy()["mode"] == "strict":
            set_global_seed(seed)
        model  = build_model(model_name, in_dim, backbone_hp, device, variant)
        method = build_method(method_name, ss_hp, seed)
        trained      = method.train(model, tr_g, val_g, variant, device,
                                    backbone_hp=backbone_hp)
        yt, yp, ypr  = method.predict(trained, val_g, variant, device)
        metrics      = evaluate(yt, yp, ypr)
        return float(metrics.get(TUNE_METRIC) or 0.0)
    except Exception:
        return 0.0
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()