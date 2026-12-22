"""
models/registry_ml_dl.py
=========================
ML/DL загваруудын бүртгэл ба Optuna search space.

Өмнөх GNN registry (models/registry.py)-тэй ижил зарчим:
  build_ml_dl_model(name, input_dim, hp) → sklearn-compatible загвар

Шинэ загвар нэмэх бол:
  1. models/ml_dl_models.py-д загварыг хэрэгжүүл
  2. ML_DL_REGISTRY-д бүртгэ
  3. run_ML_DL.py өөрчлөлтгүйгээр таних
"""

from __future__ import annotations
from typing import Any

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    XGBClassifier = None
    _HAS_XGB = False

from models.ml_dl_models import (
    MLPClassifier,
    TabTransformerClassifier,
    TabNetClassifier,
    TabMClassifier,
    MambularClassifier,
)


# ─────────────────────────────────────────────────────────────
# Default HP
# ─────────────────────────────────────────────────────────────
# ТЭМДЭГЛЭЛ — Mambular:
#   __init__ параметрүүд : d_model, n_layers, d_state, d_conv, expand,
#                          dropout, numerical_preprocessing, n_bins,
#                          max_epochs, lr, patience, batch_size, val_size,
#                          class_weight
#   weight_decay байхгүй — Mambular Adam optimizer-т AdamW биш ашигладаг.
#   Бусад DL загваруудаас ялгаатайгаар weight_decay хэрэглэгдэхгүй.

DEFAULT_ML_DL_HP: dict[str, dict] = {
    "XGBoost": {
        "n_estimators": 300, "max_depth": 6,
        "learning_rate": 0.05, "subsample": 0.8,
        "colsample_bytree": 0.8, "min_child_weight": 1,
        "reg_alpha": 1e-8, "reg_lambda": 1.0,  # L1/L2 reg default
    },
    "RF": {
        "n_estimators": 300, "max_depth": None,
        "min_samples_split": 2, "min_samples_leaf": 1,
        "max_features": "sqrt",  # sklearn default
    },
    "ET": {
        "n_estimators": 300, "max_depth": None,
        "min_samples_split": 2, "min_samples_leaf": 1,
        "max_features": "sqrt",  # sklearn default
    },
    "MLP": {
        "hidden_dim": 128, "dropout": 0.3,
        "lr": 1e-3, "weight_decay": 1e-4,
        "max_epochs": 200, "patience": 20, "batch_size": 64,
    },
    "TabTransformer": {
        "hidden_dim": 64, "n_heads": 4, "n_layers": 2,
        "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4,
        "max_epochs": 200, "patience": 20, "batch_size": 64,
    },
    "TabNet": {
        "n_d": 32, "n_steps": 3, "dropout": 0.1,
        "lr": 2e-3, "weight_decay": 1e-5,
        "max_epochs": 50, "patience": 10, "batch_size": 64,
    },
    # ── TabM: Gorishniy et al. ICLR 2025 ────────────────────
    # Paper default: AdamW lr=0.002, weight_decay=0.0003
    # k=32 (ensemble size), n_blocks=3, d_block=128
    "TabM": {
        "k": 32, "n_blocks": 3, "d_block": 128, "dropout": 0.1,
        "lr": 2e-3, "weight_decay": 3e-4,
        "max_epochs": 50, "patience": 10, "batch_size": 256,
    },
    # ── Mambular: weight_decay байхгүй, expand байхгүй ─────
    # [ЗАСВАР] numerical_preprocessing="standardization" тогтмол болгов.
    # Өмнөх "ple" (n_bins=64) нь feature бүрт 64 token үүсгэдэг тул
    # SSM нь 66×64=4,224 token боловсруулж нэг trial 2+ цаг болдог байсан.
    # standardization нь SSM-д тохиромжтой — sequential feature дарааллыг
    # scale тэнцвэртэй байдлаар дамжуулна, Lightning trainer-ийн overhead алга.
    "Mambular": {
        "d_model": 64, "n_layers": 4, "d_state": 16,
        "d_conv": 4, "dropout": 0.1,
        "numerical_preprocessing": "standardization", "n_bins": 64,
        "max_epochs": 50, "patience": 10,
        "batch_size": 128, "val_size": 0.1,
        "class_weight": "balanced",
    },
}

# ─────────────────────────────────────────────────────────────
# Optuna search space
# ─────────────────────────────────────────────────────────────
# Формат: (төрөл, arg1, arg2, [log=True])
#   "int"   → suggest_int(name, arg1, arg2)
#   "float" → suggest_float(name, arg1, arg2, log=log)
#   "cat"   → suggest_categorical(name, arg1)

ML_DL_SEARCH_SPACE: dict[str, dict] = {
    "XGBoost": {
        "n_estimators":     ("int",   100, 1000),
        "max_depth":        ("int",   3,   10),
        "learning_rate":    ("float", 0.005, 0.3,  True),
        "subsample":        ("float", 0.5, 1.0),
        "colsample_bytree": ("float", 0.4, 1.0),
        "min_child_weight": ("int",   1,   10),
        "reg_alpha":        ("float", 1e-8, 10.0, True),  # L1
        "reg_lambda":       ("float", 1e-8, 10.0, True),  # L2
    },
    "RF": {
        "n_estimators":      ("int",   100, 1000),
        # max_depth: None (unlimited) нь RF-д хамгийн чухал утга —
        # suggest_int None дэмждэггүй тул categorical ашиглана.
        "max_depth":         ("cat",   [5, 10, 20, None]),
        "min_samples_split": ("int",   2,   20),
        "min_samples_leaf":  ("int",   1,   10),
        "max_features":      ("cat",   ["sqrt", "log2", None]),
    },
    "ET": {
        "n_estimators":      ("int",   100, 1000),
        "max_depth":         ("cat",   [5, 10, 20, None]),
        "min_samples_split": ("int",   2,   20),
        "min_samples_leaf":  ("int",   1,   10),
        "max_features":      ("cat",   ["sqrt", "log2", None]),
    },
    "MLP": {
        "hidden_dim":   ("int",   64,   256),
        "dropout":      ("float", 0.1,  0.5),
        "lr":           ("float", 1e-4, 1e-2, True),
        "weight_decay": ("float", 1e-5, 1e-3, True),
    },
    "TabTransformer": {
        # [ЗАСВАР] hidden_dim дээд хязгаар 128→256 болгов.
        # Huang et al.(2020) paper: d_model ∈ {16,32,64,128,256}
        "hidden_dim": ("int",   32,  256),
        "n_heads":    ("cat",   [2, 4, 8]),
        "n_layers":   ("int",   1,   6),
        "dropout":    ("float", 0.0, 0.4),
        "lr":         ("float", 1e-4, 5e-3, True),
        "weight_decay": ("float", 1e-6, 1e-3, True),
    },
    "TabNet": {
        # Arik & Pfister(2021) paper: N_d ∈ {8,16,24,32,64,128}
        "n_d":    ("int",   16,  128),
        "n_steps":("int",   3,   8),
        # paper: lr ∈ [0.005, 0.02]
        "lr":     ("float", 5e-3, 2e-2, True),
        "weight_decay": ("float", 1e-6, 1e-3, True),
        "gamma":  ("float", 0.5, 2.0),
    },
    # ── TabM: Gorishniy et al. ICLR 2025, Appendix D.9 ──────
    "TabM": {
        "k":       ("cat",   [8, 16, 32, 64]),      # ensemble size
        "n_blocks":("int",   1, 4),                  # MLP depth
        "d_block": ("cat",   [64, 128, 256, 512]),   # hidden dim
        "dropout": ("float", 0.0, 0.5),
        "lr":      ("float", 1e-4, 1e-2, True),
        "weight_decay": ("float", 1e-5, 1e-3, True),
    },
    "Mambular": {
        # [ЗАСВАР] d_model дээд хязгаар 128→256 болгов.
        # Thielmann et al.(2024) paper: d_model ∈ {32,64,128,256}
        "d_model":  ("int",   32,  256),
        # [ЗАСВАР] n_layers дээд хязгаар 6→8 болгов.
        # Thielmann et al.(2024) paper: n_layers ∈ {2,4,6,8}
        "n_layers": ("int",   2,   8),
        "d_state":  ("cat",   [8, 16, 32, 64]),
        "d_conv":   ("cat",   [2, 4]),
        "dropout":  ("float", 0.0, 0.5),
        "lr":       ("float", 1e-4, 1e-2, True),
        "batch_size": ("cat", [128, 256]),
        # numerical_preprocessing-г хайлтад оруулахгүй — эх өгүүллийн дагуу
        # PLE тогтмол ашиглана (DEFAULT-д тохируулсан). n_bins нь d_model-тэй
        # автоматаар тэнцдэг тул dimension тэлэлт хяналттай байна.
    },
}

# ─────────────────────────────────────────────────────────────
# Загварын нэрсийн жагсаалт
# ─────────────────────────────────────────────────────────────

ML_MODELS = ["RF", "ET"] + (["XGBoost"] if _HAS_XGB else [])
DL_MODELS = ["MLP", "TabTransformer", "TabNet", "TabM", "Mambular"]
ALL_ML_DL  = ML_MODELS + DL_MODELS


# ─────────────────────────────────────────────────────────────
# Загвар бүтээх
# ─────────────────────────────────────────────────────────────

def build_ml_dl_model(name: str, input_dim: int, hp: dict | None = None):
    """
    name, input_dim, hp-аас sklearn-compatible загвар үүсгэнэ.
    hp=None бол DEFAULT_ML_DL_HP ашиглана.

    ТЭМДЭГЛЭЛ: hp нь suggest_ml_dl_hp()-аас ирсэн Optuna параметрүүд +
    DEFAULT_ML_DL_HP-н default утгуудын нийлбэр байна.
    Загвар тус бүрд зөвхөн тухайн загварын параметрийг шууд нэрлэж дамжуулна
    (MambularClassifier(**p) биш) — тийм байж ажиллахгүй keyword гарахгүй.
    """
    p = dict(DEFAULT_ML_DL_HP.get(name, {}))
    if hp:
        p.update(hp)

    if name == "XGBoost":
        if not _HAS_XGB:
            raise ImportError("xgboost суулгаагүй байна")
        return XGBClassifier(
            n_estimators      = p["n_estimators"],
            max_depth         = p["max_depth"],
            learning_rate     = p["learning_rate"],
            subsample         = p["subsample"],
            colsample_bytree  = p["colsample_bytree"],
            min_child_weight  = p.get("min_child_weight", 1),
            reg_alpha         = p.get("reg_alpha",  1e-8),
            reg_lambda        = p.get("reg_lambda", 1.0),
            use_label_encoder = False,
            eval_metric       = "logloss",
            random_state      = 42,
            scale_pos_weight  = p.get("scale_pos_weight", 1),
            n_jobs            = -1,
        )

    elif name == "RF":
        return RandomForestClassifier(
            n_estimators     = p["n_estimators"],
            max_depth        = p.get("max_depth"),
            min_samples_split= p["min_samples_split"],
            min_samples_leaf = p["min_samples_leaf"],
            max_features     = p.get("max_features", "sqrt"),
            random_state=42, n_jobs=-1,
        )

    elif name == "ET":
        return ExtraTreesClassifier(
            n_estimators     = p["n_estimators"],
            max_depth        = p.get("max_depth"),
            min_samples_split= p["min_samples_split"],
            min_samples_leaf = p["min_samples_leaf"],
            max_features     = p.get("max_features", "sqrt"),
            random_state=42, n_jobs=-1,
        )

    elif name == "MLP":
        return MLPClassifier(
            input_dim   = input_dim,
            hidden_dim  = p["hidden_dim"],
            dropout     = p["dropout"],
            lr          = p["lr"],
            weight_decay= p["weight_decay"],
            max_epochs  = p["max_epochs"],
            patience    = p["patience"],
            batch_size  = p["batch_size"],
        )

    elif name == "TabTransformer":
        return TabTransformerClassifier(
            input_dim   = input_dim,
            hidden_dim  = p["hidden_dim"],
            n_heads     = p["n_heads"],
            n_layers    = p["n_layers"],
            dropout     = p["dropout"],
            lr          = p["lr"],
            weight_decay= p["weight_decay"],
            max_epochs  = p["max_epochs"],
            patience    = p["patience"],
            batch_size  = p["batch_size"],
        )

    elif name == "TabNet":
        _n_d = p["n_d"]
        return TabNetClassifier(
            input_dim   = input_dim,
            n_d         = _n_d,
            n_a         = _n_d,
            n_steps     = p["n_steps"],
            gamma       = p.get("gamma", 1.5),
            lr          = p["lr"],
            weight_decay= p["weight_decay"],
            max_epochs  = p["max_epochs"],
            patience    = p["patience"],
            batch_size  = p["batch_size"],
        )

    elif name == "TabM":
        # Gorishniy et al. ICLR 2025 — AdamW, paper default params
        return TabMClassifier(
            input_dim    = input_dim,
            k            = p.get("k", 32),
            n_blocks     = p.get("n_blocks", 3),
            d_block      = p.get("d_block", 128),
            dropout      = p.get("dropout", 0.1),
            lr           = p["lr"],
            weight_decay = p["weight_decay"],
            max_epochs   = p["max_epochs"],
            patience     = p["patience"],
            batch_size   = p["batch_size"],
        )

    elif name == "Mambular":
        # weight_decay, expand байхгүй — MambularClassifier API-д тохируулсан
        # [ЗАСВАР] Эх өгүүллийн дагуу n_bins = d_model болгоно.
        # Paper: "PLE encoding dimension is adapted to always match the
        # embedding dimensionality". Optuna d_model сонгох бүрт n_bins-г
        # түүнтэй тэнцүүлж dimension тэлэлтийг хяналттай байлгана.
        return MambularClassifier(
            d_model                 = p["d_model"],
            n_layers                = p["n_layers"],
            d_state                 = p["d_state"],
            d_conv                  = p["d_conv"],
            dropout                 = p["dropout"],
            numerical_preprocessing = p["numerical_preprocessing"],
            n_bins                  = p["d_model"],   # n_bins = d_model (paper)
            max_epochs              = p["max_epochs"],
            lr                      = p["lr"],
            patience                = p["patience"],
            batch_size              = p["batch_size"],
            val_size                = p["val_size"],
            class_weight            = p["class_weight"],
        )

    else:
        raise ValueError(
            f"Unknown ML/DL model: '{name}'. Available: {ALL_ML_DL}"
        )


# ─────────────────────────────────────────────────────────────
# Optuna HP suggest
# ─────────────────────────────────────────────────────────────

def suggest_ml_dl_hp(trial, name: str) -> dict:
    """
    ML_DL_SEARCH_SPACE-аас Optuna trial parameter suggest хийнэ.

    DEFAULT_ML_DL_HP-н утгуудыг суурь болгоод search space-н параметрүүдийг
    дээрээс override хийнэ. Ингэснээр search space-д ороогүй параметрүүд
    (жишээ: max_epochs, patience, val_size) default утгаараа хэвээр үлдэнэ.
    """
    p    = dict(DEFAULT_ML_DL_HP.get(name, {}))
    spec = ML_DL_SEARCH_SPACE.get(name, {})

    for pname, pdef in spec.items():
        kind = pdef[0]
        if kind == "int":
            p[pname] = trial.suggest_int(pname, pdef[1], pdef[2])
        elif kind == "float":
            log = pdef[3] if len(pdef) > 3 else False
            p[pname] = trial.suggest_float(pname, pdef[1], pdef[2], log=log)
        elif kind == "cat":
            p[pname] = trial.suggest_categorical(pname, pdef[1])

    return p