"""
exp_config.py
=============
Туршилтын бүх тохируулга нэг газар. Гүн модулиуд (methods/*, cv/*)
эндээс уншина, тиймээс run_experiment.py-д нэг л удаа set_* дуудна.

Яагаад тусдаа модуль вэ?
  optimizer-ийн policy (lr), seed-ийн policy, determinism зэрэг
  нь методын гүн давхаргад хэрэгтэй. Дуудлагын гинжээр дамжуулбал
  арван функцийн signature өөрчлөгдөж, хуучин скриптүүд (exp_e6,
  exp_e7, run_ml_dl …) эвдэрнэ. Тиймээс тодорхой зарлагдсан, log
  хэвлэдэг модуль-түвшний policy ашиглав.

ЗАРЧИМ: default утгууд нь ХЭВЛЭГДСЭН ӨГҮҮЛЛИЙН үр дүнг гаргасан
        зан төлөвтэй яг тэнцүү. Шинэ зан төлөвийг зөвхөн тодорхой
        сонгоход л хэрэглэнэ. Тиймээс одоо байгаа results_partial.csv
        бүхэн хүчинтэй хэвээр, resume үед дахин ажиллахгүй.
"""
from __future__ import annotations

import os
import random
from typing import Iterable, Optional

import numpy as np
import torch
import torch.optim as optim

# ═══════════════════════════════════════════════════════════════
# 1. OPTIMIZER POLICY
# ═══════════════════════════════════════════════════════════════
# "fixed" : lr = FIXED_LR (0.005) for every model and strategy.  DEFAULT.
#           This is the setting that produced the reported results.
#           The tuning search samples an "lr" value, but it is not used
#           for training under this policy.
# "tuned" : lr = hp["lr"] from hp_best.json.  Opt-in alternative.
LR_SOURCE_DEFAULT = "fixed"
FIXED_LR_DEFAULT = 0.005
WEIGHT_DECAY_DEFAULT = 5e-4

_OPT_POLICY = {
    "lr_source": LR_SOURCE_DEFAULT,
    "fixed_lr": FIXED_LR_DEFAULT,
    "weight_decay": WEIGHT_DECAY_DEFAULT,
}


def set_optimizer_policy(lr_source: str = LR_SOURCE_DEFAULT,
                         fixed_lr: float = FIXED_LR_DEFAULT,
                         weight_decay: float = WEIGHT_DECAY_DEFAULT) -> None:
    if lr_source not in ("fixed", "tuned"):
        raise ValueError(f"lr_source буруу: {lr_source!r} ('fixed'|'tuned')")
    _OPT_POLICY.update(lr_source=lr_source, fixed_lr=float(fixed_lr),
                       weight_decay=float(weight_decay))


def get_optimizer_policy() -> dict:
    return dict(_OPT_POLICY)


def resolve_lr(hp: Optional[dict]) -> float:
    """Policy-ийн дагуу бодит хэрэглэгдэх lr."""
    if _OPT_POLICY["lr_source"] == "tuned" and hp and "lr" in hp:
        return float(hp["lr"])
    return float(_OPT_POLICY["fixed_lr"])


def make_optimizer(params: Iterable, hp: Optional[dict] = None) -> optim.Adam:
    """Бүх сургалтын зам энэ функцээр optimizer үүсгэнэ."""
    return optim.Adam(params, lr=resolve_lr(hp),
                      weight_decay=_OPT_POLICY["weight_decay"])


def optimizer_tag() -> str:
    """Хавтасны нэрэнд хэрэглэх policy шошго (default-аас зөрсөн үед)."""
    if _OPT_POLICY["lr_source"] == "fixed":
        return "lrfix" + f"{_OPT_POLICY['fixed_lr']:g}".replace(".", "")
    return "lrtuned"


# ═══════════════════════════════════════════════════════════════
# 1b. EARLY STOPPING POLICY
# ═══════════════════════════════════════════════════════════════
# Өгүүлэл §III-D1: «The GNNs are trained using the Adam optimizer for
# up to 500 epochs, with early stopping based on training loss
# (patience 30).» — өөрөөр хэлбэл НЭГ дүрэм, таван стратегид ижил.
#
# "paper"  : epoch тутамд training loss үнэлж, 30 epoch сайжрахгүй бол
#            зогсоно. max_epochs = 500. Таван стратеги бүрт ИЖИЛ.
#            → §III-D1-тэй шууд нийцнэ, RQ2-ын харьцуулалт тэгш болно.
# "legacy" : нийлүүлэгдсэн архивуудын зан төлөв. Стратеги тус бүрт
#            өөр: baseline 10 epoch тутам × patience 30 (= 300 epoch),
#            semi-supervised 5 epoch тутам × patience 10 (= 50 epoch),
#            iterative_pseudo-д max_epochs = 200.
#            → Хэвлэгдсэн үр дүнг давтахад хэрэгтэй.
EARLY_STOP_MODE_DEFAULT = "legacy"

# "paper" горимын нэгдсэн параметрүүд
PAPER_EARLY_STOP = {
    "max_epochs"      : 500,
    "log_step"        : 1,     # epoch тутамд үнэлнэ
    "patience"        : 30,    # 30 epoch сайжрахгүй бол зогсоно
    "plateau_patience": 10,    # ReduceLROnPlateau, epoch-оор
}

# "legacy" горимын стратеги тус бүрийн параметрүүд (архивын утгууд)
LEGACY_EARLY_STOP = {
    "baseline"         : {"max_epochs": 500, "log_step": 10, "patience": 30,
                          "plateau_patience": 10},
    "iterative_pseudo" : {"max_epochs": 200, "log_step": 5,  "patience": 10,
                          "plateau_patience": 15},
    "mean_teacher"     : {"max_epochs": 500, "log_step": 5,  "patience": 10,
                          "plateau_patience": 15},
    "label_propagation": {"max_epochs": 500, "log_step": 5,  "patience": 10,
                          "plateau_patience": 15},
}

_ES = {"mode": EARLY_STOP_MODE_DEFAULT}


def set_early_stop_mode(mode: str = EARLY_STOP_MODE_DEFAULT) -> None:
    if mode not in ("paper", "legacy"):
        raise ValueError(f"early_stop_mode буруу: {mode!r} ('paper'|'legacy')")
    _ES["mode"] = mode


def get_early_stop_mode() -> str:
    return _ES["mode"]


def early_stop_params(method: str) -> dict:
    """
    Тухайн аргын early-stopping параметр.
    method : "baseline" | "iterative_pseudo" | "mean_teacher"
             | "label_propagation"
    """
    if _ES["mode"] == "paper":
        return dict(PAPER_EARLY_STOP)
    return dict(LEGACY_EARLY_STOP.get(method, LEGACY_EARLY_STOP["baseline"]))


def early_stop_overrides(method: str) -> dict:
    """
    Аргын DEFAULT_HP-г дарж бичих утгууд.
    "legacy" үед хоосон (арга өөрийн тогтмолыг хэрэглэнэ).
    """
    if _ES["mode"] == "legacy":
        return {}
    p = early_stop_params(method)
    return {"max_epochs": p["max_epochs"], "log_step": p["log_step"],
            "patience": p["patience"]}


def early_stop_tag() -> str:
    return "es" + _ES["mode"]


# ═══════════════════════════════════════════════════════════════
# 1c. TRAINING LOOP POLICY
# ═══════════════════════════════════════════════════════════════
# "unified" : labeled_only / zero_label ч base_method.train_one_graph-ийг
#             хэрэглэнэ → граф тутамд нэг optimizer step, mixed precision,
#             grad clipping, class weight. Таван стратеги механикийн
#             хувьд ЯГ ижил болж, зөвхөн нэмэлт loss гишүүнээрээ
#             ялгаатай болно. §III-D1-ийн «mixed-precision training»
#             бүх загварт үнэн болно.
# "legacy"  : архивын зан төлөв. baseline нь epoch тутамд НЭГ step
#             (бүх графын gradient хуримтлуулна) бөгөөд AMP хэрэглэхгүй.
TRAIN_LOOP_DEFAULT = "legacy"
_LOOP = {"mode": TRAIN_LOOP_DEFAULT}


def set_train_loop(mode: str = TRAIN_LOOP_DEFAULT) -> None:
    if mode not in ("unified", "legacy"):
        raise ValueError(f"train_loop буруу: {mode!r} ('unified'|'legacy')")
    _LOOP["mode"] = mode


def get_train_loop() -> str:
    return _LOOP["mode"]


def train_loop_tag() -> str:
    return "loop" + _LOOP["mode"]


# ═══════════════════════════════════════════════════════════════
# 2. SEED POLICY
# ═══════════════════════════════════════════════════════════════
# "legacy" : seed-ийг method.train() / run_baseline() ДОТОР, өөрөөр
#            хэлбэл build_model()-ийн ДАРАА тавина. Загварын жингийн
#            инициализаци нь процессийн тухайн үеийн глобал RNG
#            төлөвөөс хамаарна (өмнөх fold, өмнөх хослол, Optuna trial).
#            → ижил SEED-ээр ажиллуулсан ч бит-хувьд давтагдахгүй.
#            Хэвлэгдсэн үр дүн ИЙМ байсан.
# "strict" : seed-ийг build_model()-ийн ӨМНӨ, хослол тус бүрт
#            (fold, model, method, variant, direction, seed)-ээс
#            гаргасан тодорхой утгаар тавина. Давтагдана.
SEED_POLICY_DEFAULT = "legacy"
_SEED_POLICY = {"mode": SEED_POLICY_DEFAULT, "deterministic": False}


def set_seed_policy(mode: str = SEED_POLICY_DEFAULT,
                    deterministic: bool = False) -> None:
    if mode not in ("legacy", "strict"):
        raise ValueError(f"seed_policy буруу: {mode!r} ('legacy'|'strict')")
    _SEED_POLICY.update(mode=mode, deterministic=bool(deterministic))
    if deterministic:
        # cudnn.benchmark=True нь алгоритмыг runtime-д сонгодог тул
        # давтагдах чанарыг эвддэг.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            # scatter_add (label propagation, GIN aggregation) нь CUDA дээр
            # детерминистик биш → warn_only=True, бүрэн детерминизм
            # баталгаажихгүй гэдгийг өгүүлэлд тэмдэглэнэ.
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    else:
        torch.backends.cudnn.benchmark = True


def get_seed_policy() -> dict:
    return dict(_SEED_POLICY)


def seed_policy_tag() -> str:
    return _SEED_POLICY["mode"]


def derive_seed(base_seed: int, *parts) -> int:
    """
    (fold, model, method, variant, direction) гэх мэт хэсгүүдээс
    тогтвортой, давтагдах seed гаргана. Python-ийн hash()
    процесс хооронд өөрчлөгддөг тул zlib.crc32 ашиглана.
    """
    import zlib
    key = "|".join(str(p) for p in parts)
    return (int(base_seed) * 1_000_003 + zlib.crc32(key.encode("utf-8"))) % (2 ** 31 - 1)


def set_global_seed(seed: int) -> None:
    """torch / numpy / random бүгдийг нэг дор тавина."""
    seed = int(seed) % (2 ** 31 - 1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_for_run(base_seed: int, fold_id, model, method, variant,
                 edge_direction: str = "forward") -> int:
    """
    Нэг туршилтын (хослолын) seed.
      legacy : base_seed (хуучин зан төлөв — доторх manual_seed-тэй ижил)
      strict : хослолоос гаргасан тодорхой seed
    """
    if _SEED_POLICY["mode"] == "legacy":
        return int(base_seed)
    return derive_seed(base_seed, fold_id, model, method, variant,
                       edge_direction)


# ═══════════════════════════════════════════════════════════════
# 3. EDGE-WEIGHT HP POLICY  (шүүмж B3: capacity confound)
# ═══════════════════════════════════════════════════════════════
# "per_variant" : T1/T2/T3 тус бүрт тусад нь HP хайна.
#                 Хэвлэгдсэн зан төлөв. Үр дүнд GraphTransformer
#                 T1 hidden=256, T2/T3 hidden=64 болсон → ирмэгийн
#                 жингийн нөлөө сүлжээний хэмжээтэй хольцолдсон.
# "match_t1"    : T2/T3 нь T1-ийн HP-г ЯГ хуулж авна. Зөвхөн
#                 edge_attr-ийн өргөн (4 → 5) өөрчлөгдөнө.
#                 → ирмэгийн жингийн нөлөө тусгаарлагдана.
EDGE_WEIGHT_HP_MODE_DEFAULT = "per_variant"
_EW_HP = {"mode": EDGE_WEIGHT_HP_MODE_DEFAULT}


def set_edge_weight_hp_mode(mode: str = EDGE_WEIGHT_HP_MODE_DEFAULT) -> None:
    if mode not in ("per_variant", "match_t1"):
        raise ValueError(f"edge_weight_hp_mode буруу: {mode!r}")
    _EW_HP["mode"] = mode


def get_edge_weight_hp_mode() -> str:
    return _EW_HP["mode"]


def edge_weight_hp_tag() -> str:
    return "hpvar" if _EW_HP["mode"] == "per_variant" else "hpt1"


# ═══════════════════════════════════════════════════════════════
# 3b. ITERATIVE PSEUDO-LABELING: best-state selection
# ═══════════════════════════════════════════════════════════════
# "legacy" : reported behaviour.  During the pseudo-label iterations the
#            best-state tracker starts at -1.0 and is compared with the
#            negative *summed* training loss, which is almost always
#            below -1.0.  The best state is therefore never updated in the
#            iterations, and the model returned is the pre-training state.
#            Kept as the default so that the reported numbers reproduce.
# "fixed"  : the tracker starts at -inf, so each iteration keeps its own
#            best state as described in the text.  Changes the results of
#            iterative_pseudo; use it for new experiments.
IP_BEST_STATE_DEFAULT = "legacy"
_IP = {"mode": IP_BEST_STATE_DEFAULT}


def set_ip_best_state(mode: str = IP_BEST_STATE_DEFAULT) -> None:
    if mode not in ("legacy", "fixed"):
        raise ValueError(f"ip_best_state буруу: {mode!r} ('legacy'|'fixed')")
    _IP["mode"] = mode


def get_ip_best_state() -> str:
    return _IP["mode"]


# ═══════════════════════════════════════════════════════════════
# 4. ТОХИРГООНЫ ХУРААНГУЙ (log / provenance)
# ═══════════════════════════════════════════════════════════════

def config_summary() -> dict:
    return {
        "lr_source": _OPT_POLICY["lr_source"],
        "fixed_lr": _OPT_POLICY["fixed_lr"],
        "weight_decay": _OPT_POLICY["weight_decay"],
        "seed_policy": _SEED_POLICY["mode"],
        "deterministic": _SEED_POLICY["deterministic"],
        "edge_weight_hp_mode": _EW_HP["mode"],
        "early_stop_mode": _ES["mode"],
        "train_loop": _LOOP["mode"],
        "ip_best_state": _IP["mode"],
    }


# Үр дүнгийн хавтсанд хадгалагдаж, resume-ийн үед тулгагдах хэсэг.
# Эдгээр нь АЛЬ НЭГ нь зөрвөл үр дүн харьцуулагдах боломжгүй.
FINGERPRINT_KEYS = ("lr_source", "fixed_lr", "weight_decay",
                    "seed_policy", "early_stop_mode", "train_loop",
                    "edge_weight_hp_mode", "ip_best_state")


def policy_fingerprint() -> dict:
    c = config_summary()
    return {k: c[k] for k in FINGERPRINT_KEYS}


def fingerprint_diff(stored: dict) -> list:
    """Хадгалагдсан fingerprint-тэй зөрүү. Хоосон бол нийцнэ."""
    cur = policy_fingerprint()
    out = []
    for k in FINGERPRINT_KEYS:
        if k not in stored:
            continue                      # хуучин run_config.json — алгасна
        if stored[k] != cur[k]:
            out.append((k, stored[k], cur[k]))
    return out


def print_config() -> None:
    c = config_summary()
    print("  ── Туршилтын policy ─────────────────────────────")
    print(f"     lr_source           : {c['lr_source']}"
          + ("  (hp['lr'] from hp_best.json)"
             if c["lr_source"] == "tuned"
             else f"  (= {c['fixed_lr']:g}, reported setting)"))
    print(f"     weight_decay        : {c['weight_decay']}")
    print(f"     early_stop_mode     : {c['early_stop_mode']}"
          + ("  (epoch тутам, patience 30, таван стратегид ижил)"
             if c["early_stop_mode"] == "paper"
             else "  (стратеги тус бүрт өөр — АРХИВЫН зан төлөв)"))
    print(f"     train_loop          : {c['train_loop']}"
          + ("  (train_one_graph, AMP, граф тутам step)"
             if c["train_loop"] == "unified"
             else "  (baseline: epoch тутам step, AMP-гүй)"))
    print(f"     seed_policy         : {c['seed_policy']}"
          + ("  (архивтай ижил, бит-давтагдахгүй)"
             if c["seed_policy"] == "legacy" else "  (давтагдана)"))
    print(f"     deterministic       : {c['deterministic']}")
    print(f"     edge_weight_hp_mode : {c['edge_weight_hp_mode']}")
    print(f"     ip_best_state       : {c['ip_best_state']}")
    print("  ─────────────────────────────────────────────────")
