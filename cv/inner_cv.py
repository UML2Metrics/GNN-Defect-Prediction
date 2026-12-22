"""
cv/inner_cv.py
===============
Inner cross-validation: backbone болон SS method HP тааруулахад
ашиглана.

Гадаад fold-ийн train set-ийг inner CV-д ашиглаж HP-г сонгоно.

HP бүтэц (variant тус бүрт тусдаа):
  backbone_hp[model_name][variant]          → hp dict
  ss_hp[method_name][model_name][variant]   → hp dict

Яагаад variant тус бүрт тусдаа хайх вэ?
  T1 : edge_dim=4, T2/T3 : edge_dim=5  →  загварын хэмжээ өөр
  ∴ нэг HP бүх variant-д оновчтой байж чадахгүй
"""

import json
import os
from typing import Optional

import torch

from data.data_utils import VARIANTS
from tuning.optuna_tuner import tune_backbone, tune_ss_method
from tuning.search_space  import get_default_backbone, get_default_ss_hp
from exp_config import get_edge_weight_hp_mode


def run_inner_cv(
    model_names      : list[str],
    method_names     : list[str],
    search_graphs    : list[dict],
    device           : torch.device,
    variant_names    : list[str] | None = None,
    n_backbone_trials: int = 20,
    n_ss_trials      : int = 15,
    seed             : int = 42,
    hp_cache_path    : Optional[str] = None,
    optuna_db_dir    : Optional[str] = None,
) -> tuple[dict, dict]:
    """
    Backbone болон SS method HP-г inner CV-аар тааруулна.

    Parameters
    ----------
    variant_names    : None → бүх variant  ["T1_no_weight","T2_attr_weight","T3_gt_weight"]
    hp_cache_path    : HP-г JSON-д хадгалах зам (Resume зориулалттай)
    optuna_db_dir    : Optuna SQLite DB хадгалах хавтас
                       (None → санах ойд л ажиллана, тасарвал алдагдана)

    Returns
    -------
    backbone_hp : {model_name: {variant: hp_dict}}
    ss_hp       : {method_name: {model_name: {variant: hp_dict}}}
    """
    _variants = variant_names or list(VARIANTS.keys())

    # ── Resume: HP cache байвал ачаалах ─────────────────────
    backbone_hp: dict = {}
    ss_hp: dict       = {}
    if hp_cache_path and os.path.exists(hp_cache_path):
        with open(hp_cache_path, encoding="utf-8") as f:
            cached = json.load(f)
        backbone_hp = cached.get("backbone", {})
        ss_hp       = cached.get("ss", {})
        print(f"[inner_cv] HP cache ачааллав: {hp_cache_path}")

    # ── Backbone HP (model × variant) ───────────────────────
    for mn in model_names:
        if mn not in backbone_hp:
            backbone_hp[mn] = {}

        for var in _variants:
            # [ЗАСВАР] GraphSAGE/GIN: T2/T3 variant T1-тэй ижил тул HP хайхгүй.
            # T1-ийн HP-г T2/T3-д ч ашиглана.
            if mn in ("GraphSAGE", "GIN", "RGCN") and var != "T1_no_weight":
                if "T1_no_weight" in backbone_hp.get(mn, {}):
                    backbone_hp[mn][var] = backbone_hp[mn]["T1_no_weight"]
                continue

            # [шүүмж B3] match_t1: T2/T3 нь T1-ийн HP-г ЯГ хуулж авна.
            # Ингэснээр ирмэгийн жингийн нөлөө сүлжээний хэмжээтэй
            # хольцолдохгүй (хэвлэгдсэн хувилбарт T1 hidden=256,
            # T2/T3 hidden=64 болсон байсан).
            if get_edge_weight_hp_mode() == "match_t1" and var != "T1_no_weight":
                if "T1_no_weight" not in backbone_hp[mn]:
                    raise RuntimeError(
                        f"match_t1 горим: {mn}-ийн T1 backbone HP эхлээд "
                        f"хэрэгтэй. T1-ийг нэг удаа ажиллуулна уу.")
                backbone_hp[mn][var] = dict(backbone_hp[mn]["T1_no_weight"])
                print(f"[inner_cv] {mn}×{var} backbone HP ← T1 (match_t1) "
                      f"→ {backbone_hp[mn][var]}")
                continue

            if var in backbone_hp[mn]:
                print(f"[inner_cv] {mn}×{var} backbone HP cache-с авлаа "
                      f"→ {backbone_hp[mn][var]}")
                continue

            print(f"[inner_cv] {mn}×{var} backbone HP хайж байна ...")
            db_path = (_optuna_db(optuna_db_dir, f"backbone_{mn}_{var}")
                       if optuna_db_dir else None)

            backbone_hp[mn][var] = tune_backbone(
                model_name = mn,
                graphs     = search_graphs,
                device     = device,
                variant    = var,
                n_trials   = n_backbone_trials,
                seed       = seed,
                optuna_db  = db_path,
            )
            _save_cache(hp_cache_path, backbone_hp, ss_hp)

    # ── SS method HP (method × model × variant) ─────────────
    for mth in method_names:
        if mth not in ss_hp:
            ss_hp[mth] = {}
        for mn in model_names:
            if mn not in ss_hp[mth]:
                ss_hp[mth][mn] = {}
            for var in _variants:
                # [ЗАСВАР] GraphSAGE/GIN: T2/T3 variant T1-тэй ижил тул SS HP хайхгүй.
                if mn in ("GraphSAGE", "GIN", "RGCN") and var != "T1_no_weight":
                    if "T1_no_weight" in ss_hp[mth].get(mn, {}):
                        ss_hp[mth][mn][var] = ss_hp[mth][mn]["T1_no_weight"]
                    continue

                if get_edge_weight_hp_mode() == "match_t1" and var != "T1_no_weight":
                    if "T1_no_weight" not in ss_hp[mth][mn]:
                        raise RuntimeError(
                            f"match_t1 горим: {mth}×{mn}-ийн T1 SS HP "
                            f"эхлээд хэрэгтэй.")
                    ss_hp[mth][mn][var] = dict(ss_hp[mth][mn]["T1_no_weight"])
                    print(f"[inner_cv] {mth}×{mn}×{var} SS HP ← T1 (match_t1)")
                    continue

                if var in ss_hp[mth][mn]:
                    print(f"[inner_cv] {mth}×{mn}×{var} SS HP cache-с авлаа "
                          f"→ {ss_hp[mth][mn][var]}")
                    continue

                print(f"[inner_cv] {mth}×{mn}×{var} SS HP хайж байна ...")
                b_hp = backbone_hp.get(mn, {}).get(var, get_default_backbone())
                db_path = (_optuna_db(optuna_db_dir, f"ss_{mth}_{mn}_{var}")
                           if optuna_db_dir else None)

                ss_hp[mth][mn][var] = tune_ss_method(
                    method_name = mth,
                    model_name  = mn,
                    backbone_hp = b_hp,
                    graphs      = search_graphs,
                    device      = device,
                    variant     = var,
                    n_trials    = n_ss_trials,
                    seed        = seed,
                    optuna_db   = db_path,
                )
                _save_cache(hp_cache_path, backbone_hp, ss_hp)

    _save_cache(hp_cache_path, backbone_hp, ss_hp)
    return backbone_hp, ss_hp


# ── Туслах ──────────────────────────────────────────────────

def _save_cache(path: Optional[str], backbone_hp: dict, ss_hp: dict) -> None:
    """HP cache-г JSON-д хадгална. path=None бол skip."""
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"backbone": backbone_hp, "ss": ss_hp}, f, indent=2)


def _optuna_db(db_dir: str, study_name: str) -> str:
    """Optuna SQLite DB зам үүсгэнэ."""
    os.makedirs(db_dir, exist_ok=True)
    return os.path.join(db_dir, f"{study_name}.db")


def get_hp(
    backbone_hp: dict,
    ss_hp: dict,
    model_name: str,
    method_name: str,
    variant: str,
) -> tuple[dict, dict]:
    """
    Outer CV-д ашиглах HP-г авна.
    Cache-д байхгүй бол default-г буцаана.
    """
    b_hp = (backbone_hp.get(model_name, {}).get(variant)
            or get_default_backbone())
    s_hp = (ss_hp.get(method_name, {}).get(model_name, {}).get(variant)
            or get_default_ss_hp(method_name))
    return b_hp, s_hp