"""
cv/outer_cv.py
===============
Outer N-Fold Cross-Project CV.

Fold × Model × Method × Variant × Seed бүрийн туршилт явуулна.
Ирмэгийн чиглэл (forward / reversed / bi / none) нь run_direction()
түвшинд сонгогдож, энд зөвхөн бүртгэгдэнэ.

Бүтэц:
  run_outer_cv(...)
    └─ fold → model → method → variant → seed
         └─ _run_combination(...)
              └─ method.train() → predict() → evaluate()

Resume түлхүүр:
  (fold, model, method, variant, edge_direction_tag, seed)

  Хуучин results_partial.csv-д seed / edge_direction багана байхгүй.
  Тэдгээр мөрийг legacy_seed ба legacy_dir_tag-аар бөглөж уншина,
  тиймээс ӨМНӨХ ҮР ДҮН ДАХИН АЖИЛЛАХГҮЙ.
"""

import os
import time
import traceback
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.cuda

from data.data_utils import evaluate, graph_to_data, METRIC_COLS
from data.data_utils import VARIANTS, apply_gt_weights, DIRECTION_TAGS
from data.scaling import scale_split
from models.registry import build_model, GNN_MODELS
from methods.registry import (
    build_method, run_baseline,
    SS_METHODS, ALL_METHODS,
)
from tuning.search_space import get_default_backbone, get_default_ss_hp
from cv.inner_cv import get_hp

from exp_config import (
    get_seed_policy, seed_for_run, set_global_seed, config_summary,
)

# Resume түлхүүрийн багана
KEY_COLS = ["fold", "model", "method", "variant", "edge_direction", "seed"]


# ─────────────────────────────────────────────────────────────
# ГАДААД CV НЭГДСЭН ФУНКЦ
# ─────────────────────────────────────────────────────────────

def run_outer_cv(
    graphs       : list[dict],
    folds        : dict[int, dict],
    backbone_hp  : dict,
    ss_hp        : dict,
    device       : torch.device,
    model_names  : list[str] = None,
    method_names : list[str] = None,
    variant_names: list[str] = None,
    partial_csv  : str = "results_partial.csv",
    seed         : int = 42,
    seeds        : "list[int] | None" = None,
    edge_direction: str = "forward",
    interrupted  : list = None,
    gt_weights_by_fold: Optional[dict] = None,
    gt_weight_mode: str = "global",
    extra_row_info: Optional[dict] = None,
) -> list[dict]:
    """
    Fold × Model × Method × Variant × Seed бүрийн туршилт явуулна.

    Parameters
    ----------
    backbone_hp   : {model_name: {variant: hp_dict}}
    ss_hp         : {method_name: {model_name: {variant: hp_dict}}}
    partial_csv   : Resume зориулалттай хэсэгчилсэн үр дүн
    variant_names : None → бүх variant
    seed          : үндсэн seed (seeds=None үед зөвхөн энэ ажиллана)
    seeds         : хэд хэдэн seed. None → [seed]
    edge_direction: "forward" | "reversed" | "bi" | "none" (бүртгэлд)
    interrupted   : [bool] — signal handler-аас тасалдлын дохио
    gt_weights_by_fold : {fold_id: {rel_type_id: w}} — T3 жинг fold
                         бүрт солино (None → глобал)

    Returns
    -------
    all_rows : бүх (fold × model × method × variant × seed) үр дүн
    """
    _model_names   = model_names   or GNN_MODELS
    _method_names  = method_names  or ALL_METHODS
    _variant_names = variant_names or list(VARIANTS.keys())
    _seeds         = [int(s) for s in (seeds if seeds else [seed])]
    _interrupted   = interrupted or [False]
    dir_tag        = DIRECTION_TAGS[edge_direction]

    # Resume — хуучин мөрүүдэд багана дутуу байж болно
    done_keys, all_rows = _load_done(partial_csv,
                                     legacy_dir_tag=dir_tag,
                                     legacy_seed=_seeds[0])

    # Хичнээн туршилт байхыг зөв тоолох: edge_attr дэмждэггүй загварууд
    # T2/T3-д алгасагддаг тул бодит тоог урьдчилж тооцно.
    planned = [
        (f, mn, mth, var, sd)
        for f in sorted(folds.keys())
        for mn in _model_names
        for mth in _method_names
        for var in _variant_names
        for sd in _seeds
        if not (_skip_variant(mn, var))
    ]
    done_n = sum(1 for (f, mn, mth, var, sd) in planned
                 if (f, mn, mth, var, dir_tag, sd) in done_keys)
    print(f"\n[outer_cv] Нийт туршилт: {len(planned)}  "
          f"(дууссан={done_n}, үлдсэн={len(planned) - done_n})  "
          f"direction={edge_direction}  seeds={_seeds}")

    fold_ids = sorted(folds.keys())

    for fold_id in fold_ids:
        if _interrupted[0]:
            break

        test_fams  = set(folds[fold_id]["families"])
        train_fams = {
            fam
            for fi, fv in folds.items()
            if fi != fold_id
            for fam in fv["families"]
        }
        test_g_raw  = [g for g in graphs if g["family"] in test_fams]
        train_g_raw = [g for g in graphs if g["family"] in train_fams]

        if not test_g_raw or not train_g_raw:
            print(f"FOLD {fold_id} [SKIP] "
                  f"test={len(test_g_raw)} train={len(train_g_raw)}")
            continue

        # Энэ fold-д бодитоор ажиллах зүйл үлдсэн эсэхийг шалгана —
        # бүгд дууссан бол scaling/apply_gt_weights-ийг огт хийхгүй.
        pending = [(mn, mth, var, sd)
                   for mn in _model_names
                   for mth in _method_names
                   for var in _variant_names
                   for sd in _seeds
                   if not _skip_variant(mn, var)
                   and (fold_id, mn, mth, var, dir_tag, sd) not in done_keys]
        if not pending:
            print(f"FOLD {fold_id} — бүх хослол дууссан, алгаслаа")
            continue

        print(f"\n{'='*60}")
        print(f"FOLD {fold_id} | test={len(test_g_raw)} train={len(train_g_raw)}"
              f" | үлдсэн хослол={len(pending)}")
        print(f"  Test families: {sorted(test_fams)}")

        # Fold-specific scaling: train-аас fit → train, test transform
        train_g, test_g = scale_split(train_g_raw, test_g_raw)

        # Fold-ын T3 GT attention жин (train ба test хоёуланд ижил)
        gt_info = dict(extra_row_info or {})
        if gt_weights_by_fold is not None:
            fw = gt_weights_by_fold[fold_id]
            train_g = apply_gt_weights(train_g, fw)
            test_g  = apply_gt_weights(test_g,  fw)
            gt_str  = ";".join(f"{t}:{fw[t]:.6f}" for t in sorted(fw))
            gt_info.update({"gt_weight_mode": gt_weight_mode,
                            "gt_weights": gt_str})
            print(f"  T3 жин ({gt_weight_mode}): {gt_str}")

        for mn in _model_names:
            if _interrupted[0]:
                break
            for method in _method_names:
                if _interrupted[0]:
                    break
                for variant in _variant_names:
                    if _interrupted[0]:
                        break
                    # GraphSAGE/GIN/RGCN нь scalar edge_attr-г
                    # message passing-д тооцдоггүй тул T2/T3 нь T1-тэй
                    # ЯГ ижил үр дүн гаргана → давхардлыг алгасна.
                    if _skip_variant(mn, variant):
                        continue

                    for sd in _seeds:
                        if _interrupted[0]:
                            break
                        key = (fold_id, mn, method, variant, dir_tag, sd)
                        if key in done_keys:
                            continue

                        b_hp, s_hp = get_hp(backbone_hp, ss_hp,
                                            mn, method, variant)

                        row = _run_combination(
                            fold_id, mn, method, variant,
                            b_hp, s_hp,
                            train_g, test_g,
                            device, sd, edge_direction,
                        )
                        if row is None:
                            continue
                        row.update(gt_info)
                        row["edge_direction"] = dir_tag
                        row["seed"]           = sd

                        all_rows.append(row)
                        done_keys.add(key)
                        _append_row(partial_csv, row)

    return all_rows


def _skip_variant(model_name: str, variant: str) -> bool:
    """edge_attr-г хэрэглэдэггүй загварын T2/T3 давхардлыг алгасах."""
    return (model_name in ("GraphSAGE", "GIN", "RGCN")
            and variant != "T1_no_weight")


# ─────────────────────────────────────────────────────────────
# НЭГ ХОСЛОЛЫН ТУРШИЛТ
# ─────────────────────────────────────────────────────────────

def _run_combination(
    fold_id, model_name, method_name, variant,
    backbone_hp, ss_hp,
    train_graphs, test_graphs,
    device, seed, edge_direction="forward",
) -> Optional[dict]:
    """Нэг (fold × model × method × variant × seed) туршилт."""
    print(f"  {model_name:<18} × {method_name:<22} × {variant:<16} "
          f"× seed={seed:<6}", end=" → ")
    t0 = time.time()

    # Seed-ийг build_model()-ийн ӨМНӨ тавина (strict policy).
    # legacy policy-д seed_for_run() нь base seed-ийг буцаана, мөн
    # доорх set_global_seed нь method.train() доторх manual_seed-тэй
    # ижил утга тавих тул хуучин зан төлөв хэвээр хадгалагдана.
    run_seed = seed_for_run(seed, fold_id, model_name, method_name,
                            variant, edge_direction)
    if get_seed_policy()["mode"] == "strict":
        set_global_seed(run_seed)

    try:
        in_dim = train_graphs[0]["x"].shape[1]
        model  = build_model(model_name, in_dim, backbone_hp, device, variant)

        if method_name in SS_METHODS:
            method  = build_method(method_name, ss_hp, run_seed)
            trained = method.train(model, train_graphs, [], variant, device,
                                   backbone_hp=backbone_hp)
            yt, yp, ypr = method.predict(trained, test_graphs, variant, device)
            metrics = evaluate(yt, yp, ypr)
            elapsed = round(time.time() - t0, 1)
            print(f"AUC={metrics.get('AUC', float('nan')):.3f}  "
                  f"F1m={metrics.get('F1_macro', float('nan')):.3f}  "
                  f"MCC={metrics.get('MCC', float('nan')):.3f}  [{elapsed}s]")
            row = {
                "model"  : model_name,
                "method" : method_name,
                "variant": variant,
                "fold"   : fold_id,
                "N_train": sum(int(g["labeled_mask"].sum())
                               for g in train_graphs),
                "N_test" : int(len(yt)),
                "elapsed": elapsed,
                **metrics,
            }

        elif method_name in ("labeled_only", "zero_label"):
            row = run_baseline(
                method_name, model,
                train_graphs, test_graphs,
                variant, device, fold_id, run_seed,
                backbone_hp=backbone_hp)
            row["model"]   = model_name
            row["variant"] = variant

        else:
            print(f"ТОДОРХОЙГҮЙ АРГА: {method_name}")
            return None

    except Exception as e:
        print(f"АЛДАА: {e}")
        traceback.print_exc()
        return None
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    row["run_seed"] = run_seed
    return row


# ─────────────────────────────────────────────────────────────
# RESUME ТУСЛАХ
# ─────────────────────────────────────────────────────────────

def _append_row(partial_csv: str, row: dict) -> None:
    """
    Нэг мөрийг partial CSV-д нэмнэ.

    АНХААР: хуучин файлд seed / edge_direction багана байхгүй байж
    болно. Шинэ багана нэмэгдвэл append хийхэд багана зөрөх тул
    файлын header-ийг уншиж, шинэ баганатай бол бүх файлыг нэг удаа
    дахин бичиж өргөтгөнө.
    """
    df_new = pd.DataFrame([row])
    if not os.path.exists(partial_csv):
        df_new.to_csv(partial_csv, index=False)
        return

    header = pd.read_csv(partial_csv, nrows=0).columns.tolist()
    missing = [c for c in df_new.columns if c not in header]
    if missing:
        # Багана өргөтгөх: хуучин мөрүүдийг хадгалж, шинэ баганыг NaN-аар
        old = pd.read_csv(partial_csv, on_bad_lines="skip")
        merged = pd.concat([old, df_new], ignore_index=True)
        merged.to_csv(partial_csv, index=False)
        print(f"    [resume] CSV-д {missing} багана нэмэгдлээ "
              f"({len(old)} хуучин мөр хадгалагдсан)")
        return

    df_new.reindex(columns=header).to_csv(
        partial_csv, mode="a", header=False, index=False)


def _load_done(partial_csv: str,
               legacy_dir_tag: str = "fwd",
               legacy_seed: int = 42) -> tuple[set, list]:
    """
    Resume: дууссан хослолын түлхүүр ба мөрүүдийг уншина.

    legacy_dir_tag / legacy_seed : эдгээр багана байхгүй хуучин
        мөрүүдийг ийм утгаар бөглөнө. Тиймээс хэвлэгдсэн үр дүн
        дахин ажиллахгүй.
    """
    if not os.path.exists(partial_csv):
        return set(), []

    try:
        df = pd.read_csv(partial_csv, on_bad_lines="skip")
    except Exception as e:
        print(f"[resume] {partial_csv} унших алдаа: {e} — хоосноос эхэлнэ")
        return set(), []

    required = {"fold", "model", "method", "variant"}
    if not required.issubset(df.columns):
        print(f"[resume] {partial_csv}-д шаардлагатай багана дутуу "
              f"({sorted(required - set(df.columns))}) — хоосноос эхэлнэ")
        return set(), []

    before = len(df)
    df = df.dropna(subset=list(required))
    skipped = before - len(df)
    if skipped:
        print(f"[resume] {skipped} corrupt мөр алгасав (хагас бичигдсэн)")

    # Хуучин багана дүүргэх
    if "edge_direction" not in df.columns:
        df["edge_direction"] = legacy_dir_tag
        print(f"[resume] edge_direction багана байхгүй → "
              f"хуучин мөрүүдийг '{legacy_dir_tag}' гэж тооцлоо")
    else:
        df["edge_direction"] = df["edge_direction"].fillna(legacy_dir_tag)

    if "seed" not in df.columns:
        df["seed"] = legacy_seed
        print(f"[resume] seed багана байхгүй → "
              f"хуучин мөрүүдийг seed={legacy_seed} гэж тооцлоо")
    else:
        df["seed"] = pd.to_numeric(df["seed"], errors="coerce").fillna(legacy_seed)

    for mc in METRIC_COLS:
        if mc in df.columns:
            df[mc] = pd.to_numeric(df[mc], errors="coerce")

    rows = df.to_dict("records")
    done = {
        (int(r["fold"]), r["model"], r["method"], r["variant"],
         str(r["edge_direction"]), int(r["seed"]))
        for r in rows
    }
    print(f"[resume] {len(rows)} мөр, {len(done)} дууссан хослол")
    return done, rows
