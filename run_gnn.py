"""
run_gnn.py
==========
GNN experiments: 4 architectures x 5 labeling strategies x edge-weight
variants, evaluated with project-aware 10-fold cross-validation.

  Architectures : GraphSAGE, RGCN, GIN, GraphTransformer
  Strategies    : labeled_only, zero_label (Negative Labeling),
                  iterative_pseudo, mean_teacher, label_propagation
  Variants      : T1_no_weight   (paper T1, unweighted)
                  T3_gt_weight   (paper T2, attention-weighted)
                  T2_attr_weight (paper T3, frequency-weighted)
                  Weighted variants are run for GraphTransformer only,
                  which gives 4x5x10 + 2x5x10 = 300 training runs.

Defaults reproduce the reported setting (fixed lr 0.005, legacy early
stopping and training loop, forward edges, global attention constants).

Usage:
  python run_gnn.py --pt-dir DATA/pt_data_type --fold-json DATA/fold_design_10fold.json
  python run_gnn.py --help

Outputs (in <out-dir>/EXP_RESULTS/GNN_EXP for the default setting):
  results_partial.csv  resume file, one row per (fold, model, method, variant)
  results_final.csv    all rows
  results_summary.csv  fold mean +/- 95% CI per configuration
  results_by_fold.csv  per-fold values (input for analyze_stats.py)
  hp_best.json         tuned hyperparameters (reused when present)
  run_config.json      provenance: settings, policy, library versions
"""
import json
import os
import shutil
import signal
import sys
import warnings
import numpy as np
import pandas as pd
import torch
warnings.filterwarnings("ignore")
# ── Experiment modules ───────────────────────────────────────
from data.data_utils   import (
    load_graphs, load_feat_names, load_fold_design,
    evaluate, ci95, METRIC_COLS, VARIANTS,
    load_gt_weights_by_fold, edge_direction_dirs, get_num_rel,
    DIRECTION_TAGS, EDGE_DIRECTIONS, compute_indegree_stats,
)
from models.registry   import GNN_MODELS
from methods.registry  import ALL_METHODS, SS_METHODS
from cv.inner_cv       import run_inner_cv
from cv.outer_cv       import run_outer_cv
from tuning.search_space import get_default_backbone, get_default_ss_hp
import exp_config

# ═══════════════════════════════════════════════════════════════
# ТОХИРГОО — өөрийн зам руу өөрчлөнө
# ═══════════════════════════════════════════════════════════════

# Set from the command line (see parse_args).
PT_DIR    = None          # directory with one <project>.pt file per graph
OUT_BASE  = None          # results go to OUT_BASE/EXP_RESULTS/...
FEAT_CSV  = None          # only needed with --top-features
FOLD_JSON = None          # fold design (families per fold)

# ── Ажиллуулах ирмэгийн чиглэлүүд ───────────────────────────────
# Жишээ тохиргоонууд:
#   ["forward"]                     → хэвлэгдсэн туршилтыг нөхөх / resume
#   ["none"]                        → B2-ийн гол хяналт (хамгийн хямд)
#   ["none", "reversed", "bi"]      → бүтэн чиглэлийн ablation
EDGE_DIRECTIONS_TO_RUN = ["forward"]

# ── Seed ────────────────────────────────────────────────────────
# SEEDS[0] нь хуучин results_partial.csv-ийн seed гэж тооцогдоно
# (тэр файлд seed багана байхгүй). Тиймээс 42-ыг ҮРГЭЛЖ эхэнд
# үлдээж, шинэ seed-үүдийг ардаа нэмнэ.
#   [42]                 → хэвлэгдсэн зан төлөв
#   [42, 7, 1337, 2026, 31337] → шуугианы шалыг хэмжих
SEEDS = [42]
SEED  = SEEDS[0]          # хоцрогдсон нийцтэй байдлын тулд

# ── Policy (exp_config.py-д дэлгэрэнгүй) ────────────────────────
# Эдгээрийн АЛЬ НЭГ нь зөрвөл үр дүн харьцуулагдах боломжгүй болно.
# Тиймээс үр дүнгийн хавтас бүрт run_config.json-д бичигдэж,
# resume-ийн үед тулгагдана (зөрвөл код зогсоно).
#
# LR_SOURCE
#   "tuned" ← DEFAULT. hp["lr"]-г хэрэглэнэ. §III-D3 ба Table A1-тэй
#             нийцнэ. Нийлүүлэгдсэн архивт `lr=0.005` хатуу бичигдсэн
#             байсан нь регресс, энд засагдсан.
#   "fixed" → FIXED_LR тогтмол. Архивын зан төлөвийг давтах үед л.
#
# EARLY_STOP_MODE
#   "legacy" ← DEFAULT. Архивын зан төлөв: стратеги тус бүрт өөр
#              (baseline 300 epoch, SS 50 epoch, iterative 200 max).
#   "paper"  → §III-D1-ийн дагуу: epoch тутам үнэлж patience 30,
#              max 500, ТАВАН СТРАТЕГИД ИЖИЛ. RQ2-ын харьцуулалт
#              тэгш болно, гэхдээ бүх тоо өөрчлөгдөнө.
#
# TRAIN_LOOP
#   "legacy"  ← DEFAULT. baseline нь epoch тутам нэг step, AMP-гүй.
#   "unified" → baseline ч train_one_graph хэрэглэнэ: граф тутам step,
#               mixed precision. §III-D1-тэй нийцнэ.
LR_SOURCE           = "fixed"        # "fixed" | "tuned"
FIXED_LR            = 0.005          # LR_SOURCE="fixed" үед
EARLY_STOP_MODE     = "legacy"       # "legacy" | "paper"
TRAIN_LOOP          = "legacy"       # "legacy" | "unified"
SEED_POLICY         = "legacy"       # "legacy" | "strict"
DETERMINISTIC       = False          # True → cudnn.deterministic
EDGE_WEIGHT_HP_MODE = "per_variant"  # "per_variant" | "match_t1"

# T3 GT attention жин:
#   "global" → хуучин тогтмол (10 fold-ыг бүгдийг дунджилсан)
#   "lofo"   → fold k-д бусад fold-уудын attention (leave-one-fold-out)
#   "own"    → fold k-д зөвхөн fold k-ийн attention
GT_WEIGHT_MODE = "global"

FORWARD_RESULT_DIR = None   # set in main(): OUT_BASE/EXP_RESULTS/GNN_EXP
DIRECTION_ROOT     = None   # set in main(): OUT_BASE/EXP_RESULTS/EDGE_DIRECTION

# forward-аас өөр чиглэлийн HP:
#   "reuse"  → forward туршилтын hp_best.json-г хуулж ашиглана.
#              Зөвхөн чиглэл өөрчлөгдөнө, бусад бүх зүйл ижил (ablation).
#              АНХААР: энэ нь КОНСЕРВАТИВ ablation. Хэрэв reversed/bi/none
#              нь forward-ийн HP дор ч forward-тай тэнцвэл дүгнэлт
#              хүчтэй; дорд гарвал HP-ийн хазайлт байж болно.
#   "retune" → тухайн чиглэлийн граф дээр Optuna-г шинээр ажиллуулна.
REVERSED_HP_MODE = "reuse"

TOP_FEATURES = None
GPU_ID       = 0

# Inner CV тохиргоо
N_BACKBONE_TRIALS = 20
N_SS_TRIALS       = 15
INNER_FOLDS_SKIP  = [1, 2]    # HP search-д ашиглахгүй fold-ууд
OPTUNA_DB         = False     # False: backbone Optuna in memory, strategy HP random search (reported)
                              # True : SQLite studies, strategy HP also tuned with Optuna

# Туршилт хязгаарлах (None = бүгдийг ажиллуул)
RUN_MODELS   = ['GraphSAGE', 'RGCN', 'GIN', 'GraphTransformer']
RUN_METHODS  = ["labeled_only", "zero_label",
                "iterative_pseudo", "mean_teacher", "label_propagation"]
RUN_VARIANTS = ["T1_no_weight", "T2_attr_weight", "T3_gt_weight"]

# ═══════════════════════════════════════════════════════════════
# ТУСЛАХ ФУНКЦҮҮД
# ═══════════════════════════════════════════════════════════════

# Default policy — үүнтэй яг тэнцүү үед хавтасны нэрэнд шошго
# нэмэгдэхгүй, өөрөөр хэлбэл одоо байгаа хавтас дээр resume хийнэ.
_DEFAULT_POLICY = {
    "LR_SOURCE": "fixed",
    "EARLY_STOP_MODE": "legacy",
    "TRAIN_LOOP": "legacy",
    "SEED_POLICY": "legacy",
    "EDGE_WEIGHT_HP_MODE": "per_variant",
    "IP_BEST_STATE": "legacy",
}
IP_BEST_STATE = "legacy"      # "legacy" (reported) | "fixed"  (exp_config 3b)


def _policy_tags() -> tuple:
    """
    Default-аас зөрсөн policy-г хавтасны нэрэнд тусгах шошгууд.
    Хоосон бол хавтасны нэр хуучинтай ижил → resume үргэлжилнэ.
    Хоосон биш бол ТУСДАА хавтас → хуучин үр дүн хөндөгдөхгүй.
    """
    # Шошгыг ЗӨВХӨН энэ модулийн тогтмолуудаас гаргана (exp_config-ийн
    # дотоод төлөвөөс биш), ингэснээр main() policy-г тохируулахаас
    # өмнө дуудсан ч зөв утга гарна.
    tags = []
    if LR_SOURCE != _DEFAULT_POLICY["LR_SOURCE"]:
        tags.append("lrtuned")
    elif LR_SOURCE == "fixed" and FIXED_LR != 0.005:
        tags.append("lrfix" + f"{FIXED_LR:g}".replace(".", ""))
    if EARLY_STOP_MODE != _DEFAULT_POLICY["EARLY_STOP_MODE"]:
        tags.append("es" + EARLY_STOP_MODE)
    if TRAIN_LOOP != _DEFAULT_POLICY["TRAIN_LOOP"]:
        tags.append("loop" + TRAIN_LOOP)
    if SEED_POLICY != _DEFAULT_POLICY["SEED_POLICY"]:
        tags.append(SEED_POLICY)
    if EDGE_WEIGHT_HP_MODE != _DEFAULT_POLICY["EDGE_WEIGHT_HP_MODE"]:
        tags.append("hpt1" if EDGE_WEIGHT_HP_MODE == "match_t1" else "hpvar")
    if IP_BEST_STATE != _DEFAULT_POLICY["IP_BEST_STATE"]:
        tags.append("ipfix")
    return tuple(tags)


def _check_policy(result_dir: str, partial_csv: str) -> None:
    """
    Resume-ийн хамгаалалт.

    Хавтасд аль хэдийн үр дүн байгаа бол run_config.json-д хадгалсан
    policy-г одоогийнхтой тулгана. Зөрвөл ЗОГСОНО, учир нь өөр
    policy-тай мөрүүд нэг CSV-д хольцолдвол харьцуулалт утгагүй
    болно. Хэрэв run_config.json-д policy байхгүй (хуучин гүйлт) бол
    зөвхөн сануулга хэвлээд үргэлжилнэ.
    """
    cfg_path = os.path.join(result_dir, "run_config.json")
    if not os.path.exists(partial_csv):
        return
    if not os.path.exists(cfg_path):
        print(f"[!] {result_dir}-д үр дүн байгаа боловч run_config.json "
              f"байхгүй (хуучин гүйлт).")
        print(f"    Одоогийн policy: {exp_config.policy_fingerprint()}")
        print(f"    Эдгээр нь тэр үр дүнг гаргасан тохиргоотой ижил "
              f"гэдгийг ӨӨРӨӨ батална уу, эс бөгөөс хавтсыг нэрлэж "
              f"өөрчилнө.")
        return
    try:
        with open(cfg_path, encoding="utf-8") as f:
            stored = (json.load(f).get("policy") or {})
    except Exception as e:
        print(f"[!] {cfg_path} уншиж болсонгүй: {e}")
        return
    diff = exp_config.fingerprint_diff(stored)
    if diff:
        lines = "\n".join(f"      {k}: хадгалсан={a!r}  одоо={b!r}"
                           for k, a, b in diff)
        raise SystemExit(
            f"\n[ЗОГСЛОО] {result_dir}\n"
            f"  Хавтасд өөр policy-тай үр дүн байна:\n{lines}\n\n"
            f"  Эдгээр мөрүүд харьцуулагдах боломжгүй тул нэг CSV-д\n"
            f"  хольцолдуулахгүй. Дараахаас нэгийг сонгоно уу:\n"
            f"    1) run_experiment.py-ийн policy-г хадгалсантай тааруулах\n"
            f"    2) хавтсыг нэрлэж өөрчлөх (ж: _old нэмэх), шинээр эхлэх\n"
            f"    3) policy-г default-аас зөрүүлэх → өөр хавтас автоматаар "
            f"үүснэ")


def summarize(all_rows: list[dict], result_dir: str) -> None:
    """Нэгтгэсэн тайлан үүсгэж CSV хадгална."""
    final_csv   = os.path.join(result_dir, "results_final.csv")
    summary_csv = os.path.join(result_dir, "results_summary.csv")
    fold_csv    = os.path.join(result_dir, "results_by_fold.csv")
    noise_csv   = os.path.join(result_dir, "results_seed_noise.csv")

    df = pd.DataFrame(all_rows)
    for mc in METRIC_COLS:
        if mc in df.columns:
            df[mc] = pd.to_numeric(df[mc], errors="coerce")
    if "seed" not in df.columns:
        df["seed"] = SEED
    if "edge_direction" not in df.columns:
        df["edge_direction"] = "fwd"
    df.to_csv(final_csv, index=False)

    # ── Summary: model × method × variant × seed ────────────
    group_cols = ["edge_direction", "model", "method", "variant", "seed"]
    sum_rows = []
    for keys, grp in df.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row["n_folds"]   = int(grp["fold"].nunique())
        row["n_results"] = len(grp)
        for mc in METRIC_COLS:
            if mc not in grp.columns:
                continue
            fold_means = grp.groupby("fold")[mc].mean().dropna().values
            if len(fold_means) == 0:
                continue
            row[f"{mc}_mean"] = round(float(np.mean(fold_means)), 4)
            row[f"{mc}_std"]  = round(float(np.std(fold_means)),  4)
            row[f"{mc}_ci95"] = round(ci95(fold_means),           4)
        sum_rows.append(row)

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(summary_csv, index=False)

    # ── By fold ──────────────────────────────────────────────
    fold_rows = []
    for keys, grp in df.groupby(["edge_direction", "fold", "model",
                                 "method", "variant", "seed"], dropna=False):
        row = dict(zip(["edge_direction", "fold", "model",
                        "method", "variant", "seed"], keys))
        for mc in METRIC_COLS:
            if mc in grp.columns:
                row[f"{mc}_mean"] = round(float(grp[mc].mean()), 4)
        fold_rows.append(row)
    pd.DataFrame(fold_rows).to_csv(fold_csv, index=False)

    # ── Seed noise floor ────────────────────────────────────
    # Тохиргоо тус бүрт: fold-дундаж метрикийн seed хоорондын SD.
    # Энэ нь "шуугианы шал" — үүнээс жижиг эффект тайлбарлагдахгүй.
    if df_sum["seed"].nunique() > 1:
        noise_rows = []
        nkeys = ["edge_direction", "model", "method", "variant"]
        for keys, grp in df_sum.groupby(nkeys, dropna=False):
            row = dict(zip(nkeys, keys))
            row["n_seeds"] = int(grp["seed"].nunique())
            for mc in METRIC_COLS:
                col = f"{mc}_mean"
                if col not in grp.columns:
                    continue
                v = grp[col].dropna().values
                if len(v) < 2:
                    continue
                row[f"{mc}_seed_mean"]  = round(float(np.mean(v)), 4)
                row[f"{mc}_seed_sd"]    = round(float(np.std(v, ddof=1)), 4)
                row[f"{mc}_seed_range"] = round(float(v.max() - v.min()), 4)
            noise_rows.append(row)
        pd.DataFrame(noise_rows).to_csv(noise_csv, index=False)
        print(f"[Saved] {noise_csv}   ← seed-ийн шуугианы шал")

    # ── Console хэвлэх ───────────────────────────────────────
    print(f"\n{'='*94}")
    print("  НЭГТГЭСЭН ҮР ДҮН  (fold-дундаж ± CI95)")
    print(f"{'='*94}")
    print(f"  {'Dir':<5} {'Model':<17} {'Method':<20} {'Variant':<15} "
          f"{'seed':>6} {'AUC':>7} {'±':>6} {'F1m':>7} {'MCC':>7} {'n':>4}")
    print("  " + "─" * 92)
    for _, r in df_sum.sort_values(group_cols).iterrows():
        print(f"  {str(r['edge_direction']):<5} {str(r['model']):<17} "
              f"{str(r['method']):<20} {str(r['variant']):<15} "
              f"{int(r['seed']):>6} "
              f"{r.get('AUC_mean', float('nan')):7.4f} "
              f"{r.get('AUC_ci95', 0):6.4f} "
              f"{r.get('F1_macro_mean', float('nan')):7.4f} "
              f"{r.get('MCC_mean', float('nan')):7.4f} "
              f"{int(r.get('n_folds', 0)):4d}")

    print(f"\n[Saved] {final_csv}")
    print(f"[Saved] {summary_csv}")
    print(f"[Saved] {fold_csv}")


def _save_run_config(result_dir: str, direction: str,
                     graphs_stats: dict) -> None:
    """Provenance: ажилласан тохиргоог бүртгэнэ (нийтлэхэд хэрэгтэй)."""
    cfg = {
        "edge_direction"   : direction,
        "edge_direction_tag": DIRECTION_TAGS[direction],
        "num_relations"    : get_num_rel(),
        "seeds"            : SEEDS,
        "gt_weight_mode"   : GT_WEIGHT_MODE,
        "hp_mode"          : REVERSED_HP_MODE,
        "run_models"       : RUN_MODELS,
        "run_methods"      : RUN_METHODS,
        "run_variants"     : RUN_VARIANTS,
        "inner_folds_skip" : INNER_FOLDS_SKIP,
        "n_backbone_trials": N_BACKBONE_TRIALS,
        "n_ss_trials"      : N_SS_TRIALS,
        "optuna_db"        : bool(OPTUNA_DB),
        "policy"           : exp_config.policy_fingerprint(),
        "policy_full"      : exp_config.config_summary(),
        "graph_stats"      : {k: v for k, v in graphs_stats.items()
                              if k != "per_project"},
        "torch"            : torch.__version__,
    }
    with open(os.path.join(result_dir, "run_config.json"),
              "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def run_direction(direction, folds, feat_names, device, interrupted):
    """Нэг чиглэлийн бүтэн туршилт: ачаалах → HP → outer CV → нэгтгэл."""
    result_dir, attn_dir = edge_direction_dirs(
        OUT_BASE, direction, GT_WEIGHT_MODE, policy_tags=_policy_tags())
    os.makedirs(result_dir, exist_ok=True)
    tag = DIRECTION_TAGS[direction]

    print(f"\n{'#'*64}")
    print(f"  ЧИГЛЭЛ : {direction} ({tag})")
    print(f"  Seed   : {SEEDS}")
    print(f"  T3 жин : {GT_WEIGHT_MODE}"
          + ("" if GT_WEIGHT_MODE == "global" else f"  ({attn_dir})"))
    print(f"  Үр дүн : {result_dir}")
    print(f"{'#'*64}")

    # ── 0. Policy-ийн хамгаалалт ЭХЛЭЭД (өгөгдөл ачаалахаас ч өмнө).
    # run_config.json дарагдахаас, мөн ашиггүй ачаалалтаас сэргийлнэ.
    _check_policy(result_dir, os.path.join(result_dir, "results_partial.csv"))

    # ── 1. Өгөгдөл ачаалах (get_num_rel()-ийг энэ чиглэлд тохируулна) ──
    graphs = load_graphs(PT_DIR, feat_names, edge_direction=direction)
    print(f"Graph   : {len(graphs)}   num_rel={get_num_rel()}")

    # Message passing-ийн хүртээмжийн статистик (GPU шаардахгүй)
    st = compute_indegree_stats(graphs)
    print(f"Хүртээмж: nodes={st['n_nodes']:,}  edges={st['n_edges']:,}  "
          f"labeled={st['n_labeled']:,}")
    print(f"          in=0 & out=0 (тусгаарлагдсан) : {st['iso_rate']*100:.1f}%"
          f"   labeled дээр {st['lab_iso_rate']*100:.1f}%")
    print(f"          in=0 (мессеж хүлээж авахгүй)  : {st['indeg0_rate']*100:.1f}%"
          f"   labeled дээр {st['lab_indeg0_rate']*100:.1f}%")
    pd.DataFrame(st["per_project"]).to_csv(
        os.path.join(result_dir, "graph_reach_stats.csv"), index=False)

    _save_run_config(result_dir, direction, st)

    # T3 жинг fold бүрээр бэлдэнэ (туршилт эхлэхээс өмнө алдааг илрүүлэх)
    _need_t3 = RUN_VARIANTS is None or "T3_gt_weight" in RUN_VARIANTS
    gt_by_fold = (load_gt_weights_by_fold(attn_dir, sorted(folds), GT_WEIGHT_MODE)
                  if _need_t3 else None)
    if gt_by_fold:
        with open(os.path.join(result_dir, "gt_weights_by_fold.json"),
                  "w", encoding="utf-8") as f:
            json.dump({"mode": GT_WEIGHT_MODE, "direction": direction,
                       "attn_dir": attn_dir, "weights": gt_by_fold}, f, indent=2)
        print(f"T3 жин  : {len(gt_by_fold)} fold → gt_weights_by_fold.json")

    # ── 2. HP ────────────────────────────────────────────────
    hp_cache = os.path.join(result_dir, "hp_best.json")
    if result_dir != FORWARD_RESULT_DIR and REVERSED_HP_MODE == "reuse" \
            and not os.path.exists(hp_cache):
        src_hp = os.path.join(FORWARD_RESULT_DIR, "hp_best.json")
        if not os.path.exists(src_hp):
            raise FileNotFoundError(
                f"REVERSED_HP_MODE='reuse' боловч {src_hp} олдсонгүй. "
                f"Forward туршилтыг эхлээд ажиллуулах эсвэл 'retune' сонгоно уу.")
        shutil.copyfile(src_hp, hp_cache)
        print(f"[HP] forward HP хуулав: {src_hp} → {hp_cache}")

    search_fams = {
        fam
        for fi, fv in folds.items()
        if fi not in INNER_FOLDS_SKIP
        for fam in fv["families"]
    }
    search_graphs = [g for g in graphs if g["family"] in search_fams]
    _run_models  = RUN_MODELS  or GNN_MODELS
    _run_methods = [m for m in (RUN_METHODS or SS_METHODS)
                    if m in SS_METHODS]
    backbone_hp, ss_hp = run_inner_cv(
        model_names       = _run_models,
        method_names      = _run_methods,
        search_graphs     = search_graphs,
        device            = device,
        variant_names     = RUN_VARIANTS,
        n_backbone_trials = N_BACKBONE_TRIALS,
        n_ss_trials       = N_SS_TRIALS,
        seed              = SEED,
        hp_cache_path     = hp_cache,
        optuna_db_dir     = (os.path.join(result_dir, "optuna")
                             if OPTUNA_DB else None),
    )

    # ── 3. Outer CV ──────────────────────────────────────────
    partial_csv = os.path.join(result_dir, "results_partial.csv")
    all_rows = run_outer_cv(
        graphs        = graphs,
        folds         = folds,
        backbone_hp   = backbone_hp,
        ss_hp         = ss_hp,
        device        = device,
        model_names   = RUN_MODELS,
        method_names  = RUN_METHODS,
        variant_names = RUN_VARIANTS,
        partial_csv   = partial_csv,
        seed          = SEED,
        seeds         = SEEDS,
        edge_direction= direction,
        interrupted   = interrupted,
        gt_weights_by_fold = gt_by_fold,
        gt_weight_mode     = GT_WEIGHT_MODE,
        extra_row_info     = (None if result_dir == FORWARD_RESULT_DIR
                              else {"edge_direction": tag}),
    )

    # ── 4. Нэгтгэл ──────────────────────────────────────────
    if all_rows:
        if interrupted[0]:
            print(f"\n  Тасалдсан — {len(all_rows)} мөрийн хэсэгчилсэн "
                  f"үр дүн нэгтгэж байна ...")
        else:
            print(f"\n{'='*60}\n[{tag}] Үр дүн нэгтгэж байна ...")
        summarize(all_rows, result_dir)
    return result_dir, partial_csv


def compare_directions(result_dirs: dict[str, str]) -> None:
    """Чиглэл бүрийн results_summary.csv-г нэг хүснэгтэд нэгтгэнэ (forward орно)."""
    frames = []
    fwd_sum = os.path.join(FORWARD_RESULT_DIR, "results_summary.csv")
    if "forward" not in result_dirs and os.path.exists(fwd_sum):
        result_dirs = {"forward": FORWARD_RESULT_DIR, **result_dirs}
    for direction, rdir in result_dirs.items():
        p = os.path.join(rdir, "results_summary.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        if "edge_direction" not in df.columns:
            df.insert(0, "edge_direction", DIRECTION_TAGS[direction])
        frames.append(df)
    if not frames:
        return
    suffix = ("__" + "_".join(_policy_tags())) if _policy_tags() else ""
    out = os.path.join(DIRECTION_ROOT,
                       f"direction_comparison_gt_{GT_WEIGHT_MODE}{suffix}.csv")
    os.makedirs(DIRECTION_ROOT, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(out, index=False)
    print(f"[Saved] {out}")
    if "forward" in result_dirs and GT_WEIGHT_MODE != "global":
        print("  АНХААР: forward мөрүүд глобал T3 жинтэй (GNN_EXP). "
              "T3-ыг чиглэлийн хооронд харьцуулахдаа үүнийг тооцно уу.")


def parse_args(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        description="GNN experiments (4 architectures x 5 strategies x edge-weight variants).")
    ap.add_argument("--pt-dir", required=True,
                    help="directory with the per-project .pt graphs")
    ap.add_argument("--fold-json", required=True,
                    help="fold design JSON: {'folds': {'1': {'families': [...]}, ...}}")
    ap.add_argument("--out-dir", default=None,
                    help="results root (default: --pt-dir); results go to <out-dir>/EXP_RESULTS/")
    ap.add_argument("--models", nargs="+", default=RUN_MODELS, choices=GNN_MODELS)
    ap.add_argument("--methods", nargs="+", default=RUN_METHODS, choices=ALL_METHODS)
    ap.add_argument("--variants", nargs="+", default=RUN_VARIANTS, choices=list(VARIANTS))
    ap.add_argument("--directions", nargs="+", default=EDGE_DIRECTIONS_TO_RUN,
                    choices=EDGE_DIRECTIONS,
                    help="edge direction; 'forward' is the reported setting")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS,
                    help="first seed must stay 42 to reuse reported results")
    ap.add_argument("--gpu", type=int, default=GPU_ID)
    ap.add_argument("--backbone-trials", type=int, default=N_BACKBONE_TRIALS)
    ap.add_argument("--ss-trials", type=int, default=N_SS_TRIALS)
    ap.add_argument("--optuna-ss", action="store_true",
                    help="tune strategy HP with Optuna + SQLite instead of random search")
    ap.add_argument("--top-features", type=int, default=0,
                    help="use only the top-k features listed in --feat-csv (0 = all 66)")
    ap.add_argument("--feat-csv", default=None)
    # policies (defaults = reported setting)
    ap.add_argument("--lr-source", choices=["fixed", "tuned"], default=LR_SOURCE)
    ap.add_argument("--fixed-lr", type=float, default=FIXED_LR)
    ap.add_argument("--early-stop", choices=["legacy", "paper"], default=EARLY_STOP_MODE)
    ap.add_argument("--train-loop", choices=["legacy", "unified"], default=TRAIN_LOOP)
    ap.add_argument("--seed-policy", choices=["legacy", "strict"], default=SEED_POLICY)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--edge-weight-hp", choices=["per_variant", "match_t1"],
                    default=EDGE_WEIGHT_HP_MODE)
    ap.add_argument("--gt-weight-mode", choices=["global", "lofo", "own"],
                    default=GT_WEIGHT_MODE,
                    help="attention constants for T3_gt_weight (paper T2)")
    ap.add_argument("--ip-best-state", choices=["legacy", "fixed"], default=IP_BEST_STATE)
    ap.add_argument("--direction-hp", choices=["reuse", "retune"], default=REVERSED_HP_MODE)
    return ap.parse_args(argv)


def apply_args(a) -> None:
    """Copy parsed arguments into the module-level settings."""
    global PT_DIR, OUT_BASE, FEAT_CSV, FOLD_JSON, RUN_MODELS, RUN_METHODS
    global RUN_VARIANTS, EDGE_DIRECTIONS_TO_RUN, SEEDS, SEED, GPU_ID
    global N_BACKBONE_TRIALS, N_SS_TRIALS, OPTUNA_DB, TOP_FEATURES
    global LR_SOURCE, FIXED_LR, EARLY_STOP_MODE, TRAIN_LOOP, SEED_POLICY
    global DETERMINISTIC, EDGE_WEIGHT_HP_MODE, GT_WEIGHT_MODE, IP_BEST_STATE
    global REVERSED_HP_MODE, FORWARD_RESULT_DIR, DIRECTION_ROOT
    PT_DIR, FOLD_JSON = a.pt_dir, a.fold_json
    OUT_BASE = a.out_dir or a.pt_dir
    FEAT_CSV, TOP_FEATURES = a.feat_csv, (a.top_features or None)
    if TOP_FEATURES and not FEAT_CSV:
        raise SystemExit("--top-features needs --feat-csv")
    RUN_MODELS, RUN_METHODS, RUN_VARIANTS = a.models, a.methods, a.variants
    EDGE_DIRECTIONS_TO_RUN, SEEDS, GPU_ID = a.directions, a.seeds, a.gpu
    SEED = SEEDS[0]
    N_BACKBONE_TRIALS, N_SS_TRIALS, OPTUNA_DB = a.backbone_trials, a.ss_trials, a.optuna_ss
    LR_SOURCE, FIXED_LR = a.lr_source, a.fixed_lr
    EARLY_STOP_MODE, TRAIN_LOOP = a.early_stop, a.train_loop
    SEED_POLICY, DETERMINISTIC = a.seed_policy, a.deterministic
    EDGE_WEIGHT_HP_MODE, GT_WEIGHT_MODE = a.edge_weight_hp, a.gt_weight_mode
    IP_BEST_STATE, REVERSED_HP_MODE = a.ip_best_state, a.direction_hp
    FORWARD_RESULT_DIR = os.path.join(OUT_BASE, "EXP_RESULTS", "GNN_EXP")
    DIRECTION_ROOT = os.path.join(OUT_BASE, "EXP_RESULTS", "EDGE_DIRECTION")


def main(argv=None):
    apply_args(parse_args(argv))
    # ── Policy-г ЭХЛЭЭД тогтооно (бүх модуль эндээс уншина) ──
    exp_config.set_ip_best_state(IP_BEST_STATE)
    exp_config.set_optimizer_policy(lr_source=LR_SOURCE, fixed_lr=FIXED_LR)
    exp_config.set_early_stop_mode(EARLY_STOP_MODE)
    exp_config.set_train_loop(TRAIN_LOOP)
    exp_config.set_seed_policy(mode=SEED_POLICY, deterministic=DETERMINISTIC)
    exp_config.set_edge_weight_hp_mode(EDGE_WEIGHT_HP_MODE)

    # Тохиргооны зөрчлийг эхэнд барина
    for d in EDGE_DIRECTIONS_TO_RUN:
        if d not in EDGE_DIRECTIONS:
            raise ValueError(f"EDGE_DIRECTIONS_TO_RUN дотор буруу чиглэл: {d!r} "
                             f"(зөвшөөрөгдөх: {EDGE_DIRECTIONS})")
    if not SEEDS:
        raise ValueError("SEEDS хоосон байж болохгүй")
    if len(set(SEEDS)) != len(SEEDS):
        raise ValueError(f"SEEDS дотор давхардсан утга: {SEEDS}")
    if EDGE_WEIGHT_HP_MODE == "match_t1" and RUN_VARIANTS == ["T1_no_weight"]:
        print("[!] match_t1 горим боловч RUN_VARIANTS-д T2/T3 байхгүй — "
              "нөлөө үзүүлэхгүй.")

    device = torch.device(
        f"cuda:{GPU_ID}" if torch.cuda.is_available() else "cpu")

    print(f"{'='*64}")
    print(f"  Semi-supervised Cross-Project Experiment")
    print(f"  Device    : {device}")
    print(f"  Models    : {RUN_MODELS or GNN_MODELS}")
    print(f"  Methods   : {RUN_METHODS or ALL_METHODS}")
    print(f"  Variants  : {RUN_VARIANTS or list(VARIANTS.keys())}")
    print(f"  Directions: {EDGE_DIRECTIONS_TO_RUN}")
    print(f"  Seeds     : {SEEDS}")
    print(f"  T3 жин    : {GT_WEIGHT_MODE}")
    exp_config.print_config()
    if _policy_tags():
        print(f"  [!] Анхны тохиргооноос зөрсөн policy: {_policy_tags()}")
        print(f"      → үр дүн ТУСДАА хавтсанд бичигдэнэ, "
              f"хэвлэгдсэн үр дүн хөндөгдөхгүй.")
    print(f"{'='*64}")

    feat_names = None
    if TOP_FEATURES:
        feat_names = load_feat_names(FEAT_CSV, TOP_FEATURES)
        print(f"\nFeature : {len(feat_names)}  {feat_names[:3]} ...")
    folds = load_fold_design(FOLD_JSON)
    print(f"Fold    : {len(folds)}")

    # Бүх чиглэлийн attention/HP файл байгаа эсэхийг эхэнд нь шалгана
    _need_t3 = RUN_VARIANTS is None or "T3_gt_weight" in RUN_VARIANTS
    for direction in EDGE_DIRECTIONS_TO_RUN:
        rdir, adir = edge_direction_dirs(OUT_BASE, direction, GT_WEIGHT_MODE,
                                         policy_tags=_policy_tags())
        if GT_WEIGHT_MODE != "global" and _need_t3:
            load_gt_weights_by_fold(adir, sorted(folds), GT_WEIGHT_MODE)

    # ── Signal handler: Ctrl+C / SIGTERM → одоогийн туршилт дуусгаад зогсоно.
    _interrupted = [False]

    def _handle_exit(signum, frame):
        sig_name = {signal.SIGINT: "SIGINT (Ctrl+C)",
                    signal.SIGTERM: "SIGTERM (OS/тэжээл)"}.get(signum, str(signum))
        print(f"\n[!] {sig_name} хүлээн авлаа — одоогийн туршилт дуусгаад зогсоно.")
        print(f"    Дахин эхлүүлэхэд results_partial.csv-ээс үргэлжилнэ.")
        _interrupted[0] = True

    signal.signal(signal.SIGINT,  _handle_exit)
    signal.signal(signal.SIGTERM, _handle_exit)

    result_dirs = {}
    for direction in EDGE_DIRECTIONS_TO_RUN:
        if _interrupted[0]:
            break
        rdir, _ = run_direction(direction, folds, feat_names, device,
                                _interrupted)
        result_dirs[direction] = rdir

    compare_directions(result_dirs)

    if _interrupted[0]:
        print(f"\n  Дахин эхлүүлэх: python run_gnn.py (ижил аргументтай)")
        sys.exit(0)
    print(f"\nБүгд дууслаа.  {DIRECTION_ROOT}")

if __name__ == "__main__":
    main()
