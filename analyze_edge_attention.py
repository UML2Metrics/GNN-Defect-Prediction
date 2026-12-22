"""
analyze_edge_attention.py
=========================
GraphTransformer-ийн best HP-аар сургасан загварын
TransformerConv attention жингийг гаргаж, 4 төрлийн edge-ийн
дундаж importance-ийг тооцоолно.

ДҮРЭМ:
  - Одоо байгаа ямар нэг файлыг өөрчлөхгүй
  - run_experiment.py-ийн тохиргоо, логик давхардуулахгүй
  - Зөвхөн GraphTransformer / labeled_only / T1_no_weight

Гаралт (RESULT_DIR/edge_attention/):
  edge_attention_by_type.csv        ← 4 edge төрлийн дундаж attention
  edge_attention_raw_fold{k}.csv    ← fold бүрийн нарийн утга
  edge_attention_summary.txt        ← консол тайлан

Хэрэглээ:
  python analyze_edge_attention.py --pt-dir DATA/pt_data_type --fold-json DATA/fold_design_10fold.json
"""

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")

# ── Таны одоо байгаа модулиудыг ТЭГЖ ДУУДНА ────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.data_utils import (
    load_graphs, load_feat_names, load_fold_design,
    graph_to_data, VARIANTS,
)
from data.scaling import scale_split
from models.registry import build_model, GNN_MODELS
from methods.registry import run_baseline
from cv.inner_cv import run_inner_cv, get_hp


# ═══════════════════════════════════════════════════════════════
# ТОХИРГОО — run_experiment.py-тэй ижил замууд
# ═══════════════════════════════════════════════════════════════

# Set from the command line (see main): --pt-dir, --fold-json, --out-dir
PT_DIR     = None
FEAT_CSV   = None
FOLD_JSON  = None
RESULT_DIR = None   # <out-dir>/EXP_RESULTS/GNN_EXP (hp_best.json is read from here)

TOP_FEATURES      = None
SEED              = 42
GPU_ID            = 0

# Inner CV тохиргоо — run_experiment.py-тэй ижил
N_BACKBONE_TRIALS = 20
INNER_FOLDS_SKIP  = [1, 2]

# Зөвхөн энэ хослол
MODEL_NAME   = "GraphTransformer"
METHOD_NAME  = "labeled_only"
VARIANT      = "T1_no_weight"

# Edge төрлийн нэрс (data_utils.py-д rel_type_to_id-тэй нийцэж байгаа)
REL_ID_TO_NAME = {
    0: "Generalization",
    1: "Realization",
    2: "Association",
    3: "Dependency",
}

OUT_DIR = None     # RESULT_DIR/edge_attention


# ═══════════════════════════════════════════════════════════════
# ATTENTION ГАРГАХ — TransformerConv API-г ШУУД АШИГЛАНА
# ═══════════════════════════════════════════════════════════════

def get_attention_per_layer(model, data, device):
    """
    GraphTransformerModel-ийн бүх TransformerConv давхаргын
    attention жинг [E] вектор хэлбэрт гаргана.

    TransformerConv.forward(x, edge_index, edge_attr,
                            return_attention_weights=True)
    → (out_tensor, (edge_index, alpha[E, heads]))

    Кодын ямар нэг хэсгийг өөрчлөхгүй — загварын convs давхаргуудад
    шууд хандаж дуудна.

    Returns:
        layer_alphas : list[ np.ndarray[E] ]  — давхарга бүрийн head-дундаж
    """
    model.eval()

    x          = data.x.to(device)
    edge_index = data.edge_index.to(device)
    edge_attr  = data.edge_attr.to(device) if data.edge_attr is not None else None

    layer_alphas = []

    with torch.no_grad():
        # _body-д байгаа давхаргуудыг (сүүлийн биш) attention-тэй дуудна
        for i, conv in enumerate(model.convs):
            is_last = (i == len(model.convs) - 1)

            # return_attention_weights=True → (out, (ei, alpha))
            out_tuple = conv(
                x, edge_index,
                edge_attr=edge_attr,
                return_attention_weights=True,
            )
            # out_tuple нь tuple(tensor, tuple(edge_index, alpha))
            out, (_, alpha) = out_tuple   # alpha: [E, heads]

            # head-үүдийн абсолют дундаж → [E]
            attn = alpha.abs().mean(dim=-1).cpu().numpy()
            layer_alphas.append(attn)

            # Дараагийн давхаргын оролт бэлдэх (_body-той адил логик)
            if not is_last:
                x = F.dropout(F.elu(out), p=model.dropout, training=False)

    return layer_alphas


def aggregate_layers(layer_alphas: list, mode: str = "mean") -> np.ndarray:
    """
    Давхаргуудын [E] attention-уудыг нэгтгэнэ.
    mode: "mean" | "last" | "max"
    """
    stacked = np.stack(layer_alphas, axis=0)  # [L, E]
    if mode == "last":
        return stacked[-1]
    elif mode == "max":
        return stacked.max(axis=0)
    else:
        return stacked.mean(axis=0)


# ═══════════════════════════════════════════════════════════════
# FOLD ТУС БҮРТ СУРГАЖ ATTENTION ЦУГЛУУЛАХ
# ═══════════════════════════════════════════════════════════════

def collect_attention_all_folds(
    graphs, folds, backbone_hp, device
) -> pd.DataFrame:
    """
    Fold бүрт:
      1. train/test хуваана (outer_cv.py-тэй ижил логик)
      2. scale_split (scaling.py дуудна)
      3. run_baseline("labeled_only") → загвар сурна
      4. test graph бүр дээр attention гаргана
      5. edge_type-аар бүлэглэж хадгална

    Returns: нарийн утгын DataFrame
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    all_records = []

    hp = backbone_hp.get(MODEL_NAME, {}).get(VARIANT) or {}
    print(f"\n[Best HP] {MODEL_NAME}: {hp}")

    fold_ids = sorted(folds.keys())

    for fold_id in fold_ids:
        # ── outer_cv.py-тэй ЯГГГ ИЖИЛ хуваалт ──────────────
        test_fams  = set(folds[fold_id]["families"])
        train_fams = {
            fam
            for fi, fv in folds.items()
            if fi != fold_id
            for fam in fv["families"]
        }
        test_g  = [g for g in graphs if g["family"] in test_fams]
        train_g = [g for g in graphs if g["family"] in train_fams]

        if not test_g or not train_g:
            print(f"  FOLD {fold_id} [SKIP]")
            continue

        # ── scale_split — outer_cv.py-тэй ижил ──────────────
        train_g, test_g = scale_split(train_g, test_g)

        print(f"\n  FOLD {fold_id}  train={len(train_g)}  test={len(test_g)}")
        print(f"  Test families: {sorted(test_fams)}")

        # ── Загвар үүсгэж сурга ──────────────────────────────
        in_dim = train_g[0]["x"].shape[1]
        model  = build_model(MODEL_NAME, in_dim, hp, device, VARIANT)

        # run_baseline нь labeled_only сургалтыг явуулна — outer_cv.py дахь логик
        run_baseline(
            METHOD_NAME, model,
            train_g, test_g,
            VARIANT, device, fold_id, SEED,
        )
        model.eval()

        # ── Test graph бүр дээр attention гаргах ─────────────
        fold_records = []

        for g in test_g:
            g_name = g["name"]
            data   = graph_to_data(g, device, VARIANT)
            E      = data.edge_index.shape[1]

            if E == 0:
                continue

            try:
                layer_alphas = get_attention_per_layer(model, data, device)
            except Exception as e:
                print(f"    [WARN] {g_name}: attention алдаа — {e}")
                continue

            # Бүх давхаргын дундаж [E]
            attn_agg = aggregate_layers(layer_alphas, mode="mean")

            # Давхарга бүрийн attention хадгалах (нэмэлт мэдээлэл)
            layer_cols = {
                f"layer{li}_attn": layer_alphas[li]
                for li in range(len(layer_alphas))
            }

            et = g["edge_type"].numpy()  # [E]
            ei = g["edge_index"].numpy() # [2, E]

            for eid in range(E):
                rec = {
                    "fold"        : fold_id,
                    "graph"       : g_name,
                    "edge_id"     : eid,
                    "src_idx"     : int(ei[0, eid]),
                    "dst_idx"     : int(ei[1, eid]),
                    "rel_type_id" : int(et[eid]),
                    "rel_type"    : REL_ID_TO_NAME.get(int(et[eid]), f"type_{et[eid]}"),
                    "attn_mean"   : float(attn_agg[eid]),
                    **{k: float(v[eid]) for k, v in layer_cols.items()},
                }
                fold_records.append(rec)

        # Fold-ийн нарийн CSV хадгалах
        if fold_records:
            fold_df = pd.DataFrame(fold_records)
            fold_path = os.path.join(OUT_DIR, f"edge_attention_raw_fold{fold_id}.csv")
            fold_df.to_csv(fold_path, index=False)
            print(f"    → {fold_path}  ({len(fold_records)} edges)")
            all_records.extend(fold_records)

        # GPU санах ой цэвэрлэх
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return pd.DataFrame(all_records)

# ═══════════════════════════════════════════════════════════════
# НЭГТГЭЛ: 4 EDGE ТӨРЛИЙН ДУНДАЖ ATTENTION
# ═══════════════════════════════════════════════════════════════

def analyze_by_edge_type(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fold × graph дундажлаж edge_type тус бүрийн
    attention статистик гаргана.
    """
    # Fold бүрт edge_type-аар дундаж авна (fold-ийн хэлбэлзэл хадгалагдана)
    fold_type_mean = (
        df.groupby(["fold", "rel_type_id", "rel_type"])["attn_mean"]
          .mean()
          .reset_index()
          .rename(columns={"attn_mean": "fold_mean_attn"})
    )

    # Fold дундаж → нэгтгэл
    summary = (
        fold_type_mean
        .groupby(["rel_type_id", "rel_type"])["fold_mean_attn"]
        .agg(
            mean_attention = "mean",
            std_attention  = "std",
            min_attention  = "min",
            max_attention  = "max",
            n_folds        = "count",
        )
        .reset_index()
        .sort_values("mean_attention", ascending=False)
        .reset_index(drop=True)
    )

    # Нормчилсон rank нэмнэ (хамгийн их нөлөөтэй → 1.0)
    max_attn = summary["mean_attention"].max()
    summary["relative_importance"] = (summary["mean_attention"] / max_attn).round(4)

    return summary


def print_summary(summary: pd.DataFrame, layer_info: dict) -> str:
    """Консол тайлан үүсгэж хэвлэнэ."""
    lines = []
    lines.append("=" * 65)
    lines.append("  GraphTransformer — Edge Type-ийн Attention Importance")
    lines.append(f"  Variant : {VARIANT}")
    lines.append(f"  Method  : {METHOD_NAME}")
    lines.append("=" * 65)
    lines.append(
        f"  {'Edge Type':<18} {'Avg Attention':>14} {'Std':>8} "
        f"{'Relative':>10}  {'Folds':>6}"
    )
    lines.append("  " + "─" * 60)

    for _, row in summary.iterrows():
        lines.append(
            f"  {row['rel_type']:<18} "
            f"{row['mean_attention']:>14.6f} "
            f"{row['std_attention']:>8.6f} "
            f"{row['relative_importance']:>10.4f}  "
            f"{int(row['n_folds']):>6}"
        )

    lines.append("")
    lines.append("  ► Хамгийн их нөлөөтэй edge type: "
                 f"{summary.iloc[0]['rel_type']}  "
                 f"(attention={summary.iloc[0]['mean_attention']:.6f})")
    lines.append("  ► Хамгийн бага нөлөөтэй edge type: "
                 f"{summary.iloc[-1]['rel_type']}  "
                 f"(attention={summary.iloc[-1]['mean_attention']:.6f})")

    lines.append("")
    lines.append("  Давхарга тус бүрийн дундаж attention:")
    for li, attn in layer_info.items():
        lines.append(f"    Layer {li}: {attn:.6f}")

    lines.append("=" * 65)

    text = "\n".join(lines)
    print(text)
    return text


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main(argv=None):
    import argparse
    global PT_DIR, FOLD_JSON, RESULT_DIR, OUT_DIR, GPU_ID
    ap = argparse.ArgumentParser(
        description="Mean TransformerConv attention per relation type "
                    "(GraphTransformer, Labeled-Only, T1). Produces the "
                    "constants used by the attention-weighted variant.")
    ap.add_argument("--pt-dir", required=True)
    ap.add_argument("--fold-json", required=True)
    ap.add_argument("--out-dir", default=None,
                    help="results root (default: --pt-dir), same as run_gnn.py")
    ap.add_argument("--gpu", type=int, default=GPU_ID)
    a = ap.parse_args(argv)
    PT_DIR, FOLD_JSON, GPU_ID = a.pt_dir, a.fold_json, a.gpu
    RESULT_DIR = os.path.join(a.out_dir or a.pt_dir, "EXP_RESULTS", "GNN_EXP")
    OUT_DIR = os.path.join(RESULT_DIR, "edge_attention")
    os.makedirs(OUT_DIR, exist_ok=True)

    device = torch.device(
        f"cuda:{GPU_ID}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print(f"{'='*60}")
    print(f"  Edge Attention Analysis")
    print(f"  Model  : {MODEL_NAME}")
    print(f"  Method : {METHOD_NAME}")
    print(f"  Variant: {VARIANT}")
    print(f"  Device : {device}")
    print(f"{'='*60}")

    # ── 1. Өгөгдөл ачаалах ──────────────────────────────────
    feat_names = load_feat_names(FEAT_CSV, TOP_FEATURES) if TOP_FEATURES else None
    folds      = load_fold_design(FOLD_JSON)
    graphs     = load_graphs(PT_DIR, feat_names)
    if feat_names:
        print(f"Feature: {len(feat_names)}, Graph: {len(graphs)}, Fold: {len(folds)}")
    else:
        print(f"Feature: all, Graph: {len(graphs)}, Fold: {len(folds)}")
    # ── 2. Best HP авах / хайх ──────────────────────────────
    # hp_best.json байвал шууд ачаална, байхгүй бол inner CV явуулна
    hp_cache = os.path.join(RESULT_DIR, "hp_best.json")

    if os.path.exists(hp_cache):
        print(f"\n[HP] Cache-с ачааллаж байна: {hp_cache}")
        with open(hp_cache, encoding="utf-8") as f:
            cached = json.load(f)
        backbone_hp = cached.get("backbone", {})
    else:
        print(f"\n[HP] hp_best.json олдсонгүй — Inner CV явуулж байна ...")
        search_fams = {
            fam
            for fi, fv in folds.items()
            if fi not in INNER_FOLDS_SKIP
            for fam in fv["families"]
        }
        search_graphs = [g for g in graphs if g["family"] in search_fams]
        backbone_hp, _ = run_inner_cv(
            model_names       = [MODEL_NAME],
            method_names      = [],          # labeled_only нь SS биш
            search_graphs     = search_graphs,
            device            = device,
            variant_names     = [VARIANT],
            n_backbone_trials = N_BACKBONE_TRIALS,
            n_ss_trials       = 0,
            seed              = SEED,
            hp_cache_path     = hp_cache,
        )

    best_hp = backbone_hp.get(MODEL_NAME, {}).get(VARIANT) or {}
    print(f"\n[Best HP] {MODEL_NAME} / {VARIANT}: {best_hp}")

    # ── 3. Fold бүрт сургаж attention цуглуул ───────────────
    df = collect_attention_all_folds(graphs, folds, backbone_hp, device)

    if df.empty:
        print("[ERR] Attention өгөгдөл цуглуулж чадсангүй.")
        return

    # ── 4. Edge type-аар нэгтгэл ────────────────────────────
    summary = analyze_by_edge_type(df)

    # Давхарга тус бүрийн дундаж (нэгтгэсэн)
    layer_cols = [c for c in df.columns if c.startswith("layer") and c.endswith("_attn")]
    layer_info = {
        int(c.replace("layer", "").replace("_attn", "")): float(df[c].mean())
        for c in sorted(layer_cols)
    }

    # ── 5. Хэвлэж хадгалах ──────────────────────────────────
    report_text = print_summary(summary, layer_info)

    # CSV хадгалах
    type_csv = os.path.join(OUT_DIR, "edge_attention_by_type.csv")
    summary.to_csv(type_csv, index=False)
    print(f"\n[Saved] {type_csv}")

    # Тайлан текст хадгалах
    summary_txt = os.path.join(OUT_DIR, "edge_attention_summary.txt")
    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"[Saved] {summary_txt}")

    print(f"\nБүгд дууслаа.  {OUT_DIR}")


if __name__ == "__main__":
    main()