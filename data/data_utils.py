"""
data/data_utils.py
==================
Graph өгөгдөл ачаалах, fold design, edge weight variant бэлтгэх,
метрик тооцоолох туслах функцүүд.

Edge weight variants:
  T1_no_weight   : edge weight байхгүй (baseline)      → edge_attr [E, 4]
  T2_attr_weight : compute_weight логикоор тооцоолсон жин ашиглана → edge_attr [E, 5]
  T3_gt_weight   : GT attention дундаж жин ашиглана     → edge_attr [E, 5]

Засварууд:
  - EDGE_TYPE_ID_TO_REL тогтмол хасагдсан (PT файлд d.rel_type_to_id байгаа тул)
  - _build_edge_attrs T2: edge_weight PT-с шууд авахын оронд
    edge_count + d.rel_type_to_id + WEIGHT_CONFIG-оор дахин тооцооло
  - T2 normalize хасагдсан (compute_weight [0,1] мужид байдаг тул)
  - build_lp_weight_matrix: T2/T3-д шууд ew_extra жинг ашиглана,
    LP_REL_WEIGHTS × (1 + ew_norm) гэсэн буруу логик засагдсан
"""

import os
import re
import glob
import json
import warnings
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score,
    precision_score, roc_auc_score, matthews_corrcoef,
)
from torch_geometric.data import Data

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# ТОГТМОЛУУД
# ─────────────────────────────────────────────────────────────
# [ЗАСВАР 3] "F1" → "F1_binary" болгов.
# Өмнөх код: METRIC_COLS = ["AUC", "F1", ...] гэтэл evaluate() нь
# "F1_binary" key буцаадаг байсан тул CSV-д F1 багана хоосон (NaN)
# бичигдэж, resume болон дүн нэгтгэх үед утга алдагддаг байсан.
METRIC_COLS = ["AUC", "F1_binary", "F1_macro", "Recall", "Precision", "Accuracy", "MCC"]

# Edge type id → GT attention дундаж жин
# 0=Generalization, 1=Realization, 2=Association, 3=Dependency
GT_WEIGHTS_BY_ID: dict[int, float] = {
    0: 0.182116,
    1: 0.231747,
    2: 0.213167,
    3: 0.098219,
}

# T2 compute_weight-д ашиглах rel_type → (min_w, max_w)
WEIGHT_CONFIG: dict[str, tuple[float, float]] = {
    "Generalization": (0.67, 0.67),
    "Realization":    (1.0, 1.0),
    "Association":    (0.85, 0.95),
    "Dependency":     (0.1, 0.25),
}

# LP матрицад ашиглах rel_type жин (T1-д бүгд 1)
LP_REL_WEIGHTS: dict[int, float] = {
    0: 1,   # Generalization
    1: 1,   # Realization
    2: 1,   # Association
    3: 1,   # Dependency
}

VARIANTS = {
    "T1_no_weight"   : "edge weight байхгүй (baseline)",
    "T2_attr_weight" : "compute_weight логикоор тооцоолсон жин ашиглана",
    "T3_gt_weight"   : "GT attention дундаж жин ашиглана",
}

# ─────────────────────────────────────────────────────────────
# FAMILY / FOLD
# ─────────────────────────────────────────────────────────────

def get_family(name: str) -> str:
    """
    PT файлын нэрнээс family нэрийг гаргана.
    Жишээ: "Eclipse_3.1" → "Eclipse",  "log4j-1.2" → "log4j"
    """
    name = re.sub(r"\.pt$", "", name)
    return re.split(r"[-_]\d", name)[0]

def load_fold_design(json_path: str) -> dict[int, dict]:
    """
    fold_design JSON → {fold_id(int): fold_info(dict)}
    fold_info дотор "families" жагсаалт байна.
    """
    with open(json_path, encoding="utf-8") as f:
        raw = json.load(f)
    folds_raw = raw.get("folds", raw)
    return {int(k): v for k, v in folds_raw.items()}


def get_fold_split(graphs: list[dict], fold_design: dict[int, dict]) -> dict[int, dict]:
    """
    Fold тус бүрийн test/train graph нэрсийн split.
    Returns: {fold_id: {"test": [...], "train": [...]}}
    """
    all_names = [g["name"] for g in graphs]
    splits: dict[int, dict] = {}
    for fid, fold_info in fold_design.items():
        families   = fold_info.get("families", [])
        test_names = [n for n in all_names if get_family(n) in families]
        train_names = [n for n in all_names if n not in test_names]
        splits[fid] = {"test": test_names, "train": train_names}
    return splits


def split_val(train_graphs: list[dict], val_ratio: float = 0.15,
              seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Train graph-аас family-д тулгуурлан validation set ялгана."""
    import random as _r
    rng   = _r.Random(seed)
    # sorted(): set-ийн дараалал PYTHONHASHSEED-ээс хамаардаг тул эрэмбэлж
    # байж холино. Ингэснээр ижил seed ижил төслүүдийг сонгоно.
    fams  = sorted({g["family"] for g in train_graphs})
    rng.shuffle(fams)
    total  = sum(g["labeled_mask"].sum().item() for g in train_graphs)
    target = total * val_ratio
    val_fams, cnt = set(), 0
    for f in fams:
        fn = sum(g["labeled_mask"].sum().item()
                 for g in train_graphs if g["family"] == f)
        if cnt < target:
            val_fams.add(f)
            cnt += fn
    tr  = [g for g in train_graphs if g["family"] not in val_fams]
    val = [g for g in train_graphs if g["family"] in val_fams]
    return tr, val


# ─────────────────────────────────────────────────────────────
# FEATURE
# ─────────────────────────────────────────────────────────────

def load_feat_names(feat_csv: str, top_n: int = 30) -> list[str]:
    """feature_list.csv-с эхний top_n feature нэрийг буцаана."""
    if not top_n:
        return None
    df = pd.read_csv(feat_csv)
    return df["feature"].tolist()[:top_n]


# ─────────────────────────────────────────────────────────────
# GRAPH АЧААЛАХ (T1 / T2 / T3 variants)
# ─────────────────────────────────────────────────────────────

def _build_edge_attrs(
    d,
    ei: torch.Tensor,
    et: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    PT data объектоос T1/T2/T3 edge_attr tensor-уудыг бэлдэнэ.

    Returns:
        ea_t1 : [E, 4]  one-hot
        ea_t2 : [E, 5]  one-hot + compute_weight жин
        ea_t3 : [E, 5]  one-hot + GT attention жин
    """
    # one-hot baseline
    one_hot: torch.Tensor = (
        d.edge_attr.float()
        if hasattr(d, "edge_attr") and d.edge_attr is not None
        else F.one_hot(et, num_classes=4).float()
    )

    # ── T2: compute_weight логикоор тооцооло ──────────────────
    # edge_count PT файлд заавал байна (prepareDataLast-д хадгалсан)
    counts = d.edge_count.float()
    E = ei.size(1)
    ew_t2 = torch.zeros(E, dtype=torch.float)

    # d.rel_type_to_id PT файлд хадгалагдсан → урвуу map үүсгэнэ
    # lowercase давхардлыг хасч зөвхөн PascalCase нэрийг авна
    id_to_rel = {
        v: k
        for k, v in d.rel_type_to_id.items()
        if isinstance(k, str) and k[0].isupper()
    }

    for type_id, rel_name in id_to_rel.items():
        min_w, max_w = WEIGHT_CONFIG.get(rel_name, (0.4, 0.8))
        mask = et == type_id
        if not mask.any():
            continue

        if min_w == max_w:
            ew_t2[mask] = min_w
            continue

        rel_counts = counts[mask]
        max_cnt    = rel_counts.max().item()

        if max_cnt <= 1:
            ew_t2[mask] = min_w
        else:
            log_max = np.log1p(max_cnt)
            log_cnt = torch.log1p(rel_counts)
            ew_t2[mask] = min_w + (max_w - min_w) * (log_cnt / log_max)

    ew_t2 = ew_t2.clamp(0.0, 1.0).unsqueeze(1)  # [E, 1], [0,1] мужид байгаа тул normalize хэрэггүй

    # ── T3: GT attention дундаж жин ───────────────────────────
    gt_w = torch.tensor(
        [GT_WEIGHTS_BY_ID.get(int(t), 0.25) for t in et],
        dtype=torch.float,
    ).unsqueeze(1)

    ea_t1 = one_hot
    ea_t2 = torch.cat([one_hot, ew_t2], dim=1)
    ea_t3 = torch.cat([one_hot, gt_w],  dim=1)

    return ea_t1, ea_t2, ea_t3, ew_t2.squeeze(1), gt_w.squeeze(1)


# ─────────────────────────────────────────────────────────────
# ИРМЭГИЙН ЧИГЛЭЛ
# ─────────────────────────────────────────────────────────────
#   forward  (fwd)  : A -> B, 4 харилцааны төрөл (анхны)
#   reversed (rev)  : B -> A, 4 харилцааны төрөл
#   bi       (bi)   : A <-> B, 8 төрөл. 0-3 анхны, 4-7 урвуу (t + 4).
#                     Загвар "би X-г ашиглана" ба "X намайг ашиглана"
#                     хоёрыг ялгана (RGCN-ийн inverse relation).
#                     АНХААР: харилцааны төрөл 4 → 8 болох тул RGCN-ийн
#                     жингийн матрицын тоо хоёр дахин нэмэгдэнэ
#                     (параметрийн тоо өсөх confound). Параметр тэнцүү
#                     цэвэр тест нь forward vs reversed.
#   none     (none) : ирмэг огт байхгүй (edge_index [2,0]). Message
#                     passing бүрэн унтарна. Бүх conv нь root transform
#                     хадгалдаг тул загвар зөвхөн node-ийн өөрийн
#                     feature-аар ангилна (MLP-тэй тэнцүү).
#                     → "структур юу ч нэмэхгүй" гэсэн нэхэмжлэлийн
#                     цорын ганц зөв хяналт (шүүмж B2).
#                     num_rel ба edge_dim нь forward-тай ижил (4 / 4-5)
#                     тул HP-г чиглэлүүдийн хооронд хуулж болно.
EDGE_DIRECTIONS = ("forward", "reversed", "bi", "none")
DIRECTION_TAGS  = {"forward": "fwd", "reversed": "rev",
                   "bi": "bi", "none": "none"}
BASE_NUM_REL    = 4

# Сүүлд ачаалсан графын харилцааны төрлийн тоо. build_model() үүнийг
# ашиглаж RGCN-ийн num_relations, edge_attr-ийн хэмжээг тогтооно.
# load_graphs() дуудах бүрт шинэчлэгдэнэ.
_CURRENT_NUM_REL = BASE_NUM_REL


def get_num_rel() -> int:
    return _CURRENT_NUM_REL


def set_edge_direction(edge_direction: str) -> None:
    """Загвар үүсгэхээс өмнө чиглэлийн төрлийн тоог тогтооно."""
    global _CURRENT_NUM_REL
    if edge_direction not in EDGE_DIRECTIONS:
        raise ValueError(f"edge_direction буруу: {edge_direction!r} "
                         f"(зөвшөөрөгдөх: {EDGE_DIRECTIONS})")
    # "none"-д ирмэг байхгүй ч num_rel-ийг 4 хэвээр үлдээнэ: загварын
    # жингийн хэлбэр forward-тай ижил байж HP хуулах боломжтой болно.
    _CURRENT_NUM_REL = BASE_NUM_REL * (2 if edge_direction == "bi" else 1)


def edge_direction_dirs(pt_dir: str, edge_direction: str,
                        gt_mode: str = "global",
                        policy_tags: "tuple[str, ...]" = ()) -> tuple[str, str]:
    """
    Чиглэл бүрийн хавтас: (result_dir, attn_dir).

      forward + global + default policy
                       : EXP_RESULTS/GNN_EXP                 (анхны туршилт)
      бусад            : EXP_RESULTS/EDGE_DIRECTION/<tag>/gt_<mode>[__policy]
      attention        : forward → EXP_RESULTS/GNN_EXP/edge_attention
                         бусад   → EXP_RESULTS/EDGE_DIRECTION/<tag>/edge_attention

    policy_tags : анхны тохиргооноос зөрсөн policy-ийн шошгууд
                  (ж: ("lrtuned",) эсвэл ("strict","hpt1")). Хоосон бол
                  хавтасны нэр хуучинтай ЯГ ижил → resume эвдэрэхгүй.
                  Хоосон биш бол тусдаа хавтас → хуучин үр дүн хөндөгдөхгүй.
    """
    if edge_direction not in EDGE_DIRECTIONS:
        raise ValueError(f"edge_direction буруу: {edge_direction!r} "
                         f"(зөвшөөрөгдөх: {EDGE_DIRECTIONS})")
    root   = os.path.join(pt_dir, "EXP_RESULTS")
    suffix = ("__" + "_".join(policy_tags)) if policy_tags else ""

    if edge_direction == "forward":
        attn = os.path.join(root, "GNN_EXP", "edge_attention")
        if gt_mode == "global" and not suffix:
            return os.path.join(root, "GNN_EXP"), attn
        if gt_mode == "global":
            # forward + default gt, гэхдээ policy зөрсөн → тусдаа хавтас
            return os.path.join(root, "EDGE_DIRECTION", "fwd",
                                f"gt_global{suffix}"), attn
    else:
        attn = os.path.join(root, "EDGE_DIRECTION",
                            DIRECTION_TAGS[edge_direction], "edge_attention")
    res = os.path.join(root, "EDGE_DIRECTION",
                       DIRECTION_TAGS[edge_direction], f"gt_{gt_mode}{suffix}")
    return res, attn


def _to_no_edge(ei, et, ea_t1, ea_t2, ea_t3, attr_w, gt_w):
    """
    Ирмэггүй хувилбар. Бүх tensor-ийн ХЭЛБЭРИЙГ хадгална (зөвхөн E=0),
    ингэснээр TransformerConv-ийн edge_dim, RGCN-ийн num_relations
    forward-тай яг ижил байж HP-г хуулж болно.
    """
    z = lambda w: torch.zeros((0, w), dtype=torch.float)   # noqa: E731
    return (torch.zeros((2, 0), dtype=torch.long),
            torch.zeros((0,), dtype=torch.long),
            z(ea_t1.size(1)), z(ea_t2.size(1)), z(ea_t3.size(1)),
            torch.zeros((0,), dtype=torch.float),
            torch.zeros((0,), dtype=torch.float))


def _to_bidirectional(ei, et, ea_t2_w, gt_w):
    """Анхны ирмэг + урвуу ирмэг (төрөл t+4). Жин хоёр чиглэлд ижил."""
    ei_b = torch.cat([ei, ei.flip(0)], dim=1).contiguous()
    et_b = torch.cat([et, et + BASE_NUM_REL])
    one  = F.one_hot(et_b.clamp(0, 2 * BASE_NUM_REL - 1),
                     num_classes=2 * BASE_NUM_REL).float()
    aw   = torch.cat([ea_t2_w, ea_t2_w])
    gw   = torch.cat([gt_w, gt_w])
    return (ei_b, et_b, one,
            torch.cat([one, aw.unsqueeze(1)], dim=1),
            torch.cat([one, gw.unsqueeze(1)], dim=1),
            aw, gw)


def load_graphs(
    pt_dir: str,
    feat_names: Optional[list[str]] = None,
    edge_direction: str = "forward",
) -> list[dict]:
    """
    PT файлуудыг уншиж graph dict жагсаалт буцаана.
    Graph dict бүр T1/T2/T3 edge_attr-г агуулна.

    edge_direction:
      "forward"  : PT файлд хадгалсан чиглэл (src → dest), анхны туршилт
      "reversed" : ирмэг бүрийн чиглэлийг эргүүлнэ (dest → src).
                   Зөвхөн edge_index-ийн хоёр мөрийг сольдог. edge_type,
                   edge_count, edge_attr (T1/T2/T3) ирмэгийн дарааллаар
                   зэрэгцсэн тул өөрчлөгдөхгүй. Ингэснээр GNN message
                   passing, LP, iterative_pseudo-н хөршийн boost бүгд
                   эсрэг чиглэлд ажиллана.
      "bi"       : анхны ирмэг дээр урвуу ирмэгийг нэмнэ (E → 2E).
                   Урвуу ирмэгийн төрөл t+4, тиймээс 8 төрөл:
                   T1 edge_attr [2E, 8], T2/T3 [2E, 9], RGCN num_rel=8.
                   T2/T3 жин урвуу ирмэгт анхныхтайгаа ижил.

    АНХААР: энэ функц get_num_rel()-ийг шинэчилнэ (build_model-д хэрэгтэй).

    Keys:
      name, family, x, y, edge_index, edge_type,
      edge_attr_t1, edge_attr_t2, edge_attr_t3,
      gt_weight [E], attr_weight [E],
      labeled_mask, unlabeled_mask, n_nodes
    """
    files = sorted(glob.glob(os.path.join(pt_dir, "**", "*.pt"), recursive=True))
    if not files:
        files = sorted(glob.glob(os.path.join(pt_dir, "*.pt")))

    set_edge_direction(edge_direction)
    # Үр дүнгийн хавтас pt_dir дотор байдаг тул тэндх .pt-г алгасна
    files = [f for f in files
             if "EXP_RESULTS" not in os.path.relpath(f, pt_dir).split(os.sep)]

    graphs: list[dict] = []
    print(f"[load] {len(files)} .pt файл олдлоо  (edge_direction={edge_direction})")

    for fpath in files:
        name   = os.path.splitext(os.path.basename(fpath))[0]
        family = get_family(name)
        try:
            d = torch.load(fpath, weights_only=False, map_location="cpu")
        except Exception as e:
            print(f"  [SKIP] {name}: {e}")
            continue

        # ── Feature сонгох ─────────────────────────────────
        x = d.x
        if feat_names and hasattr(d, "feature_names"):
            all_feats = list(d.feature_names)
            idx = [all_feats.index(f) for f in feat_names if f in all_feats]
            if idx:
                x = x[:, idx]
            else:
                print(f"  [WARN] {name}: feat_names тохирохгүй → бүтэн x [{x.shape[1]}] авна")

        y = d.y
        n = d.num_nodes

        # ── Edge ───────────────────────────────────────────
        ei = (d.edge_index if d.edge_index is not None
              else torch.zeros((2, 0), dtype=torch.long))

        et = (d.edge_type.clone().long()
              if hasattr(d, "edge_type") and d.edge_type is not None
              else torch.zeros(ei.size(1), dtype=torch.long))
        et[et < 0] = 2

        ea_t1, ea_t2, ea_t3, attr_w, gt_w = _build_edge_attrs(d, ei, et)

        if edge_direction == "reversed":
            # [src, dst] → [dst, src]; ирмэгийн дараалал хэвээр
            ei = ei.flip(0).contiguous()
        elif edge_direction == "bi":
            ei, et, ea_t1, ea_t2, ea_t3, attr_w, gt_w = \
                _to_bidirectional(ei, et, attr_w, gt_w)
        elif edge_direction == "none":
            ei, et, ea_t1, ea_t2, ea_t3, attr_w, gt_w = \
                _to_no_edge(ei, et, ea_t1, ea_t2, ea_t3, attr_w, gt_w)

        graphs.append({
            "name"          : name,
            "family"        : family,
            "x"             : x,
            "y"             : y,
            "edge_index"    : ei,
            "edge_type"     : et,
            "edge_attr_t1"  : ea_t1,
            "edge_attr_t2"  : ea_t2,
            "edge_attr_t3"  : ea_t3,
            "attr_weight"   : attr_w,   # [E] T2 LP-д
            "gt_weight"     : gt_w,     # [E] T3 LP-д
            "labeled_mask"  : (y != -1),
            "unlabeled_mask": (y == -1),
            "n_nodes"       : n,
            "edge_direction": edge_direction,
        })

    print(f"[load] {len(graphs)} граф амжилттай ачааллав")
    return graphs


# ─────────────────────────────────────────────────────────────
# VARIANT → Data object
# ─────────────────────────────────────────────────────────────

VARIANT_EDGE_KEYS = {
    "T1_no_weight"  : "edge_attr_t1",
    "T2_attr_weight": "edge_attr_t2",
    "T3_gt_weight"  : "edge_attr_t3",
}


# ─────────────────────────────────────────────────────────────
# T3: FOLD ТУС БҮРИЙН GT ATTENTION ЖИН
# ─────────────────────────────────────────────────────────────
# GT_WEIGHTS_BY_ID нь 10 fold-ын attention-ыг бүгдийг нь дунджилсан
# глобал утга. Fold k-д хэрэглэхэд fold k-ийн тест төслүүдийн attention
# орсон байдаг (circularity). Доорх функцүүд fold бүрийн жинг
# analyze_edge_attention.py-н edge_attention_raw_fold{k}.csv-ээс гаргана.
#
# GT_WEIGHT_MODES:
#   "global" : хуучин тогтмол GT_WEIGHTS_BY_ID (бүх fold-д ижил)
#   "lofo"   : fold k-д бусад fold-уудын fold-дунджийн дундаж
#              (leave-one-fold-out, fold k-ийн тест төслүүд орохгүй)
#   "own"    : fold k-д зөвхөн fold k-ийн attention
#              (fold k-ийн тест төслүүд дээр хэмжсэн, circularity хамгийн их)

GT_WEIGHT_MODES = ("global", "lofo", "own")


def compute_fold_type_attention(attn_dir: str) -> pd.DataFrame:
    """
    edge_attention_raw_fold{k}.csv → fold × rel_type_id дундаж attention.
    analyze_by_edge_type()-тэй ижил: fold дотор edge-үүдийн дундаж.
    Үр дүнг attn_dir/gt_attention_by_fold.csv-д cache хийнэ.
    """
    cache = os.path.join(attn_dir, "gt_attention_by_fold.csv")
    files = sorted(glob.glob(os.path.join(attn_dir, "edge_attention_raw_fold*.csv")))
    if not files:
        raise FileNotFoundError(
            f"{attn_dir} дотор edge_attention_raw_fold*.csv олдсонгүй. "
            f"analyze_edge_attention.py-г эхлээд ажиллуулна уу.")

    if os.path.exists(cache) and \
            os.path.getmtime(cache) >= max(os.path.getmtime(f) for f in files):
        return pd.read_csv(cache)

    parts = []
    for f in files:
        df = pd.read_csv(f, usecols=["fold", "rel_type_id", "attn_mean"])
        parts.append(df.groupby(["fold", "rel_type_id"])["attn_mean"]
                       .mean().reset_index())
    out = (pd.concat(parts, ignore_index=True)
             .rename(columns={"attn_mean": "fold_mean_attn"}))
    out.to_csv(cache, index=False)
    return out


def load_gt_weights_by_fold(
    attn_dir: str,
    fold_ids: list[int],
    mode: str = "lofo",
) -> Optional[dict[int, dict[int, float]]]:
    """
    Returns: {fold_id: {rel_type_id: weight}}, mode="global" бол None.
    """
    if mode not in GT_WEIGHT_MODES:
        raise ValueError(f"GT_WEIGHT_MODE буруу: {mode!r} ({GT_WEIGHT_MODES})")
    if mode == "global":
        return None

    ft = compute_fold_type_attention(attn_dir)
    avail = set(int(f) for f in ft["fold"].unique())
    missing = [f for f in fold_ids if f not in avail]
    if mode == "own" and missing:
        raise ValueError(f"'own' горимд attention байхгүй fold: {missing}")

    result: dict[int, dict[int, float]] = {}
    for k in fold_ids:
        sub = ft[ft["fold"] == k] if mode == "own" else ft[ft["fold"] != k]
        if sub.empty:
            raise ValueError(f"fold {k}: жин тооцох attention өгөгдөл алга")
        w = sub.groupby("rel_type_id")["fold_mean_attn"].mean()
        result[k] = {int(t): float(v) for t, v in w.items()}
    return result


def apply_gt_weights(graphs: list[dict],
                     weights: dict[int, float]) -> list[dict]:
    """
    T3 edge_attr ба gt_weight-г өгсөн жингээр дахин үүсгэнэ.
    Эх dict-г өөрчлөхгүй, шинэ жагсаалт буцаана.
    """
    n_t = max([get_num_rel() - 1] + list(weights.keys())) + 1
    lut = torch.full((n_t,), 0.25, dtype=torch.float)
    for t in range(n_t):                       # урвуу төрөл байхгүй бол анхныхаа жин
        if t % BASE_NUM_REL in weights:
            lut[t] = float(weights[t % BASE_NUM_REL])
    for t, v in weights.items():
        lut[int(t)] = float(v)

    out = []
    for g in graphs:
        g2 = dict(g)
        et = g["edge_type"].long().clamp(0, n_t - 1)
        gt_w = lut[et]
        g2["gt_weight"]    = gt_w
        g2["edge_attr_t3"] = torch.cat([g["edge_attr_t1"], gt_w.unsqueeze(1)], dim=1)
        out.append(g2)
    return out


def graph_to_data(g: dict, device: torch.device,
                  variant: str = "T1_no_weight") -> Data:
    """
    Graph dict → PyG Data object, device руу шилжүүлнэ.
    variant-аар зөв edge_attr сонгоно.

    [ЗАСВАР 5] pin_memory-г зөвхөн том tensor-д (x, edge_index, edge_attr)
    хэрэглэнэ. Өмнөх код: tensor бүрт (y, edge_type зэрэг жижиг tensor-д ч)
    pin_memory() дуудаж CPU overhead нэмдэг байсан.
    Дүрэм: элемент тоо > PIN_THRESHOLD байвал л pin хийнэ.
    """
    nb     = (device.type == "cuda")
    ea_key = VARIANT_EDGE_KEYS.get(variant, "edge_attr_t1")

    PIN_THRESHOLD = 1024   # энэнээс бага element → pin хийхгүй

    def _to(t: torch.Tensor, force_pin: bool = False) -> torch.Tensor:
        if nb and t.device.type == "cpu":
            if force_pin or t.numel() >= PIN_THRESHOLD:
                t = t.pin_memory()
        return t.to(device, non_blocking=nb)

    return Data(
        x          = _to(g["x"],       force_pin=True),
        y          = _to(g["y"]),                        # жижиг → pin хийхгүй
        edge_index = _to(g["edge_index"], force_pin=True),
        edge_attr  = _to(g[ea_key],    force_pin=True),
        edge_type  = _to(g["edge_type"]),                # жижиг → pin хийхгүй
    )


def get_edge_dim(variant: str) -> int:
    """
    Variant-аас edge_attr dim буцаана.
    fwd/rev: T1=4, T2/T3=5.  bi: T1=8, T2/T3=9.
    """
    nr = get_num_rel()
    return nr if variant == "T1_no_weight" else nr + 1


def get_lp_weight(g: dict, variant: str) -> Optional[torch.Tensor]:
    """LP-д ашиглах edge жинг буцаана. T1-д None."""
    if variant == "T2_attr_weight":
        return g["attr_weight"]
    elif variant == "T3_gt_weight":
        return g["gt_weight"]
    return None


# ─────────────────────────────────────────────────────────────
# LABEL PROPAGATION МАТРИЦ
# ─────────────────────────────────────────────────────────────

def build_lp_weight_matrix(
    g: dict,
    device: torch.device,
    variant: str = "T1_no_weight",
) -> torch.Tensor:
    """
    Variant-аар жинлэсэн normalize хийсэн adjacency матриц буцаана.
    T1 : бүх edge жин = 1
    T2 : edge жин = compute_weight утга [0,1]
    T3 : edge жин = GT attention жин

    [ЗАСВАР 4] O(N²) dense матрицыг O(E) sparse row-normalize болгов.
    Өмнөх код: torch.sparse_coo_tensor(...).to_dense() нь [N,N] float
    матриц үүсгэдэг байсан тул N=5000 → ~100MB, N=10000 → ~400MB GPU RAM
    зарцуулж OOM эрсдэлтэй байсан.
    Шинэ код: scatter_add-аар row sum тооцоолж, edge жингүүдийг шууд
    normalize хийдэг тул [N,N] матриц огт үүсгэхгүй.
    label_propagation()-д S @ f гэж нэг дуудалт болгон хүргэдэг тул
    функцийн гарц (S) нэмэлт tuple болгов.
    """
    n  = g["n_nodes"]
    ei = g["edge_index"]

    if ei.size(1) == 0:
        # Edge байхгүй: identity — src=dst=i, жин=1
        idx  = torch.arange(n, device=device)
        ei_d = torch.stack([idx, idx])
        ew_d = torch.ones(n, device=device)
        return ei_d, ew_d, n

    ew_extra = get_lp_weight(g, variant)
    weights  = (ew_extra.clone().float()
                if ew_extra is not None
                else torch.ones(ei.size(1), dtype=torch.float))

    ei_d = ei.to(device)
    wt_d = weights.to(device)

    # self-loop нэмж diagonal = 1 болгоно (identity + A)
    self_idx = torch.arange(n, device=device)
    self_ei  = torch.stack([self_idx, self_idx])          # [2, N]
    self_ew  = torch.ones(n, device=device)

    all_ei = torch.cat([ei_d, self_ei], dim=1)            # [2, E+N]
    all_ew = torch.cat([wt_d, self_ew])                   # [E+N]

    # row sum (scatter_add — O(E), санах ой O(E+N))
    row_sum = torch.zeros(n, device=device)
    row_sum.scatter_add_(0, all_ei[0], all_ew)
    row_sum.clamp_(min=1e-8)

    # normalize: ew_norm[k] = all_ew[k] / row_sum[src[k]]
    ew_norm = all_ew / row_sum[all_ei[0]]

    return all_ei, ew_norm, n


def label_propagation(
    y_init: torch.Tensor,
    labeled_mask: torch.Tensor,
    S: "tuple[torch.Tensor, torch.Tensor, int]",
    alpha: float = 0.7,
    n_iters: int = 10,
) -> torch.Tensor:
    """
    Semi-supervised label propagation.
    y_init       : [N] float (labeled=0/1, unlabeled=0)
    labeled_mask : [N] bool
    S            : (edge_index [2,E'], edge_weight [E'], n) — build_lp_weight_matrix()-н гарц

    [ЗАСВАР 4b] Dense S @ f умножлалыг scatter_add-аар сольсон.
    Өмнөх код: f = alpha * (S @ f) — [N,N] матриц × [N] вектор → O(N²) ops.
    Шинэ код: scatter_add-аар зөвхөн edge-д тооцооло → O(E) ops.

    Returns: [N] float probability
    """
    ei, ew, n = S
    src, dst   = ei[0], ei[1]   # normalize хийгдсэн жин: S[dst,src]*ew

    f = y_init.clone().float()
    y = y_init.clone().float()

    for _ in range(n_iters):
        # S @ f  →  dst бүрт src-ийн f утгыг жинлэн нэмнэ
        agg = torch.zeros(n, device=f.device)
        agg.scatter_add_(0, dst, ew * f[src])
        f = alpha * agg + (1 - alpha) * y
        f[labeled_mask] = y[labeled_mask]

    return f.clamp(0.0, 1.0)

# ─────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────

def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict:
    """
    7 метрик тооцооло.
    y_prob : [N] positive class probability
    """
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return {m: float("nan") for m in METRIC_COLS}

    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auc = float("nan")

    return {
        "AUC"      : auc,
        "F1_binary": float(f1_score(y_true, y_pred, average="binary", zero_division=0)),
        "F1_macro" : float(f1_score(y_true, y_pred, average="macro",  zero_division=0)),
        "Recall"   : float(recall_score(y_true, y_pred, zero_division=0)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Accuracy" : float(accuracy_score(y_true, y_pred)),
        "MCC"      : float(matthews_corrcoef(y_true, y_pred)),
    }

def ci95(values) -> float:
    """95% Confidence Interval (t-distribution)"""
    arr = np.array(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 2:
        return 0.0
    return float(stats.sem(arr) * stats.t.ppf(0.975, df=len(arr) - 1))

# ─────────────────────────────────────────────────────────────
# ZERO-LABEL BASELINE HELPER
# ─────────────────────────────────────────────────────────────

def compute_indegree_stats(graphs: list[dict]) -> dict:
    """
    Message passing-ийн бодит хүртээмжийн статистик (GPU шаардахгүй).

    Яагаад хэрэгтэй вэ (шүүмж B2):
      Зөвхөн гарах ирмэгтэй класс нь топологийн хувьд тусгаарлагдаагүй
      ч forward чиглэлд МЕССЕЖ ХҮЛЭЭЖ АВДАГГҮЙ, өөрөөр хэлбэл зөвхөн
      өөрийн хэмжүүрээр ангилагддаг (tabular baseline-тай адил).
      Тиймээс "isolated nodes 11.5%" гэсэн тоо бодит хүртээмжийг
      дутуу харуулж байна.

    Returns (бүх node ба зөвхөн labeled node-ууд дээр):
      n_nodes, n_edges, n_labeled,
      iso_rate            : in=0 БА out=0 (топологийн тусгаарлалт)
      indeg0_rate         : in=0 (мессеж хүлээж авахгүй)
      lab_iso_rate        : labeled node дээрх iso_rate
      lab_indeg0_rate     : labeled node дээрх indeg0_rate
      per_project         : төсөл тус бүрийн мөр (DataFrame-д хөрвүүлэхэд бэлэн)
    """
    tot = dict(n_nodes=0, n_edges=0, n_labeled=0,
               iso=0, indeg0=0, lab_iso=0, lab_indeg0=0)
    rows = []
    for g in graphs:
        n  = int(g["n_nodes"])
        ei = g["edge_index"]
        lm = g["labeled_mask"].bool()

        indeg  = torch.zeros(n, dtype=torch.long)
        outdeg = torch.zeros(n, dtype=torch.long)
        if ei.numel():
            indeg.scatter_add_(0, ei[1], torch.ones(ei.size(1), dtype=torch.long))
            outdeg.scatter_add_(0, ei[0], torch.ones(ei.size(1), dtype=torch.long))

        iso        = (indeg == 0) & (outdeg == 0)
        indeg0     = (indeg == 0)
        n_lab      = int(lm.sum())
        lab_iso    = int((iso & lm).sum())
        lab_indeg0 = int((indeg0 & lm).sum())

        rows.append({
            "name": g["name"], "family": g["family"],
            "edge_direction": g.get("edge_direction", "forward"),
            "n_nodes": n, "n_edges": int(ei.size(1)), "n_labeled": n_lab,
            "iso": int(iso.sum()), "indeg0": int(indeg0.sum()),
            "lab_iso": lab_iso, "lab_indeg0": lab_indeg0,
        })
        tot["n_nodes"]    += n
        tot["n_edges"]    += int(ei.size(1))
        tot["n_labeled"]  += n_lab
        tot["iso"]        += int(iso.sum())
        tot["indeg0"]     += int(indeg0.sum())
        tot["lab_iso"]    += lab_iso
        tot["lab_indeg0"] += lab_indeg0

    nn_, nl = max(tot["n_nodes"], 1), max(tot["n_labeled"], 1)
    return {
        "n_nodes"        : tot["n_nodes"],
        "n_edges"        : tot["n_edges"],
        "n_labeled"      : tot["n_labeled"],
        "iso_rate"       : tot["iso"] / nn_,
        "indeg0_rate"    : tot["indeg0"] / nn_,
        "lab_iso_rate"   : tot["lab_iso"] / nl,
        "lab_indeg0_rate": tot["lab_indeg0"] / nl,
        "per_project"    : rows,
    }


def prepare_zero_label(graphs: list[dict]) -> list[dict]:
    """
    Шошгогүй node-уудын y=-1 → 0 (clean гэж таамаглана).
    labeled_mask = бүх node.
    """
    result = []
    for g in graphs:
        g2    = dict(g)
        y_new = g["y"].clone()
        unlm  = g["unlabeled_mask"]
        y_new[unlm] = 0
        g2["y"]             = y_new
        g2["labeled_mask"]  = torch.ones(g["n_nodes"], dtype=torch.bool)
        g2["unlabeled_mask"]= torch.zeros(g["n_nodes"], dtype=torch.bool)
        result.append(g2)
    return result