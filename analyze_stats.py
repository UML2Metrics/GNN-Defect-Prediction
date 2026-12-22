"""
analyze_stats.py
================
Fold-түвшний үр дүнгээс статистикийг ЗӨВ дахин тооцоолно.
Сургалт шаардахгүй — зөвхөн results_partial.csv / results_final.csv.

Шүүмжлэгчийн тавьсан дөрвөн статистик асуудлыг шийдэхэд зориулав:

  A1  p-value нь залруулагдаагүй байсан.
      → family-г ТОДОРХОЙ зарлаж, Holm-ийн adjusted p-г тайлагнана.
  A2  rank-biserial нь paired тестэд тохирохгүй байсан.
      → matched-pairs rank-biserial: r = (W+ - W-) / (W+ + W-)
  A3  72 харьцуулалтын family-д Holm боломжгүй байсан.
      → family-ийн хэмжээ бүрт ХАМГИЙН БАГА боломжит p-г хэвлэнэ,
        ингэснээр "боломжгүй" family-г урьдчилж барина.
  A4  Nemenyi CD диаграм дурдсан түвшнийг дэмжээгүй.
      → Friedman + Nemenyi CD-г дахин тооцоолж, CD-ийн дагуу аль
        хос ялгаатай болохыг тодорхой хэвлэнэ.

Мөн:
  - seed-ийн шуугианы шал (noise floor) тооцоолж, түүнээс жижиг
    эффектийг тэмдэглэнэ.
  - Wilcoxon-ийн НАРИЙН (exact) тархалтыг n <= 25 үед шууд бодно,
    normal approximation хэрэглэхгүй.

Families (one Holm correction each, per metric):
  1  architectures under labeled_only (6 pairs) + Friedman/Nemenyi
  2  per architecture: each strategy vs labeled_only (4)
  3  all (architecture x strategy) cells vs labeled_only (16)
  4  each edge direction vs forward (ablation runs only)
  5  per model: T2_attr_weight / T3_gt_weight vs T1 for each strategy (10)

Хэрэглээ:
  python analyze_stats.py --csv <results_partial.csv> [...]
                          [--metric AUC] [--out stats_out]
                          [--alpha 0.05]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from functools import lru_cache

import numpy as np
import pandas as pd

METRICS_DEFAULT = ["AUC", "F1_macro", "MCC"]

# Nemenyi-ийн critical value q_alpha (alpha=0.05), k = загварын тоо
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728,
               6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


# ═══════════════════════════════════════════════════════════════
# 1. НАРИЙН WILCOXON SIGNED-RANK
# ═══════════════════════════════════════════════════════════════

@lru_cache(maxsize=64)
def _signed_rank_dist(n: int) -> tuple:
    """W+ = 0..n(n+1)/2 бүрийн тоо (нарийн тархалт, ties байхгүй)."""
    total = n * (n + 1) // 2
    dp = [0] * (total + 1)
    dp[0] = 1
    for r in range(1, n + 1):
        for w in range(total, r - 1, -1):
            dp[w] += dp[w - r]
    return tuple(dp)


def wilcoxon_exact(diffs: np.ndarray) -> dict:
    """
    Нэг талбарт бүх зүйлийг нэгтгэсэн paired Wilcoxon signed-rank.

    Returns
    -------
    n_eff : тэгээс өөр зөрүүтэй ажиглалтын тоо
    W_plus / W_minus : эрэмбийн нийлбэрүүд
    W     : min(W_plus, W_minus) — тестийн статистик
    p     : хоёр талт p-value (n_eff <= 25 бол НАРИЙН, бусад үед
            тасралтгүй залруулгагүй нормал аппроксимац)
    rbc   : matched-pairs rank-biserial = (W+ - W-) / (W+ + W-)
    exact : нарийн тооцоолол хийгдсэн эсэх
    """
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    d = d[d != 0.0]
    n = len(d)
    if n == 0:
        return dict(n_eff=0, W_plus=0.0, W_minus=0.0, W=0.0,
                    p=float("nan"), rbc=float("nan"), exact=False)

    order = np.argsort(np.abs(d))
    ranks = np.empty(n, dtype=float)
    absd  = np.abs(d)[order]
    # ties → дундаж эрэмбэ
    i = 0
    while i < n:
        j = i
        while j + 1 < n and absd[j + 1] == absd[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    signs = np.sign(d)[order]
    w_plus  = float(ranks[signs > 0].sum())
    w_minus = float(ranks[signs < 0].sum())
    W = min(w_plus, w_minus)
    rbc = (w_plus - w_minus) / (w_plus + w_minus)

    has_ties = len(np.unique(absd)) != n
    if n <= 25 and not has_ties:
        dist = _signed_rank_dist(n)
        tot  = 2 ** n
        s    = n * (n + 1) // 2
        wi   = int(round(W))
        lo   = sum(dist[:wi + 1])
        hi   = sum(dist[s - wi:])
        p    = min(1.0, (lo + hi) / tot)
        exact = True
    else:
        mu    = n * (n + 1) / 4.0
        sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        z     = (W - mu) / sigma if sigma > 0 else 0.0
        from scipy import stats as _st
        p = float(2 * _st.norm.cdf(z))
        p = min(1.0, max(0.0, p))
        exact = False

    return dict(n_eff=n, W_plus=w_plus, W_minus=w_minus, W=W,
                p=p, rbc=rbc, exact=exact)


def min_attainable_p(n: int) -> float:
    """n ажиглалттай үед хүрч болох ХАМГИЙН БАГА хоёр талт p (W=0)."""
    if n <= 0:
        return float("nan")
    if n > 25:
        return 0.0
    return 2.0 / (2 ** n)


# ═══════════════════════════════════════════════════════════════
# 2. HOLM — family-г ТОДОРХОЙ зарлана
# ═══════════════════════════════════════════════════════════════

def holm(pvals: "list[float]", alpha: float = 0.05) -> tuple:
    """
    Holm-Bonferroni (step-down).

    Returns (reject: list[bool], p_adj: list[float])
      p_adj нь монотон болгосон залруулсан p (шууд alpha-тай
      харьцуулж болно).
    """
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return [], []
    order = np.argsort(p)
    adj   = np.empty(m, dtype=float)
    run   = 0.0
    for i, idx in enumerate(order):
        val = (m - i) * p[idx]
        run = max(run, val)
        adj[idx] = min(1.0, run)
    return list(adj <= alpha), list(adj)


def family_feasibility(n_obs: int, family_size: int,
                       alpha: float = 0.05) -> dict:
    """
    Тухайн family-ийн хэмжээнд Holm-оор ЯМАР НЭГ таамаглалыг
    үгүйсгэх боломжтой эсэх (A3).

    Holm-ийн эхний шалгуур: p_(1) <= alpha / m.
    n fold-той нарийн Wilcoxon-ийн хамгийн бага p = 2 / 2^n.
    """
    pmin = min_attainable_p(n_obs)
    thr  = alpha / max(family_size, 1)
    return {
        "n_obs"             : n_obs,
        "family_size"       : family_size,
        "min_attainable_p"  : pmin,
        "holm_first_threshold": thr,
        "any_rejection_possible": bool(pmin <= thr),
        "max_family_size_feasible": int(math.floor(alpha / pmin)) if pmin > 0 else None,
    }


# ═══════════════════════════════════════════════════════════════
# 3. FRIEDMAN + NEMENYI CD
# ═══════════════════════════════════════════════════════════════

def friedman_nemenyi(matrix: np.ndarray, labels: "list[str]",
                     alpha: float = 0.05) -> dict:
    """
    matrix : [N_blocks(fold), k_models] — их нь сайн гэсэн метрик.
    """
    X = np.asarray(matrix, dtype=float)
    keep = ~np.isnan(X).any(axis=1)
    X = X[keep]
    N, k = X.shape
    if N < 2 or k < 2:
        return {"error": f"хүрэлцэхгүй хэмжээ N={N} k={k}"}

    # fold дотор эрэмбэ: 1 = хамгийн сайн
    ranks = np.apply_along_axis(
        lambda r: pd.Series(-r).rank(method="average").values, 1, X)
    mean_ranks = ranks.mean(axis=0)

    chi2 = (12.0 * N / (k * (k + 1))) * (
        np.sum(mean_ranks ** 2) - k * (k + 1) ** 2 / 4.0)
    from scipy import stats as _st
    p_fried = float(1 - _st.chi2.cdf(chi2, k - 1))
    # Iman-Davenport F залруулга
    denom = N * (k - 1) - chi2
    F_id  = ((N - 1) * chi2 / denom) if denom > 0 else float("inf")
    p_id  = float(1 - _st.f.cdf(F_id, k - 1, (k - 1) * (N - 1))) \
        if np.isfinite(F_id) else 0.0

    q  = NEMENYI_Q05.get(k)
    CD = (q * math.sqrt(k * (k + 1) / (6.0 * N))) if q else float("nan")

    pairs = []
    for i, j in itertools.combinations(range(k), 2):
        gap = abs(mean_ranks[i] - mean_ranks[j])
        pairs.append({
            "a": labels[i], "b": labels[j],
            "mean_rank_a": round(float(mean_ranks[i]), 3),
            "mean_rank_b": round(float(mean_ranks[j]), 3),
            "gap": round(float(gap), 3),
            "CD": round(float(CD), 3),
            "significant_nemenyi": bool(gap > CD),
        })

    return {
        "N_blocks": int(N), "k": int(k),
        "mean_ranks": {labels[i]: round(float(mean_ranks[i]), 3)
                       for i in range(k)},
        "friedman_chi2": round(float(chi2), 4),
        "friedman_p": p_fried,
        "iman_davenport_F": (round(float(F_id), 4)
                             if np.isfinite(F_id) else None),
        "iman_davenport_p": p_id,
        "CD_alpha05": round(float(CD), 4),
        "pairs": pairs,
    }


# ═══════════════════════════════════════════════════════════════
# 4. ӨГӨГДӨЛ УНШИХ
# ═══════════════════════════════════════════════════════════════

CELL_COLS = ["edge_direction", "model", "method", "variant", "seed"]


def load_results(csvs: "list[str]") -> pd.DataFrame:
    frames = []
    for p in csvs:
        if not os.path.exists(p):
            print(f"[!] олдсонгүй: {p}")
            continue
        df = pd.read_csv(p, on_bad_lines="skip")
        df["__src"] = os.path.basename(os.path.dirname(os.path.abspath(p))) \
            or os.path.basename(p)
        frames.append(df)
    if not frames:
        raise SystemExit("Нэг ч CSV уншигдсангүй")
    df = pd.concat(frames, ignore_index=True)

    if "edge_direction" not in df.columns:
        df["edge_direction"] = "fwd"
    df["edge_direction"] = df["edge_direction"].fillna("fwd")
    if "seed" not in df.columns:
        df["seed"] = 42
    df["seed"] = pd.to_numeric(df["seed"], errors="coerce").fillna(42).astype(int)

    need = ["fold", "model", "method", "variant"]
    df = df.dropna(subset=need)
    df["fold"] = pd.to_numeric(df["fold"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["fold"])
    return df


def fold_table(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """
    (cell) × fold → метрикийн утга. Нэг cell-д ижил fold давхардвал
    дундажилна (ийм байх ёсгүй, гэхдээ хамгаалалт).
    """
    if metric not in df.columns:
        raise SystemExit(f"'{metric}' багана CSV-д байхгүй")
    d = df.copy()
    d[metric] = pd.to_numeric(d[metric], errors="coerce")
    return (d.groupby(CELL_COLS + ["fold"], dropna=False)[metric]
             .mean().unstack("fold"))


def cell_label(key) -> str:
    return "|".join(str(k) for k in key)


# ═══════════════════════════════════════════════════════════════
# 5. SEED-ИЙН ШУУГИАНЫ ШАЛ
# ═══════════════════════════════════════════════════════════════

def seed_noise(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """
    Тохиргоо тус бүрт fold-дундаж метрикийн seed хоорондын SD / range.
    Энэ нь "шуугианы шал" — үүнээс жижиг эффектийг тайлбарлаж болохгүй.
    """
    ft = fold_table(df, metric)
    fold_mean = ft.mean(axis=1).rename("fold_mean").reset_index()
    base = ["edge_direction", "model", "method", "variant"]
    rows = []
    for keys, grp in fold_mean.groupby(base, dropna=False):
        v = grp["fold_mean"].dropna().values
        if len(v) < 2:
            continue
        rows.append({
            **dict(zip(base, keys)),
            "n_seeds": len(v),
            "seeds": ",".join(str(s) for s in sorted(grp["seed"].tolist())),
            f"{metric}_mean": round(float(np.mean(v)), 5),
            f"{metric}_sd": round(float(np.std(v, ddof=1)), 5),
            f"{metric}_range": round(float(v.max() - v.min()), 5),
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════
# 6. ТАЙЛАН
# ═══════════════════════════════════════════════════════════════

def pairwise_report(ft: pd.DataFrame, pairs: "list[tuple]",
                    family_name: str, alpha: float,
                    metric: str) -> pd.DataFrame:
    """
    pairs : [(cell_key_a, cell_key_b), ...]
    Нэг family = нэг Holm залруулга. family_name тайланд бичигдэнэ.
    """
    recs = []
    for a, b in pairs:
        if a not in ft.index or b not in ft.index:
            continue
        va = ft.loc[a].astype(float).values
        vb = ft.loc[b].astype(float).values
        ok = ~(np.isnan(va) | np.isnan(vb))
        res = wilcoxon_exact(va[ok] - vb[ok])
        recs.append({
            "family": family_name,
            "metric": metric,
            "a": cell_label(a), "b": cell_label(b),
            "n_folds_paired": int(ok.sum()),
            "mean_a": round(float(np.nanmean(va[ok])), 5),
            "mean_b": round(float(np.nanmean(vb[ok])), 5),
            "delta": round(float(np.nanmean(va[ok] - vb[ok])), 5),
            "n_eff": res["n_eff"], "W": res["W"],
            "p_raw": res["p"], "exact": res["exact"],
            "rbc_matched_pairs": (round(res["rbc"], 4)
                                  if not np.isnan(res["rbc"]) else None),
        })
    out = pd.DataFrame(recs)
    if out.empty:
        return out
    rej, adj = holm(out["p_raw"].tolist(), alpha)
    out["family_size"]      = len(out)
    out["p_holm"]           = [round(a_, 6) for a_ in adj]
    out["significant_holm"] = rej
    out["p_raw"]            = out["p_raw"].round(6)
    # family-ийн боломжтой байдал (A3)
    n_obs = int(out["n_eff"].max()) if len(out) else 0
    feas  = family_feasibility(n_obs, len(out), alpha)
    out["family_feasible"]  = feas["any_rejection_possible"]
    out["min_attainable_p"] = round(feas["min_attainable_p"], 8)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True,
                    help="results_partial.csv / results_final.csv (нэг или хэд)")
    ap.add_argument("--metric", nargs="+", default=METRICS_DEFAULT)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", default="stats_out")
    ap.add_argument("--variant", default="T1_no_weight")
    ap.add_argument("--direction", default=None,
                    help="зөвхөн энэ чиглэл (fwd/rev/bi/none). None → бүгд")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = load_results(args.csv)
    print(f"[load] {len(df)} мөр | чиглэл={sorted(df['edge_direction'].unique())}"
          f" | seed={sorted(df['seed'].unique())}"
          f" | fold={df['fold'].nunique()}")

    all_pairs, all_noise, summary = [], [], {}

    for metric in args.metric:
        if metric not in df.columns:
            print(f"[skip] {metric} багана байхгүй")
            continue
        ft = fold_table(df, metric)

        # ── Шуугианы шал ────────────────────────────────────
        nz = seed_noise(df, metric)
        if not nz.empty:
            nz["metric"] = metric
            all_noise.append(nz)
            floor = float(nz[f"{metric}_sd"].median())
            summary[f"{metric}_seed_sd_median"] = round(floor, 5)
            summary[f"{metric}_seed_range_max"] = round(
                float(nz[f"{metric}_range"].max()), 5)
            print(f"[{metric}] seed SD медиан = {floor:.5f}   "
                  f"range max = {nz[f'{metric}_range'].max():.5f}")
        else:
            print(f"[{metric}] seed нэг л байна — шуугианы шал тооцоогүй")

        # seed-үүдийг нэгтгэсэн (seed-дундаж) хүснэгт — тестүүдэд
        base_idx = ["edge_direction", "model", "method", "variant"]
        ft_pooled = (ft.groupby(level=base_idx).mean())

        dirs = ([args.direction] if args.direction
                else sorted(df["edge_direction"].unique()))

        for dtag in dirs:
            sub = ft_pooled.loc[ft_pooled.index.get_level_values(
                "edge_direction") == dtag]
            sub = sub.loc[sub.index.get_level_values("variant") == args.variant]
            if sub.empty:
                continue
            models  = sorted(set(sub.index.get_level_values("model")))
            methods = sorted(set(sub.index.get_level_values("method")))

            # FAMILY 1: архитектурын хос харьцуулалт, labeled_only дотор
            if "labeled_only" in methods and len(models) >= 2:
                cells = [(dtag, m, "labeled_only", args.variant)
                         for m in models if
                         (dtag, m, "labeled_only", args.variant) in sub.index]
                pairs = list(itertools.combinations(cells, 2))
                r = pairwise_report(sub, pairs,
                                    f"{dtag}:architectures(labeled_only)",
                                    args.alpha, metric)
                if not r.empty:
                    all_pairs.append(r)

                # Friedman + Nemenyi (A4)
                mat = np.vstack([sub.loc[c].astype(float).values for c in cells]).T
                fr = friedman_nemenyi(mat, [c[1] for c in cells], args.alpha)
                with open(os.path.join(
                        args.out, f"nemenyi_{dtag}_{metric}.json"),
                        "w", encoding="utf-8") as f:
                    json.dump(fr, f, indent=2, ensure_ascii=False)
                if "pairs" in fr:
                    print(f"[{metric}/{dtag}] Friedman p="
                          f"{fr['friedman_p']:.4g}  CD={fr['CD_alpha05']}")
                    for pr in fr["pairs"]:
                        mark = "ЯЛГААТАЙ" if pr["significant_nemenyi"] else "ялгаагүй"
                        print(f"    {pr['a']:<17} vs {pr['b']:<17} "
                              f"gap={pr['gap']:.2f}  {mark}")

            # FAMILY 2: загвар тус бүрийн дотор стратегиуд vs labeled_only
            for m in models:
                base = (dtag, m, "labeled_only", args.variant)
                if base not in sub.index:
                    continue
                others = [(dtag, m, mt, args.variant) for mt in methods
                          if mt != "labeled_only"
                          and (dtag, m, mt, args.variant) in sub.index]
                if not others:
                    continue
                r = pairwise_report(sub, [(o, base) for o in others],
                                    f"{dtag}:{m}:strategies_vs_labeled_only",
                                    args.alpha, metric)
                if not r.empty:
                    all_pairs.append(r)

            # FAMILY 3: бүх (загвар × стратеги) эс — хамгийн том family
            cells_all = [(dtag, m, mt, args.variant)
                         for m in models for mt in methods
                         if mt != "labeled_only"
                         and (dtag, m, mt, args.variant) in sub.index
                         and (dtag, m, "labeled_only", args.variant) in sub.index]
            if len(cells_all) > 1:
                r = pairwise_report(
                    sub,
                    [(c, (c[0], c[1], "labeled_only", c[3])) for c in cells_all],
                    f"{dtag}:ALL_cells_vs_labeled_only", args.alpha, metric)
                if not r.empty:
                    all_pairs.append(r)

        # FAMILY 5: edge weighting (Table 4). For each direction and each
        # model that has weighted variants (GraphTransformer in the reported
        # design): every strategy, T2_attr_weight and T3_gt_weight vs
        # T1_no_weight -> one Holm family (5 strategies x 2 = 10 comparisons).
        weighted = ("T2_attr_weight", "T3_gt_weight")
        for dtag in dirs:
            idx = [i for i in ft_pooled.index if i[0] == dtag]
            for m in sorted({i[1] for i in idx}):
                pairs = []
                for mt in sorted({i[2] for i in idx if i[1] == m}):
                    base = (dtag, m, mt, "T1_no_weight")
                    if base not in ft_pooled.index:
                        continue
                    for v in weighted:
                        if (dtag, m, mt, v) in ft_pooled.index:
                            pairs.append(((dtag, m, mt, v), base))
                if pairs:
                    r = pairwise_report(ft_pooled, pairs,
                                        f"{dtag}:{m}:edge_weights_vs_T1",
                                        args.alpha, metric)
                    if not r.empty:
                        all_pairs.append(r)

        # FAMILY 4: чиглэл хоорондын харьцуулалт (B2)
        if len(dirs) > 1 and "fwd" in dirs:
            for other in [d for d in dirs if d != "fwd"]:
                pairs, labels = [], []
                for idx in ft_pooled.index:
                    if idx[0] != other or idx[3] != args.variant:
                        continue
                    fwd_idx = ("fwd",) + tuple(idx[1:])
                    if fwd_idx in ft_pooled.index:
                        pairs.append((idx, fwd_idx))
                if pairs:
                    r = pairwise_report(ft_pooled, pairs,
                                        f"direction:{other}_vs_fwd",
                                        args.alpha, metric)
                    if not r.empty:
                        all_pairs.append(r)

    # ── Хадгалах ─────────────────────────────────────────────
    if all_pairs:
        out = pd.concat(all_pairs, ignore_index=True)
        # шуугианы шалтай харьцуулах тэмдэглэгээ
        for metric in args.metric:
            k = f"{metric}_seed_sd_median"
            if k in summary:
                m = out["metric"] == metric
                out.loc[m, "below_seed_noise"] = (
                    out.loc[m, "delta"].abs() < 2 * summary[k])
        p = os.path.join(args.out, "pairwise_holm.csv")
        out.to_csv(p, index=False)
        print(f"\n[Saved] {p}   ({len(out)} харьцуулалт)")

        print("\n== Holm-ийг даван гарсан харьцуулалтууд ==")
        sig = out[out["significant_holm"] == True]          # noqa: E712
        if sig.empty:
            print("  (нэг ч байхгүй)")
        else:
            for _, r in sig.iterrows():
                print(f"  [{r['family']}] {r['a']} vs {r['b']}  "
                      f"Δ={r['delta']:+.4f}  p_raw={r['p_raw']:.4g}  "
                      f"p_holm={r['p_holm']:.4g}  rbc={r['rbc_matched_pairs']}")

        bad = out[out["family_feasible"] == False]          # noqa: E712
        if not bad.empty:
            fams = sorted(bad["family"].unique())
            print("\n== АНХААР: Holm-оор ЯМАР Ч таамаглал үгүйсгэх "
                  "БОЛОМЖГҮЙ family ==")
            for f_ in fams:
                sm = bad[bad["family"] == f_].iloc[0]
                print(f"  {f_}: family={int(sm['family_size'])}, "
                      f"min boломжит p={sm['min_attainable_p']:.5g} > "
                      f"alpha/m={args.alpha / int(sm['family_size']):.5g}")

    if all_noise:
        p = os.path.join(args.out, "seed_noise.csv")
        pd.concat(all_noise, ignore_index=True).to_csv(p, index=False)
        print(f"[Saved] {p}")

    with open(os.path.join(args.out, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {os.path.join(args.out, 'summary.json')}")


if __name__ == "__main__":
    main()
