"""
analyze_graph_structure.py
==========================
Чиглэл бүрийн message passing-ийн ХҮРТЭЭМЖИЙГ тооцоолно.
GPU шаардахгүй, секундын дотор дуусна.

Яагаад хэрэгтэй вэ (шүүмж B2):
  Өгүүлэл "isolated nodes 11.5%" гэж тайлагнасан. Гэтэл forward
  чиглэлд ЗӨВХӨН ГАРАХ ирмэгтэй класс нь топологийн хувьд
  тусгаарлагдаагүй ч МЕССЕЖ ХҮЛЭЭЖ АВДАГГҮЙ, өөрөөр хэлбэл зөвхөн
  өөрийн хэмжүүрээр ангилагдана (tabular baseline-тай адил).
  Тиймээс "in-degree = 0" хувь нь бодит хүртээмжийг хэмждэг зөв тоо.

Гаралт:
  <out>/reach_summary.csv     — чиглэл бүрийн нэгтгэл
  <out>/reach_by_project.csv  — төсөл × чиглэл
  <out>/reach_summary.json

Хэрэглээ:
  python analyze_graph_structure.py --pt-dir <PT_DIR> [--out reach_out]
                                    [--directions forward reversed bi none]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

# Скриптийг хаанаас ч дуудаж болохуйц болгоно (python -I үед ч)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.data_utils import (
    load_graphs, compute_indegree_stats, EDGE_DIRECTIONS, DIRECTION_TAGS,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt-dir", required=True)
    ap.add_argument("--out", default="reach_out")
    ap.add_argument("--directions", nargs="+", default=list(EDGE_DIRECTIONS))
    ap.add_argument("--feat-csv", default=None)
    ap.add_argument("--top-features", type=int, default=0)
    args = ap.parse_args()

    for d in args.directions:
        if d not in EDGE_DIRECTIONS:
            raise SystemExit(f"буруу чиглэл: {d} ({EDGE_DIRECTIONS})")

    feat_names = None
    if args.top_features and args.feat_csv:
        from data.data_utils import load_feat_names
        feat_names = load_feat_names(args.feat_csv, args.top_features)

    os.makedirs(args.out, exist_ok=True)
    rows, proj_rows = [], []

    for d in args.directions:
        graphs = load_graphs(args.pt_dir, feat_names, edge_direction=d)
        st = compute_indegree_stats(graphs)
        proj_rows.extend(st.pop("per_project"))
        rows.append({
            "edge_direction": DIRECTION_TAGS[d],
            "direction_name": d,
            "n_projects": len(graphs),
            "n_nodes": st["n_nodes"],
            "n_edges": st["n_edges"],
            "n_labeled": st["n_labeled"],
            "iso_pct": round(100 * st["iso_rate"], 2),
            "indeg0_pct": round(100 * st["indeg0_rate"], 2),
            "labeled_iso_pct": round(100 * st["lab_iso_rate"], 2),
            "labeled_indeg0_pct": round(100 * st["lab_indeg0_rate"], 2),
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "reach_summary.csv"), index=False)
    pd.DataFrame(proj_rows).to_csv(
        os.path.join(args.out, "reach_by_project.csv"), index=False)
    with open(os.path.join(args.out, "reach_summary.json"),
              "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*86}")
    print("  MESSAGE PASSING-ИЙН ХҮРТЭЭМЖ")
    print(f"{'='*86}")
    print(f"  {'Чиглэл':<10} {'ирмэг':>10} {'тусгаар.':>10} {'in=0':>8} "
          f"{'lab тусгаар.':>13} {'lab in=0':>10}")
    print("  " + "─" * 84)
    for r in rows:
        print(f"  {r['direction_name']:<10} {r['n_edges']:>10,} "
              f"{r['iso_pct']:>9.1f}% {r['indeg0_pct']:>7.1f}% "
              f"{r['labeled_iso_pct']:>12.1f}% {r['labeled_indeg0_pct']:>9.1f}%")
    print(f"\n  Тайлбар:")
    print(f"    тусгаар. = in-degree 0 БА out-degree 0 "
          f"(өгүүлэлд 'isolated nodes')")
    print(f"    in=0     = мессеж хүлээж авдаггүй → зөвхөн өөрийн "
          f"хэмжүүрээр ангилагдана")
    print(f"\n[Saved] {args.out}/reach_summary.csv")


if __name__ == "__main__":
    main()
