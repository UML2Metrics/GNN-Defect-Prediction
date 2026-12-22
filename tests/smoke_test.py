"""
tests/smoke_test.py
===================
Синтетик өгөгдөл дээр pipeline-ийн бүх салааг шалгана. GPU шаардахгүй.

Шалгадаг зүйлс:
  1. 4 чиглэл (forward / reversed / bi / none) бүгд ачаалагдана,
     num_rel ба edge_attr-ийн өргөн зөв.
  2. "none" чиглэлд 4 загвар бүгд forward/backward хийж чадна
     (TransformerConv хоосон edge_index дээр NaN гаргахгүй).
  3. 5 арга × 4 загвар бүгд ажиллана.
  4. Resume: хоёр дахь дуудалтад нэг ч туршилт дахин ажиллахгүй.
  5. Legacy CSV (seed / edge_direction баганагүй) resume-д тоологдоно.
  6. Multi-seed: seed тус бүрт тусдаа мөр, strict policy-д давтагдана.
  7. match_t1 горимд T2/T3-ийн HP нь T1-тэй ижил.
  8. lr policy: fixed → 0.005, tuned → hp["lr"].

python tests/smoke_test.py
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import exp_config
from data.data_utils import (
    load_graphs, load_fold_design, get_num_rel, get_edge_dim,
    compute_indegree_stats, edge_direction_dirs, EDGE_DIRECTIONS,
    DIRECTION_TAGS, build_lp_weight_matrix, label_propagation,
)
from models.registry import build_model, GNN_MODELS
from methods.registry import build_method, run_baseline, SS_METHODS
from cv.outer_cv import run_outer_cv, _load_done
from cv.inner_cv import run_inner_cv

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def main():
    root = tempfile.mkdtemp(prefix="smoke_")
    pt_dir = os.path.join(root, "pt")
    sys.argv = ["make_fixture", pt_dir, "8", "12"]
    import tests.make_fixture as mf
    mf.main()
    folds = load_fold_design(os.path.join(pt_dir, "fold_design.json"))
    device = torch.device("cpu")

    exp_config.set_optimizer_policy("fixed")      # 1-7 хэсэг: архивын зан төлөв
    exp_config.set_early_stop_mode("legacy")
    exp_config.set_train_loop("legacy")
    exp_config.set_seed_policy("legacy")
    exp_config.set_edge_weight_hp_mode("per_variant")

    # ── 1. Чиглэл бүр ачаалагдана ────────────────────────────
    print("\n== 1. Чиглэл ачаалах ==")
    expect_rel = {"forward": 4, "reversed": 4, "bi": 8, "none": 4}
    gstore = {}
    for d in EDGE_DIRECTIONS:
        g = load_graphs(pt_dir, None, edge_direction=d)
        gstore[d] = g
        check(f"{d}: num_rel={get_num_rel()}", get_num_rel() == expect_rel[d])
        check(f"{d}: edge_dim T1={get_edge_dim('T1_no_weight')} "
              f"T3={get_edge_dim('T3_gt_weight')}",
              get_edge_dim("T1_no_weight") == expect_rel[d]
              and get_edge_dim("T3_gt_weight") == expect_rel[d] + 1)
        e0 = g[0]
        check(f"{d}: edge_attr хэлбэр",
              e0["edge_attr_t1"].shape[1] == expect_rel[d]
              and e0["edge_attr_t3"].shape[1] == expect_rel[d] + 1
              and e0["edge_attr_t1"].shape[0] == e0["edge_index"].shape[1])

    nE = {d: sum(int(g["edge_index"].size(1)) for g in gstore[d])
          for d in EDGE_DIRECTIONS}
    check("none: ирмэг 0", nE["none"] == 0, f"{nE}")
    check("reversed: ирмэгийн тоо forward-тай тэнцүү",
          nE["reversed"] == nE["forward"])
    check("bi: ирмэгийн тоо 2× forward", nE["bi"] == 2 * nE["forward"])
    # reversed нь яг эсрэг
    f0, r0 = gstore["forward"][0]["edge_index"], gstore["reversed"][0]["edge_index"]
    check("reversed: edge_index flip", torch.equal(r0, f0.flip(0)))
    check("reversed: edge_type хэвээр",
          torch.equal(gstore["reversed"][0]["edge_type"],
                      gstore["forward"][0]["edge_type"]))

    # ── 2. Хүртээмжийн статистик ─────────────────────────────
    print("\n== 2. Хүртээмжийн статистик ==")
    sf = compute_indegree_stats(gstore["forward"])
    sn = compute_indegree_stats(gstore["none"])
    sb = compute_indegree_stats(gstore["bi"])
    check("forward: indeg0 >= iso", sf["indeg0_rate"] >= sf["iso_rate"],
          f"indeg0={sf['indeg0_rate']:.3f} iso={sf['iso_rate']:.3f}")
    check("none: indeg0 = 100%", abs(sn["indeg0_rate"] - 1.0) < 1e-9)
    check("bi: iso = indeg0", abs(sb["iso_rate"] - sb["indeg0_rate"]) < 1e-9)
    check("bi: indeg0 <= forward indeg0",
          sb["indeg0_rate"] <= sf["indeg0_rate"] + 1e-9,
          f"bi={sb['indeg0_rate']:.3f} fwd={sf['indeg0_rate']:.3f}")

    # ── 3. Загвар × чиглэл forward/backward ──────────────────
    print("\n== 3. Загвар бүр чиглэл бүр дээр ==")
    hp = {"hidden": 32, "n_layers": 2, "dropout": 0.3, "lr": 0.002, "heads": 2}
    for d in EDGE_DIRECTIONS:
        load_graphs(pt_dir, None, edge_direction=d)   # num_rel тохируулах
        g = gstore[d][0]
        from data.data_utils import graph_to_data
        for mn in ["GraphSAGE", "RGCN", "GIN", "GraphTransformer"]:
            for var in ["T1_no_weight", "T3_gt_weight"]:
                m = build_model(mn, g["x"].shape[1], hp, device, var)
                data = graph_to_data(g, device, var)
                out = m.predict(data)
                if isinstance(out, tuple):
                    out = out[0]
                finite = bool(torch.isfinite(out).all())
                shape_ok = tuple(out.shape) == (g["n_nodes"], 2)
                out.sum().backward()
                check(f"{d}/{mn}/{var}", finite and shape_ok,
                      "" if finite and shape_ok else f"finite={finite} shape={tuple(out.shape)}")

    # ── 4. Label propagation ирмэггүй үед ────────────────────
    print("\n== 4. Label propagation ==")
    for d in ("forward", "none"):
        g = gstore[d][0]
        S = build_lp_weight_matrix(g, device, "T1_no_weight")
        yi = (g["y"] == 1).float()
        lm = g["labeled_mask"]
        f = label_propagation(yi, lm, S, 0.7, 5)
        check(f"LP/{d}", bool(torch.isfinite(f).all()) and f.shape[0] == g["n_nodes"])

    # ── 5. Бүтэн outer CV (бүх арга, 2 загвар) ───────────────
    print("\n== 5. Outer CV + resume ==")
    load_graphs(pt_dir, None, edge_direction="none")
    rdir = os.path.join(root, "res_none"); os.makedirs(rdir, exist_ok=True)
    pcsv = os.path.join(rdir, "results_partial.csv")
    models = ["RGCN", "GraphTransformer"]
    methods = ["labeled_only", "zero_label", "iterative_pseudo",
               "mean_teacher", "label_propagation"]
    bhp = {m: {"T1_no_weight": hp} for m in models}
    shp = {mt: {m: {"T1_no_weight": {"iter_thresholds": [0.8],
                                     "ema_decay": 0.95, "consist_w": 0.1,
                                     "lp_alpha": 0.7, "lp_iters": 3,
                                     "lp_weight": 0.1}}
                for m in models} for mt in SS_METHODS}
    # хурдан байлгах
    import methods.iterative_pseudo as ip
    import methods.mean_teacher as mt_
    import methods.label_propagation as lp_
    import methods.registry as reg
    for mod, key in ((ip, "DEFAULT_HP"), (mt_, "DEFAULT_HP"), (lp_, "DEFAULT_HP")):
        d_ = getattr(mod, key, None)
        if isinstance(d_, dict):
            d_["max_epochs"] = 6; d_["log_step"] = 2; d_["patience"] = 2
    reg._BASELINE_HP.update(max_epochs=6, log_step=2, patience=2)

    rows1 = run_outer_cv(
        graphs=gstore["none"], folds=folds, backbone_hp=bhp, ss_hp=shp,
        device=device, model_names=models, method_names=methods,
        variant_names=["T1_no_weight"], partial_csv=pcsv,
        seed=42, seeds=[42], edge_direction="none")
    n_expect = len(folds) * len(models) * len(methods)
    check("outer_cv мөрийн тоо", len(rows1) == n_expect,
          f"{len(rows1)} vs {n_expect}")
    df = pd.read_csv(pcsv)
    check("CSV-д seed, edge_direction багана",
          {"seed", "edge_direction"}.issubset(df.columns))
    check("edge_direction = none", set(df["edge_direction"]) == {"none"})

    rows2 = run_outer_cv(
        graphs=gstore["none"], folds=folds, backbone_hp=bhp, ss_hp=shp,
        device=device, model_names=models, method_names=methods,
        variant_names=["T1_no_weight"], partial_csv=pcsv,
        seed=42, seeds=[42], edge_direction="none")
    check("resume: дахин ажиллуулаагүй", len(rows2) == len(rows1),
          f"{len(rows2)} vs {len(rows1)}")
    check("resume: CSV урт өөрчлөгдөөгүй", len(pd.read_csv(pcsv)) == len(df))

    # ── 6. Legacy CSV resume ─────────────────────────────────
    print("\n== 6. Legacy CSV (seed/edge_direction баганагүй) ==")
    legacy = os.path.join(root, "legacy_partial.csv")
    dfl = df.drop(columns=[c for c in ("seed", "edge_direction", "run_seed")
                           if c in df.columns])
    dfl.to_csv(legacy, index=False)
    done, loaded = _load_done(legacy, legacy_dir_tag="none", legacy_seed=42)
    check("legacy: бүх хослол дууссан гэж уншина", len(done) == n_expect,
          f"{len(done)} vs {n_expect}")
    rows3 = run_outer_cv(
        graphs=gstore["none"], folds=folds, backbone_hp=bhp, ss_hp=shp,
        device=device, model_names=models, method_names=methods,
        variant_names=["T1_no_weight"], partial_csv=legacy,
        seed=42, seeds=[42], edge_direction="none")
    check("legacy: шинэ туршилт ажиллуулаагүй", len(rows3) == n_expect)

    # ── 7. Multi-seed + strict давтагдах чанар ───────────────
    print("\n== 7. Multi-seed ==")
    exp_config.set_seed_policy("strict")
    ms = os.path.join(root, "ms_partial.csv")
    r = run_outer_cv(
        graphs=gstore["none"], folds=folds, backbone_hp=bhp, ss_hp=shp,
        device=device, model_names=["RGCN"], method_names=["labeled_only"],
        variant_names=["T1_no_weight"], partial_csv=ms,
        seeds=[42, 7], edge_direction="none")
    dms = pd.read_csv(ms)
    check("2 seed → 2× мөр", len(dms) == 2 * len(folds), f"{len(dms)}")
    check("seed-ууд бүртгэгдсэн", set(dms["seed"]) == {42, 7})
    a42 = dms[dms.seed == 42].sort_values("fold")["AUC"].values
    a7  = dms[dms.seed == 7].sort_values("fold")["AUC"].values
    check("өөр seed → өөр үр дүн", not np.allclose(a42, a7),
          f"max|Δ|={np.nanmax(np.abs(a42 - a7)):.4f}")

    ms2 = os.path.join(root, "ms2_partial.csv")
    r2 = run_outer_cv(
        graphs=gstore["none"], folds=folds, backbone_hp=bhp, ss_hp=shp,
        device=device, model_names=["RGCN"], method_names=["labeled_only"],
        variant_names=["T1_no_weight"], partial_csv=ms2,
        seeds=[42], edge_direction="none")
    b42 = pd.read_csv(ms2).sort_values("fold")["AUC"].values
    check("strict: ижил seed → ижил үр дүн (давтагдана)",
          np.allclose(a42, b42, atol=1e-9),
          f"max|Δ|={np.nanmax(np.abs(a42 - b42)):.2e}")
    exp_config.set_seed_policy("legacy")

    # ── 8. lr policy ─────────────────────────────────────────
    print("\n== 8. lr policy ==")
    check("DEFAULT нь 'fixed' (хэвлэгдсэн тохиргоо, lr=0.005)",
          exp_config.LR_SOURCE_DEFAULT == "fixed"
          and exp_config.FIXED_LR_DEFAULT == 0.005)
    exp_config.set_optimizer_policy("fixed")
    check("fixed → 0.005", abs(exp_config.resolve_lr({"lr": 0.009}) - 0.005) < 1e-12)
    exp_config.set_optimizer_policy("tuned")
    check("tuned → hp['lr']", abs(exp_config.resolve_lr({"lr": 0.009}) - 0.009) < 1e-12)
    check("tuned, hp байхгүй → fixed",
          abs(exp_config.resolve_lr(None) - 0.005) < 1e-12)
    # tuned lr нь бодитоор optimizer-т хүрч байгаа эсэх
    m = build_model("RGCN", 12, hp, device, "T1_no_weight")
    o = exp_config.make_optimizer(m.parameters(), {"lr": 0.0031})
    check("make_optimizer нь hp['lr']-г optimizer-т хүргэнэ",
          abs(o.param_groups[0]["lr"] - 0.0031) < 1e-12,
          f"lr={o.param_groups[0]['lr']}")
    check("weight_decay = 5e-4",
          abs(o.param_groups[0]["weight_decay"] - 5e-4) < 1e-12)
    exp_config.set_optimizer_policy("fixed")
    o2 = exp_config.make_optimizer(m.parameters(), {"lr": 0.0031})
    check("fixed горимд hp['lr'] үл хэрэгсэнэ",
          abs(o2.param_groups[0]["lr"] - 0.005) < 1e-12)
    exp_config.set_optimizer_policy("tuned")

    # ── 8b. early stopping policy ────────────────────────────
    print("\n== 8b. early stopping ==")
    exp_config.set_early_stop_mode("legacy")
    bl = exp_config.early_stop_params("baseline")
    ip = exp_config.early_stop_params("iterative_pseudo")
    check("legacy: baseline 10/30, iterative 5/10",
          (bl["log_step"], bl["patience"], ip["max_epochs"],
           ip["log_step"], ip["patience"]) == (10, 30, 200, 5, 10))
    check("legacy: overrides хоосон (арга өөрийн тогтмолыг барина)",
          exp_config.early_stop_overrides("mean_teacher") == {})
    exp_config.set_early_stop_mode("paper")
    pp = [exp_config.early_stop_params(k)
          for k in ("baseline", "iterative_pseudo", "mean_teacher",
                    "label_propagation")]
    check("paper: таван стратегид ИЖИЛ 500/1/30",
          all((q["max_epochs"], q["log_step"], q["patience"]) == (500, 1, 30)
              for q in pp))
    check("paper: overrides нь max_epochs/log_step/patience өгнө",
          set(exp_config.early_stop_overrides("mean_teacher")) ==
          {"max_epochs", "log_step", "patience"})
    import methods.registry as _reg
    # 5-р хэсэгт тестийн хурдны тулд _BASELINE_HP дарагдсан —
    # энд бодит утгуудыг нь түр сэргээж шалгана.
    _saved = dict(_reg._BASELINE_HP)
    _reg._BASELINE_HP.update(max_epochs=500, log_step=10, patience=30)
    check("run_baseline нь paper горимд 500/1/30 авна",
          (lambda h: (h["max_epochs"], h["log_step"], h["patience"])
           )(_reg._baseline_hp()) == (500, 1, 30))
    exp_config.set_early_stop_mode("legacy")
    check("run_baseline нь legacy горимд 500/10/30 авна",
          (lambda h: (h["max_epochs"], h["log_step"], h["patience"])
           )(_reg._baseline_hp()) == (500, 10, 30))
    check("plateau_patience: legacy baseline=10, SS=15",
          (exp_config.early_stop_params("baseline")["plateau_patience"],
           exp_config.early_stop_params("mean_teacher")["plateau_patience"])
          == (10, 15))
    _reg._BASELINE_HP.clear(); _reg._BASELINE_HP.update(_saved)

    # ── 8c. training loop policy ─────────────────────────────
    print("\n== 8c. training loop ==")
    load_graphs(pt_dir, None, edge_direction="forward")
    tr_g, te_g = gstore["forward"][:6], gstore["forward"][6:]
    for loop in ("legacy", "unified"):
        exp_config.set_train_loop(loop)
        _reg._BASELINE_HP.update(max_epochs=4, log_step=2, patience=2)
        mdl = build_model("GraphTransformer", tr_g[0]["x"].shape[1],
                          hp, device, "T1_no_weight")
        row = run_baseline("labeled_only", mdl, tr_g, te_g,
                           "T1_no_weight", device, 1, 42, backbone_hp=hp)
        ok_ = np.isfinite(row.get("AUC", float("nan")))
        check(f"train_loop={loop} ажиллана", bool(ok_),
              f"AUC={row.get('AUC')}")
    exp_config.set_train_loop("legacy")

    # ── 8d. policy fingerprint ба хамгаалалт ─────────────────
    print("\n== 8d. policy fingerprint ==")
    fp = exp_config.policy_fingerprint()
    check("fingerprint-д 8 түлхүүр",
          set(fp) == set(exp_config.FINGERPRINT_KEYS), f"{sorted(fp)}")
    check("ижил policy → зөрүүгүй", exp_config.fingerprint_diff(fp) == [])
    bad_fp = dict(fp, lr_source="fixed", early_stop_mode="paper")
    d = exp_config.fingerprint_diff(bad_fp)
    check("зөрсөн policy → 2 зөрүү илэрнэ", len(d) == 2,
          f"{[x[0] for x in d]}")
    check("хуучин fingerprint (түлхүүр дутуу) → алгасна",
          exp_config.fingerprint_diff({"lr_source": fp["lr_source"]}) == [])

    # ── 9. edge_direction_dirs ───────────────────────────────
    print("\n== 9. Хавтасны зохион байгуулалт ==")
    f_dir, _ = edge_direction_dirs(pt_dir, "forward", "global", ())
    check("forward+global+default → GNN_EXP",
          f_dir.endswith(os.path.join("EXP_RESULTS", "GNN_EXP")), f_dir)
    n_dir, _ = edge_direction_dirs(pt_dir, "none", "lofo", ())
    check("none+lofo → EDGE_DIRECTION/none/gt_lofo",
          n_dir.endswith(os.path.join("none", "gt_lofo")), n_dir)
    p_dir, _ = edge_direction_dirs(pt_dir, "forward", "global", ("strict",))
    check("policy зөрвөл тусдаа хавтас", p_dir != f_dir, p_dir)
    try:
        edge_direction_dirs(pt_dir, "diagonal", "global", ())
        check("буруу чиглэл → ValueError", False)
    except ValueError:
        check("буруу чиглэл → ValueError", True)

    # ── 10. match_t1 ─────────────────────────────────────────
    print("\n== 10. match_t1 (B3) ==")
    exp_config.set_edge_weight_hp_mode("match_t1")
    cache = os.path.join(root, "hp_match.json")
    with open(cache, "w", encoding="utf-8") as f:
        json.dump({"backbone": {"GraphTransformer":
                                {"T1_no_weight": dict(hp, hidden=256)}},
                   "ss": {}}, f)
    b, s = run_inner_cv(
        model_names=["GraphTransformer"], method_names=[],
        search_graphs=gstore["forward"], device=device,
        variant_names=["T1_no_weight", "T2_attr_weight", "T3_gt_weight"],
        n_backbone_trials=1, n_ss_trials=1, seed=42, hp_cache_path=cache)
    check("match_t1: T2 HP = T1 HP",
          b["GraphTransformer"]["T2_attr_weight"]["hidden"] == 256)
    check("match_t1: T3 HP = T1 HP",
          b["GraphTransformer"]["T3_gt_weight"]["hidden"] == 256)
    exp_config.set_edge_weight_hp_mode("per_variant")

    shutil.rmtree(root, ignore_errors=True)
    print(f"\n{'='*60}")
    print(f"  OK: {len(OK)}   FAIL: {len(FAIL)}")
    if FAIL:
        for f in FAIL:
            print(f"   ✗ {f}")
        sys.exit(1)
    print("  Бүх шалгалт давлаа.")


if __name__ == "__main__":
    main()
