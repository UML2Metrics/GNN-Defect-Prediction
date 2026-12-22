"""
run_ml_dl.py
============
Tabular ML/DL baselines under the same project-aware 10-fold protocol
as the GNN experiments.

  Classifiers : RF, ET, XGBoost, MLP, TabNet, TabM
  Conditions  : EXP1  Feature-only        66 OOD metrics of each labeled class
                EXP2  Topology-augmented  66 metrics + 5 structural features
                      (out-degree, and in-degree per relation type:
                       Generalization, Realization, Association, Dependency)

Hyperparameters are tuned once per (classifier, condition) with Optuna
(20 trials) on the tuning subset (all folds except INNER_FOLDS_SKIP), and
the selected configuration is used in every outer fold.  Each trial is
scored by validation AUC on an inner split of the tuning subset:

  --inner-split node     (default, as reported) 3-fold stratified split of
                         the labeled nodes; does not group by project.
  --inner-split project  one project-level hold-out, built with the same rule
                         as the GNN tuner (data_utils.split_val: families
                         sorted, shuffled with the seed, whole families added
                         until they hold 15% of the labeled nodes).  Results then go to
                         EXP_RESULTS/ML_DL_EXP_project so the two runs never
                         share a cache.

Class imbalance: RF/ET use sample weights w_i = n / (2 n_{y_i}); XGBoost
uses scale_pos_weight = n0 / n1 (recomputed on each outer training fold);
MLP, TabNet and TabM use class-weighted cross-entropy.

Usage:
  python run_ml_dl.py --pt-dir DATA/pt_data_type --fold-json DATA/fold_design_10fold.json
  python run_ml_dl.py --help

Outputs (<out-dir>/EXP_RESULTS/ML_DL_EXP):
  ml_dl_results_partial.csv   resume file, one row per (fold, model, exp)
  ml_dl_results_final.csv     all rows
  ml_dl_results_summary.csv   fold mean +/- 95% CI per (model, exp)
  ml_dl_hp_cache.json         tuned hyperparameters, key "<model>_exp<k>"
  run_config.json             provenance
"""

import argparse
import json
import os
import platform
import signal
import time
import traceback
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import optuna

from data.data_utils import (load_graphs, load_feat_names, load_fold_design,
                             evaluate, ci95, split_val)
from cv.outer_cv import _append_row
from models.registry_ml_dl import build_ml_dl_model, suggest_ml_dl_hp

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

RUN_MODELS       = ["RF", "ET", "XGBoost", "MLP", "TabNet", "TabM"]
RUN_EXPS         = [1, 2]
SEED             = 42
N_INNER_TRIALS   = 20
N_INNER_FOLDS    = 3
INNER_FOLDS_SKIP = [1, 2]          # same tuning subset as the GNN experiments
INNER_SPLIT      = "node"          # "node" (reported) | "project" (as the GNN tuner)
VAL_RATIO        = 0.15            # project split: share of labeled nodes held out
DL_OUTER_EPOCHS  = 200             # TabNet / TabM in the outer folds
DL_OUTER_PATIENCE = 20

METRICS = ["AUC", "F1_binary", "F1_macro", "Recall", "Precision",
           "Accuracy", "MCC"]


# ══════════════════════════════════════════════════════════════
# FEATURES
# ══════════════════════════════════════════════════════════════

def sample_weight(y: np.ndarray) -> np.ndarray:
    """w_i = n / (2 n_{y_i}), same as sklearn's 'balanced'."""
    n1, n0 = max((y == 1).sum(), 1), max((y == 0).sum(), 1)
    return np.where(y == 1, len(y) / (2.0 * n1),
                    len(y) / (2.0 * n0)).astype(np.float32)


def degree_features(g: dict) -> np.ndarray:
    """
    [N, 5]: out-degree, then in-degree per relation type
    (0 Generalization, 1 Realization, 2 Association, 3 Dependency).
    Total in-degree is their sum, so it is not added separately.
    """
    n = g["n_nodes"]
    src, dst = g["edge_index"].numpy()
    et = g["edge_type"].numpy()
    out = np.zeros((n, 5), dtype=np.float32)
    np.add.at(out[:, 0], src, 1.0)
    ok = (et >= 0) & (et <= 3)
    np.add.at(out, (dst[ok], 1 + et[ok]), 1.0)
    return out


def prepare_xy(graphs: list[dict], exp_id: int):
    """Labeled nodes ({0, 1}) only; EXP2 appends the 5 structural features."""
    xs, ys = [], []
    for g in graphs:
        x, y = g["x"].numpy(), g["y"].numpy()
        feat = x if exp_id == 1 else np.concatenate([x, degree_features(g)], axis=1)
        idx = np.where(g["labeled_mask"].numpy() & ((y == 0) | (y == 1)))[0]
        xs.append(feat[idx])
        ys.append(y[idx])
    return np.concatenate(xs), np.concatenate(ys)


def pos_weight(y: np.ndarray) -> float:
    return float(max((y == 0).sum(), 1)) / float(max((y == 1).sum(), 1))


def fit_model(name: str, hp: dict, X: np.ndarray, y: np.ndarray,
              spw: float | None = None):
    """
    Build and fit one classifier with its class-imbalance handling.
    XGBoost: scale_pos_weight = spw if given, else n0/n1 of y.
    """
    hp = dict(hp)
    if name == "XGBoost":
        hp["scale_pos_weight"] = pos_weight(y) if spw is None else spw
    m = build_ml_dl_model(name, X.shape[1], hp)
    if name in ("RF", "ET"):
        m.fit(X, y, sample_weight=sample_weight(y))
    else:
        m.fit(X, y)
    return m


# ══════════════════════════════════════════════════════════════
# TUNING
# ══════════════════════════════════════════════════════════════

def _inner_splits(search_graphs, exp_id, seed, mode):
    """
    Inner (train, validation) pairs for tuning, plus the tuning subset's X, y.
    node   : StratifiedKFold(3) over labeled nodes (reported protocol).
    project: one hold-out of whole projects, identical to the GNN tuner.
    """
    X, y = prepare_xy(search_graphs, exp_id)
    if mode == "node":
        skf = StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=seed)
        return X, y, [(X[tr], y[tr], X[va], y[va]) for tr, va in skf.split(X, y)]
    tr_g, va_g = split_val(search_graphs, VAL_RATIO, seed)
    Xtr, ytr = prepare_xy(tr_g, exp_id)
    Xva, yva = prepare_xy(va_g, exp_id)
    print(f"  [inner] project hold-out: {len(va_g)} graphs, "
          f"{len(yva)} labeled nodes ({len(yva) / max(len(y), 1):.1%})")
    return X, y, [(Xtr, ytr, Xva, yva)]


def tune(name: str, X: np.ndarray, y: np.ndarray, splits, n_trials: int,
         seed: int) -> dict:
    """Optuna TPE, maximizing mean validation AUC over the inner split(s)."""
    # As in the reported runs, XGBoost uses the n0/n1 ratio of the whole
    # tuning subset in every inner split (outer folds recompute it).
    spw = pos_weight(y) if name == "XGBoost" else None

    def objective(trial):
        hp = suggest_ml_dl_hp(trial, name)
        scores = []
        for xtr, ytr, xva, yva in splits:
            sc = StandardScaler()
            xtr, xva = sc.fit_transform(xtr), sc.transform(xva)
            try:
                m = fit_model(name, hp, xtr, ytr, spw)
                prob = m.predict_proba(xva)[:, 1]
                scores.append(roc_auc_score(yva, prob)
                              if len(np.unique(yva)) == 2 else 0.5)
            except Exception as e:                       # keep the study alive
                print(f"  [trial warn] {name}: {e}")
                scores.append(0.0)
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params


def tune_all(models, exps, search_graphs, cache, cache_path, n_trials, seed,
             mode="node"):
    for exp_id in exps:
        X, y, splits = None, None, None
        for name in models:
            key = f"{name}_exp{exp_id}"
            if key in cache:
                print(f"[tune] {key}: cached {cache[key]}")
                continue
            if splits is None:
                X, y, splits = _inner_splits(search_graphs, exp_id, seed, mode)
            print(f"[tune] {key}: {n_trials} trials on {len(y)} labeled nodes "
                  f"({mode} split) ...")
            best = tune(name, X, y, splits, n_trials, seed)
            if name == "XGBoost":                        # recorded for reference
                best["scale_pos_weight"] = pos_weight(y)
            cache[key] = best
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(cache, f, indent=2)
            print(f"[tune] {key}: {best}")
    return cache


# ══════════════════════════════════════════════════════════════
# OUTER FOLDS
# ══════════════════════════════════════════════════════════════

def run_fold(fold_id, name, exp_id, hp, train_g, test_g):
    t0 = time.time()
    X_tr, y_tr = prepare_xy(train_g, exp_id)
    X_te, y_te = prepare_xy(test_g, exp_id)
    if len(y_tr) == 0 or len(y_te) == 0:
        return None
    sc = StandardScaler()                                # fit on training fold only
    X_tr, X_te = sc.fit_transform(X_tr), sc.transform(X_te)
    hp = dict(hp)
    if name in ("TabNet", "TabM"):
        hp["max_epochs"], hp["patience"] = DL_OUTER_EPOCHS, DL_OUTER_PATIENCE
    m = fit_model(name, hp, X_tr, y_tr)
    prob = m.predict_proba(X_te)[:, 1]
    met = evaluate(y_te, m.predict(X_te), prob)
    return {"model": name, "exp": f"EXP{exp_id}", "fold": fold_id,
            "N_train": int(len(y_tr)), "N_test": int(len(y_te)),
            "elapsed": round(time.time() - t0, 1), **met}


def load_done(partial_csv):
    if not os.path.exists(partial_csv):
        return set(), []
    df = pd.read_csv(partial_csv, on_bad_lines="skip").dropna(subset=["fold", "model", "exp"])
    for c in METRICS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    rows = df.to_dict("records")
    print(f"[resume] {len(rows)} rows")
    return {(int(r["fold"]), r["model"], r["exp"]) for r in rows}, rows


def summarize(rows, result_dir):
    df = pd.DataFrame(rows)
    for c in METRICS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df.to_csv(os.path.join(result_dir, "ml_dl_results_final.csv"), index=False)
    out = []
    for (model, exp), grp in df.groupby(["model", "exp"]):
        r = {"model": model, "exp": exp, "n_folds": int(grp["fold"].nunique())}
        for c in METRICS:
            if c in grp.columns:
                v = grp.groupby("fold")[c].mean().dropna().values
                if len(v):
                    r[f"{c}_mean"] = round(float(np.mean(v)), 4)
                    r[f"{c}_std"] = round(float(np.std(v)), 4)
                    r[f"{c}_ci95"] = round(ci95(v), 4)
        out.append(r)
    s = pd.DataFrame(out)
    s.to_csv(os.path.join(result_dir, "ml_dl_results_summary.csv"), index=False)
    print(f"\n  {'Model':<9} {'EXP':<5} {'AUC':>7} {'±':>6} {'F1m':>7} {'MCC':>7} {'n':>3}")
    for _, r in s.iterrows():
        print(f"  {r['model']:<9} {r['exp']:<5} {r.get('AUC_mean', np.nan):7.4f} "
              f"{r.get('AUC_ci95', np.nan):6.4f} {r.get('F1_macro_mean', np.nan):7.4f} "
              f"{r.get('MCC_mean', np.nan):7.4f} {int(r['n_folds']):3d}")
    print(f"\n[Saved] {result_dir}")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Tabular ML/DL baselines (EXP1, EXP2).")
    ap.add_argument("--pt-dir", required=True)
    ap.add_argument("--fold-json", required=True)
    ap.add_argument("--out-dir", default=None,
                    help="results root (default: --pt-dir); results go to <out-dir>/EXP_RESULTS/ML_DL_EXP")
    ap.add_argument("--models", nargs="+", default=RUN_MODELS, choices=RUN_MODELS)
    ap.add_argument("--exps", nargs="+", type=int, default=RUN_EXPS, choices=[1, 2])
    ap.add_argument("--trials", type=int, default=N_INNER_TRIALS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--inner-split", choices=["node", "project"], default=INNER_SPLIT,
                    help="tuning split: node = 3-fold stratified over labeled nodes "
                         "(reported); project = project-level hold-out as in the GNN tuner")
    ap.add_argument("--folds", nargs="+", type=int, default=None,
                    help="run only these outer folds (default: all)")
    ap.add_argument("--top-features", type=int, default=0)
    ap.add_argument("--feat-csv", default=None)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    sub = "ML_DL_EXP" if a.inner_split == "node" else "ML_DL_EXP_project"
    result_dir = os.path.join(a.out_dir or a.pt_dir, "EXP_RESULTS", sub)
    os.makedirs(result_dir, exist_ok=True)

    feat_names = load_feat_names(a.feat_csv, a.top_features) if a.top_features else None
    folds = load_fold_design(a.fold_json)
    graphs = load_graphs(a.pt_dir, feat_names)
    print(f"Graphs: {len(graphs)}  Folds: {len(folds)}  Models: {a.models}  EXPs: {a.exps}")

    cfg = {"models": a.models, "exps": a.exps, "trials": a.trials, "seed": a.seed,
           "inner_folds": N_INNER_FOLDS, "inner_folds_skip": INNER_FOLDS_SKIP,
           "dl_outer_epochs": DL_OUTER_EPOCHS, "dl_outer_patience": DL_OUTER_PATIENCE,
           "tuning_metric": "AUC",
           "inner_split": ("node-level StratifiedKFold(3)" if a.inner_split == "node"
                           else f"project-level hold-out ({VAL_RATIO:.0%}, GNN tuner rule)"),
           "python": platform.python_version(), "torch": torch.__version__}
    with open(os.path.join(result_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    partial = os.path.join(result_dir, "ml_dl_results_partial.csv")
    cache_path = os.path.join(result_dir, "ml_dl_hp_cache.json")
    done, rows = load_done(partial)
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)

    search_fams = {fam for fi, fv in folds.items() if fi not in INNER_FOLDS_SKIP
                   for fam in fv["families"]}
    search = [g for g in graphs if g["family"] in search_fams]
    print(f"[tune] subset: {len(search)} graphs (folds {INNER_FOLDS_SKIP} excluded)")
    cache = tune_all(a.models, a.exps, search, cache, cache_path, a.trials, a.seed,
                     a.inner_split)

    stop = [False]
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))

    for fid in (a.folds or sorted(folds)):
        if stop[0]:
            break
        test_fams = set(folds[fid]["families"])
        train_fams = {fam for fi, fv in folds.items() if fi != fid
                      for fam in fv["families"]}
        test_g = [g for g in graphs if g["family"] in test_fams]
        train_g = [g for g in graphs if g["family"] in train_fams]
        print(f"\nFOLD {fid}: train={len(train_g)} test={len(test_g)}")
        for name in a.models:
            for exp_id in a.exps:
                key = (fid, name, f"EXP{exp_id}")
                if key in done or stop[0]:
                    continue
                try:
                    row = run_fold(fid, name, exp_id, cache.get(f"{name}_exp{exp_id}", {}),
                                   train_g, test_g)
                except Exception as e:
                    print(f"  {name} EXP{exp_id}: ERROR {e}")
                    traceback.print_exc()
                    continue
                if row is None:
                    continue
                print(f"  {name:<8} EXP{exp_id}  AUC={row['AUC']:.4f}  "
                      f"F1m={row['F1_macro']:.4f}  MCC={row['MCC']:.4f}  [{row['elapsed']}s]")
                rows.append(row)
                done.add(key)
                _append_row(partial, row)

    if rows:
        summarize(rows, result_dir)
    if stop[0]:
        print("Interrupted; rerun the same command to resume.")


if __name__ == "__main__":
    main()
