# Semi-supervised defect prediction from UML class diagrams with GNNs

Training and evaluation code for

> L. Tsoodol, B. Battulga, Ts. Erdenebaatar, B. Erdenebaatar, J. Rentsendorj, O. Namsrai, N. Bold.
> *Semi-supervised Defect Prediction from Reverse-Engineered UML Class Diagrams using Graph Neural Networks.*
> IEEE Access, 2026.

The repository runs every model comparison reported in the paper:

| Script | Experiment | Paper |
|---|---|---|
| `run_gnn.py` | 4 GNN architectures × 5 labeling strategies × edge-weight variants (300 runs) | RQ1–RQ3, Tables 3–4, A1–A2 |
| `run_ml_dl.py` | 6 tabular classifiers, Feature-only and Topology-augmented | RQ4, Tables 5, A3 |
| `analyze_stats.py` | Wilcoxon signed-rank (exact), Holm, matched-pairs rank-biserial, Friedman/Nemenyi | Tables 3–5, Fig. 3 |
| `analyze_edge_attention.py` | mean TransformerConv attention per relation type | Fig. 5, attention constants |

The dataset and the metric-extraction toolchain are released separately:

* Dataset: Zenodo, [doi:10.5281/zenodo.20507064](https://doi.org/10.5281/zenodo.20507064)
* Extraction toolchain: [UML2Metrics/Graph-Metric-Extraction-Tools](https://github.com/UML2Metrics/Graph-Metric-Extraction-Tools)

---

## 1. Installation

Python 3.10 or newer. A CUDA GPU is recommended for the GNN experiments; everything also runs on CPU.

```bash
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install torch                   # pick the build for your CUDA version: https://pytorch.org
pip install -r requirements.txt
```

Check the installation on synthetic data (no dataset needed, about 5 minutes on CPU):

```bash
python tests/smoke_test.py          # expect "OK: 92   FAIL: 0"
```

## 2. Data

### 2.1 Graphs

`--pt-dir` is a directory with one PyTorch Geometric `Data` object per project release, saved as `<project>.pt` (subdirectories are searched as well). Each object holds:

| Attribute | Shape | Content |
|---|---|---|
| `x` | `[N, 66]` | the 66 object-oriented design metrics of each class or interface |
| `y` | `[N]` | `1` defective, `0` clean, `-1` unlabeled |
| `edge_index` | `[2, E]` | directed relations, source → target as extracted from the XMI |
| `edge_type` | `[E]` | `0` Generalization, `1` Realization, `2` Association, `3` Dependency |
| `edge_count` | `[E]` | number of occurrences of the relation (used by the frequency-weighted variant) |
| `feature_names` | list | optional, needed only with `--top-features` |

The `.pt` files are produced from the released node and edge CSV files by the extraction toolchain.

### 2.2 Project groups and folds

All releases of a system form one *project group* (family). The family is taken from the file name by cutting at the first `-<digit>` or `_<digit>`, e.g. `ant-1.7.pt` → `ant`, `Eclipse_3.1.pt` → `Eclipse`.

`--fold-json` assigns families to the ten outer folds:

```json
{"folds": {"1":  {"families": ["<family>"]},
           "2":  {"families": ["<family>"]},
           "3":  {"families": ["<family>", "<family>", "..."]},
           "10": {"families": ["..."]}}}
```

Folds 1 and 2 hold the two largest project groups (Eclipse and Elasticsearch) and are excluded from hyperparameter tuning (`INNER_FOLDS_SKIP = [1, 2]`); the tuning subset is the project groups of folds 3–10.

The fold assignment and the tuned hyperparameters of the reported runs are in `configs/`:

| File | Use |
|---|---|
| `configs/fold_design_10fold.json` | pass to `--fold-json` |
| `configs/hp_best.json` | copy to `<out-dir>/EXP_RESULTS/GNN_EXP/` to skip GNN tuning |
| `configs/ml_dl_hp_cache.json` | copy to `<out-dir>/EXP_RESULTS/ML_DL_EXP/` to skip tabular tuning |

## 3. Running the experiments

The defaults of every script reproduce the reported setting (Section 5). Results go to `<out-dir>/EXP_RESULTS/`; `--out-dir` defaults to `--pt-dir`.

```bash
DATA=/path/to/dataset

# GNN experiments: 4 x 5 x T1 for all architectures, plus T2/T3 for GraphTransformer
python run_gnn.py   --pt-dir $DATA/pt_data_type --fold-json configs/fold_design_10fold.json

# Tabular baselines: RF, ET, XGBoost, MLP, TabNet, TabM under EXP1 and EXP2
python run_ml_dl.py --pt-dir $DATA/pt_data_type --fold-json configs/fold_design_10fold.json

# Statistics on the per-fold results
python analyze_stats.py --csv $DATA/pt_data_type/EXP_RESULTS/GNN_EXP/results_final.csv --out stats_out

# Optional analyses
python analyze_edge_attention.py  --pt-dir $DATA/pt_data_type --fold-json configs/fold_design_10fold.json
python analyze_graph_structure.py --pt-dir $DATA/pt_data_type --out graph_stats
```

Only GraphTransformer reads edge features, so the T2/T3 edge-weight variants are run for GraphTransformer alone; GraphSAGE, RGCN and GIN would give identical results under all three variants and are run with T1 only (20 + 10 = 30 GNN configurations per fold and seed).

Each script first tunes hyperparameters once on the tuning subset, saves them, and then trains every configuration on each outer fold. Both steps resume: `hp_best.json` / `ml_dl_hp_cache.json` are reused when present, and finished rows in `*_partial.csv` are skipped. Interrupting with Ctrl+C finishes the current run and stops; rerun the same command to continue.

**To reuse the reported hyperparameters** instead of tuning again, copy `configs/hp_best.json` and `configs/ml_dl_hp_cache.json` into the results directories (Section 2.2) before the first run:

```bash
mkdir -p $DATA/pt_data_type/EXP_RESULTS/GNN_EXP $DATA/pt_data_type/EXP_RESULTS/ML_DL_EXP
cp configs/hp_best.json        $DATA/pt_data_type/EXP_RESULTS/GNN_EXP/
cp configs/ml_dl_hp_cache.json $DATA/pt_data_type/EXP_RESULTS/ML_DL_EXP/
```

Useful options (`--help` lists all):

```bash
python run_gnn.py ... --models GraphTransformer --methods labeled_only zero_label
python run_gnn.py ... --variants T1_no_weight          # skip the weighted variants
python run_gnn.py ... --seeds 42 7 1337 2026 31337     # several seeds; keep 42 first
python run_ml_dl.py ... --models ET XGBoost --exps 1
python run_ml_dl.py ... --folds 3 4                    # selected outer folds only
python run_ml_dl.py ... --inner-split project          # tune on a project-level hold-out, as the GNNs
```

### 3.1 Outputs

`run_gnn.py` → `EXP_RESULTS/GNN_EXP/`

| File | Content |
|---|---|
| `results_partial.csv` | one row per (fold, model, method, variant, seed); used for resuming |
| `results_final.csv` | all rows, the input for `analyze_stats.py` |
| `results_summary.csv` | fold mean, SD and 95% CI (t-distribution) per configuration |
| `results_by_fold.csv` | per-fold values |
| `hp_best.json` | tuned hyperparameters, `{"backbone": {model: {variant: hp}}, "ss": {method: {model: {variant: hp}}}}` |
| `run_config.json` | settings, policy fingerprint, library versions |
| `graph_reach_stats.csv` | isolated nodes and nodes without incoming edges, per project |

`run_ml_dl.py` → `EXP_RESULTS/ML_DL_EXP/`: `ml_dl_results_partial.csv`, `ml_dl_results_final.csv`, `ml_dl_results_summary.csv`, `ml_dl_hp_cache.json` (keys `<model>_exp1`, `<model>_exp2`), `run_config.json`.

`analyze_stats.py` → `--out`: `pairwise_holm.csv` (all paired tests with family, raw and Holm p, rank-biserial r), `nemenyi_<direction>_<metric>.json`, `summary.json`.

Metrics in every result file: `AUC`, `F1_macro`, `MCC`, `Recall`, `Precision`, `F1_binary`, `Accuracy`. Threshold-dependent metrics use the rule p ≥ 0.5.

### 3.2 Runtime

On one GPU, the 300 GNN runs take most of the time (GraphTransformer and RGCN on the largest projects dominate). The tabular baselines take far less, apart from TabNet and TabM tuning on CPU.

## 4. Names in the paper and in the code

| Paper | Code |
|---|---|
| Labeled-Only | `labeled_only` |
| Negative Labeling | `zero_label` |
| Iterative Pseudo-Labeling | `iterative_pseudo` |
| Mean Teacher | `mean_teacher` |
| Label Propagation | `label_propagation` |
| **T1** unweighted | `T1_no_weight` |
| **T2** attention-weighted | **`T3_gt_weight`** |
| **T3** frequency-weighted | **`T2_attr_weight`** |
| Feature-only | `EXP1` |
| Topology-augmented | `EXP2` |

The code names of the two weighted variants are swapped relative to the paper. They are kept unchanged so that existing `hp_best.json` files and result CSVs stay valid; map them with the table above when reading results.

Edge features passed to the GNNs: T1 is the one-hot relation type `[E, 4]`; the weighted variants append one scalar weight, `[E, 5]`.

* `T3_gt_weight` (paper T2): the weight of an edge is the mean attention of its relation type, `GT_WEIGHTS_BY_ID` in `data/data_utils.py` (Generalization 0.182, Realization 0.232, Association 0.213, Dependency 0.098). The constants come from `analyze_edge_attention.py` averaged over all ten folds (`--gt-weight-mode global`); `lofo` re-derives them per fold from the other nine folds.
* `T2_attr_weight` (paper T3): `w = w_min + (w_max − w_min) · log(1+c) / log(1+c_max)`, where `c` is `edge_count` and `c_max` the largest count of that relation type in the project. The bounds `(w_min, w_max)` are set in `WEIGHT_CONFIG` in `data/data_utils.py`: Generalization (0.67, 0.67), Realization (1.0, 1.0), Association (0.85, 0.95), Dependency (0.10, 0.25).

## 5. Reported setting (defaults)

| Setting | Value | Where |
|---|---|---|
| GNN optimizer | Adam, learning rate 0.005, weight decay 5×10⁻⁴, ReduceLROnPlateau (factor 0.5) on training loss | `exp_config.py` |
| Gradient clipping | max norm 1.0 | `methods/` |
| Class weights (GNN) | `w_c = n / (2 n_c)` over the labeled nodes of each graph | `methods/base_method.py` |
| Labeled-Only, Negative Labeling | ≤ 500 epochs; training loss checked every 10 epochs, stop after 30 checks without improvement; one optimizer step per epoch (gradients accumulated over graphs), no mixed precision | `exp_config.LEGACY_EARLY_STOP` |
| Mean Teacher, Label Propagation | ≤ 500 epochs; checked every 5 epochs, stop after 10 checks; one step per graph, mixed precision on GPU | same |
| Iterative Pseudo-Labeling | 50 pre-training epochs on labeled nodes, then three iterations of ≤ 200 epochs with rising thresholds | `methods/iterative_pseudo.py` |
| Mean Teacher | EMA of student weights, updated once per epoch; consistency weight ramped up over the first 10% of epochs | `methods/mean_teacher.py` |
| Label Propagation | `f ← α S f + (1−α) y`, α = 0.7, labeled nodes clamped each iteration, `S` with self-loops normalized by weighted out-degree | `data/data_utils.py`, `methods/label_propagation.py` |
| GNN tuning | backbone: Optuna TPE, 20 trials, validation AUC under Labeled-Only on a family-disjoint 15% hold-out of the tuning subset; strategy HP: 15 random-search trials | `tuning/` |
| Edge direction | forward (as extracted) | `--directions` |
| Seed | 42, set inside each training call | `--seed-policy legacy` |
| Tabular tuning | Optuna TPE, 20 trials, mean validation AUC on a 3-fold stratified split of the labeled nodes of the tuning subset | `run_ml_dl.py` |
| Tabular class imbalance | RF/ET sample weights `n / (2 n_c)`; XGBoost `scale_pos_weight = n0/n1` per outer fold; MLP/TabNet/TabM class-weighted loss | `run_ml_dl.py` |
| Deep tabular training | ≤ 200 epochs, early stopping on validation loss (patience 20), stratified 20% validation split of the training fold | `models/ml_dl_models.py` |
| Feature scaling | `StandardScaler` fitted on the training graphs of each outer fold | `data/scaling.py` |

Hyperparameter tuning is done once, outside the outer loop, and the selected configuration is used in every fold. It is not nested cross-validation.

### 5.1 Alternative settings

The following switches change the training behaviour. Any non-default choice writes to a separate results directory (e.g. `EXP_RESULTS/EDGE_DIRECTION/fwd/gt_global__lrtuned`), and a resumed run stops if its settings differ from the stored `run_config.json`, so results of different settings are never mixed.

| Option | Choices (default first) | Effect |
|---|---|---|
| `--lr-source` | `fixed`, `tuned` | `tuned` trains with the `lr` value sampled during tuning |
| `--early-stop` | `legacy`, `paper` | `paper`: every strategy checks the loss each epoch, patience 30, ≤ 500 epochs |
| `--train-loop` | `legacy`, `unified` | `unified`: Labeled-Only and Negative Labeling also take one step per graph with mixed precision |
| `--seed-policy` | `legacy`, `strict` | `strict`: seed set before model construction, derived per run; add `--deterministic` for cuDNN determinism |
| `--edge-weight-hp` | `per_variant`, `match_t1` | `match_t1`: T2/T3 reuse the T1 backbone hyperparameters |
| `--gt-weight-mode` | `global`, `lofo`, `own` | source of the attention constants (`lofo`/`own` need `analyze_edge_attention.py` output) |
| `--ip-best-state` | `legacy`, `fixed` | see Section 6 |
| `--directions` | `forward`, `reversed`, `bi`, `none` | edge-direction ablation; `--direction-hp reuse` copies the forward `hp_best.json` |
| `--optuna-ss` | off | tune strategy hyperparameters with Optuna and SQLite instead of random search |
| `--inner-split` (`run_ml_dl.py`) | `node`, `project` | `project`: tabular tuning uses one project-level hold-out built with the GNN tuner's rule (`data_utils.split_val`, 15% of labeled nodes, whole projects); results go to `EXP_RESULTS/ML_DL_EXP_project` |

## 6. Known limitations

These describe the code as it produced the reported results. They are kept so that the results reproduce; the switches in 5.1 give the alternatives.

1. **Learning rate.** The backbone search samples a learning rate, but training uses the fixed value 0.005 (`--lr-source fixed`). The sampled value is stored in `hp_best.json` and has no effect.
2. **Iterative Pseudo-Labeling, best-state tracking.** In each pseudo-label iteration the best-state tracker starts at −1.0 and is compared with the negative *summed* training loss over all training graphs. That value is almost always below −1.0, so the best state is not updated during the iterations and the model returned is the pre-training state. `--ip-best-state fixed` starts the tracker at −∞; it changes the Iterative Pseudo-Labeling results.
3. **Training budgets differ between strategies** (Section 5): the baselines and the semi-supervised strategies use different check intervals, patience and optimizer-step schedules. `--early-stop paper --train-loop unified` puts all five on one schedule.
4. **Tabular tuning split.** In the reported setting the inner split of `run_ml_dl.py` is stratified by class at node level and does not group by project, unlike the family-disjoint hold-out used for the GNNs. Outer test folds are project-disjoint for both. `--inner-split project` tunes the tabular models on the same kind of project-level hold-out as the GNNs.
5. **Tuning hold-out in the reported runs.** The original `split_val` shuffled the project names in set order, which depends on Python's string hashing, so the GNN tuning hold-out differed between processes. The tuned values are stored in `hp_best.json`, so the reported results are reproducible from it; only re-tuning from scratch can select different values. This release sorts the names first, so the same seed now gives the same hold-out.
6. **Attention constants** (`--gt-weight-mode global`) are averaged over all ten folds, including each test fold. `lofo` removes this dependency.
7. **Non-determinism.** With the default seed policy and cuDNN benchmarking, GPU runs are not bit-for-bit repeatable; repeated runs of the same configuration differ by up to about 0.002 AUC for Labeled-Only and Negative Labeling and up to about 0.008 for the semi-supervised strategies. Extra Trees results are deterministic.

The GNN-augmented condition of RQ4 (tabular models trained on GNN pseudo-labels) is not part of this release.

## 7. Repository layout

```
run_gnn.py                 GNN experiments (entry point)
run_ml_dl.py               tabular baselines (entry point)
analyze_stats.py           statistical tests on per-fold results
analyze_edge_attention.py  attention per relation type (Fig. 5)
analyze_graph_structure.py reachability statistics per edge direction
exp_config.py              training policies (optimizer, early stopping, loop, seeds)
data/                      graph loading, edge weights, label-propagation matrix, metrics, scaling
models/                    GNN architectures; tabular classifiers and their search spaces
methods/                   the five labeling strategies
tuning/                    Optuna search for backbone and strategy hyperparameters
cv/                        tuning and outer cross-validation loops, resume logic
tests/                     synthetic fixture and smoke test
configs/                   fold assignment and tuned hyperparameters of the reported runs
```

GNN layers are from PyTorch Geometric: `SAGEConv` (mean aggregation), `FastRGCNConv`, `GINConv` with learnable ε, and `TransformerConv` (Shi et al., 2021), in which edge features are added to the keys and values of the attention. `GAT` is registered in `models/registry.py` but not used in the paper.

## 8. Citation

```bibtex
@article{tsoodol2026semisupervised,
  title   = {Semi-supervised Defect Prediction from Reverse-Engineered UML Class Diagrams using Graph Neural Networks},
  author  = {Tsoodol, Lkhamrolom and Battulga, Batnyam and Erdenebaatar, Tsetsegjargal and Erdenebaatar, Bilguun and Rentsendorj, Javkhlan and Namsrai, Oyun-Erdene and Bold, Naranchimeg},
  journal = {IEEE Access},
  year    = {2026}
}
```

## 9. License

MIT, see `LICENSE`.
