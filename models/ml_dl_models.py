"""
models/ml_dl_models.py
=======================
ML болон DL загваруудын хэрэгжүүлэлт.

Загварууд:
  ML  : XGBoost, RandomForest, ExtraTrees
  DL  : MLP, TabTransformer, TabNet, Mambular

Бүгд sklearn-compatible:  fit(X, y) / predict(X) / predict_proba(X)

DL загварын сонгох үндэслэл (DL_SDP_Chapter3.docx-оос):
  MLP           — Battulga et al.(Array,2025)-д XGBoost-тэй хамт тэргүүлэгч.
                  OOD tabular metric-т шууд тохиромжтой.
  TabTransformer— Huang et al.(2020) column-wise self-attention.
                  SDP-д "бараг судлагдаагүй" (§3.5) → шинэлэг.
  TabNet        — Arik & Pfister(AAAI,2021) sparse sequential attention.
                  Imbalanced өгөгдөлд сайн (Yang et al.2026-д GAN хосолсон зарчимтай).
  Mambular      — Thielmann et al.(arXiv:2408.06291, 2024).
                  Feature тус бүрийг token болгон SSM-ээр боловсруулдаг.
                  FT-Transformer-тай шууд харьцуулагдах ба OOD метрик хоорондын
                  хамаарлыг дараалал болгон сурах давуу талтай.

CNN/LSTM/GRU хасах шалтгаан:
  AST/CFG/токен дарааллын загварууд → tabular OO metric-т тохиромжгүй.

Суулгах:
  pip install mambular
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier


# ══════════════════════════════════════════════════════════════
# PyTorch загваруудад sklearn-compatible wrapper
# ══════════════════════════════════════════════════════════════

class _TorchTabClassifier(BaseEstimator, ClassifierMixin):
    """PyTorch DL загваруудад нийтлэг sklearn wrapper."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_epochs: int = 200,
        patience: int = 20,
        batch_size: int = 64,
        device: str = "auto",
    ):
        self.input_dim    = input_dim
        self.hidden_dim   = hidden_dim
        self.dropout      = dropout
        self.lr           = lr
        self.weight_decay = weight_decay
        self.max_epochs   = max_epochs
        self.patience     = patience
        self.batch_size   = batch_size
        self.device       = device

    def _get_device(self):
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _build_net(self) -> nn.Module:
        raise NotImplementedError

    def _class_weight(self, y: np.ndarray) -> torch.Tensor:
        """Imbalanced-д тохируулсан class weight."""
        classes, counts = np.unique(y, return_counts=True)
        total = len(y)
        w = torch.ones(2, dtype=torch.float32)
        for c, cnt in zip(classes, counts):
            if 0 <= int(c) <= 1:
                w[int(c)] = total / (2.0 * cnt)
        return w

    def fit(self, X: np.ndarray, y: np.ndarray):
        dev = self._get_device()

        # label=-1 хасна (unlabeled)
        valid = (y == 0) | (y == 1)
        X, y  = X[valid], y[valid]

        # Бодит input_dim-г X-аас авна
        self.input_dim = X.shape[1]

        # [ЗАСВАР 1] Validation split 80/20 — GNN-тай адил val loss-оор early stopping.
        # Өмнөх код: train loss-оор early stopping хийдэг байсан тул
        # overfit болж байхад ч сайжирсан гэж үзэж best_state хадгалдаг байсан.
        from sklearn.model_selection import train_test_split
        try:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=42)
        except ValueError:
            # class тоо хангалтгүй бол stratify хийхгүй
            X_tr, X_val, y_tr, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42)

        Xt  = torch.tensor(X_tr,  dtype=torch.float32)
        yt  = torch.tensor(y_tr,  dtype=torch.long)
        Xv  = torch.tensor(X_val, dtype=torch.float32)
        yv  = torch.tensor(y_val, dtype=torch.long)
        cw  = self._class_weight(y_tr).to(dev)

        self.net_ = self._build_net().to(dev)
        opt   = torch.optim.Adam(self.net_.parameters(),
                                 lr=self.lr, weight_decay=self.weight_decay)
        # [ЗАСВАР 2] CosineAnnealingLR → ReduceLROnPlateau.
        # CosineAnnealingLR(T_max=max_epochs)-г early stopping-тай хамт ашиглахад
        # LR schedule-ийн 90%-г хэзээ ч ашиглахгүй байсан.
        # ReduceLROnPlateau нь val loss-д суурилж динамикаар LR буулгадаг —
        # GNN-ийн ReduceLROnPlateau(patience=15)-тай зарчим нийцнэ.
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, patience=max(5, self.patience // 4), factor=0.5)

        loader = DataLoader(TensorDataset(Xt, yt),
                            batch_size=self.batch_size, shuffle=True,
                            drop_last=(len(Xt) > self.batch_size))

        best_val_loss, wait, best_state = float("inf"), 0, None

        for _ in range(self.max_epochs):
            # Train
            self.net_.train()
            for xb, yb in loader:
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad()
                loss = F.cross_entropy(self.net_(xb), yb, weight=cw)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()

            # [ЗАСВАР 1] Val loss тооцоолж early stopping хийнэ
            self.net_.eval()
            with torch.no_grad():
                val_loss = F.cross_entropy(
                    self.net_(Xv.to(dev)), yv.to(dev), weight=cw
                ).item()
            sched.step(val_loss)

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state    = {k: v.cpu().clone()
                                 for k, v in self.net_.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        if best_state:
            self.net_.load_state_dict(best_state)
        self.dev_     = dev
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "net_")
        self.net_.eval()
        with torch.no_grad():
            logits = self.net_(
                torch.tensor(X, dtype=torch.float32).to(self.dev_))
            return torch.softmax(logits, dim=-1).cpu().numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


# ══════════════════════════════════════════════════════════════
# MLP
# ══════════════════════════════════════════════════════════════

class _MLPNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPClassifier(_TorchTabClassifier):
    """MLP — Battulga et al.(2025)-д тэргүүлэгч DL загвар."""

    def _build_net(self):
        return _MLPNet(self.input_dim, self.hidden_dim, self.dropout)


# ══════════════════════════════════════════════════════════════
# TabTransformer
# ══════════════════════════════════════════════════════════════

class _TabTransformerNet(nn.Module):
    """Numerical feature tokenizer + Transformer (FT-Transformer маяг).

    [ТЭМДЭГЛЭЛ] Эх TabTransformer (Huang et al. 2020) нь ЗӨВХӨН categorical
    feature-г Transformer-д оруулж, numerical-г шууд concat хийдэг.
    Гэвч энэхүү судалгааны өгөгдөл бүхэлдээ numerical (66 OO метрик) тул
    "categorical-only Transformer" зарчим хэрэгжих боломжгүй —
    numerical-only тохиолдолд TabTransformer degenerate болж зүгээр MLP
    болдог. Тиймээс бүх numerical feature-г token болгон embed хийж
    Transformer-д оруулсан нь FT-Transformer (Gorishniy et al. 2021)-ийн
    зарчим. Энэ нь numerical tabular-д Transformer хэрэглэх стандарт арга."""

    def __init__(self, input_dim: int, hidden_dim: int,
                 n_heads: int, n_layers: int, dropout: float):
        super().__init__()
        self.col_emb = nn.Linear(1, hidden_dim)
        # [ЗАСВАР 3] Learnable positional encoding нэмэв.
        # Өмнөх код: PE байхгүй тул Transformer column ordering мэдэгдэхгүй байсан.
        # Huang et al.(2020): column-wise learnable embedding нэмдэг.
        self.pos_emb = nn.Parameter(torch.randn(1, input_dim, hidden_dim) * 0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.col_emb(x.unsqueeze(-1))   # [B, D, H]
        x = x + self.pos_emb                # [B, D, H] + [1, D, H]
        x = self.norm(self.transformer(x))  # [B, D, H]
        return self.head(x.reshape(x.size(0), -1))


class TabTransformerClassifier(_TorchTabClassifier):
    """TabTransformer — column-wise self-attention."""

    def __init__(self, input_dim: int, hidden_dim: int = 64,
                 n_heads: int = 4, n_layers: int = 2,
                 dropout: float = 0.1, lr: float = 1e-3,
                 weight_decay: float = 1e-4, max_epochs: int = 200,
                 patience: int = 20, batch_size: int = 64,
                 device: str = "auto"):
        super().__init__(input_dim, hidden_dim, dropout, lr, weight_decay,
                         max_epochs, patience, batch_size, device)
        self.n_heads  = n_heads
        self.n_layers = n_layers

    def _build_net(self):
        return _TabTransformerNet(self.input_dim, self.hidden_dim,
                                  self.n_heads, self.n_layers, self.dropout)


# ══════════════════════════════════════════════════════════════
# TabNet  (Arik & Pfister, AAAI 2021)
# ══════════════════════════════════════════════════════════════
#
# Суулгах: pip install pytorch-tabnet
#
# [ЗАСВАР] Гар хийсэн хялбарчилсан хувилбарыг paper-ийн бодит
# хэрэгжүүлэлт болох pytorch-tabnet library-аар орлуулав.
# Өмнөх код: sparsemax биш sigmoid, GLU биш GELU ашигладаг байсан тул
# TabNet-ийн гол онцлог (sparse feature selection) алдагдсан байв.
# pytorch-tabnet нь sparsemax, GLU feature transformer, ghost BN зэрэг
# бүх бүрэлдэхүүнийг paper-ийн дагуу хэрэгжүүлсэн.

try:
    from pytorch_tabnet.tab_model import TabNetClassifier as _TabNetBase  # type: ignore[import]
    _TABNET_AVAILABLE = True
except (ImportError, Exception):
    # ImportError: суулгаагүй
    # Exception: Windows DLL load failed, CUDA incompatibility гэх мэт
    _TabNetBase = None
    _TABNET_AVAILABLE = False


class TabNetClassifier(BaseEstimator, ClassifierMixin):
    """
    TabNet — Arik & Pfister(AAAI,2021) sparse sequential attention.

    pytorch-tabnet library-ийн бодит хэрэгжүүлэлтийг энэхүү судалгааны
    pipeline-д нийцүүлсэн sklearn wrapper.

    Параметрүүд (paper нэршил)
    -----------
    n_d, n_a : decision/attention dimension (paper: n_d = n_a)
    n_steps  : decision step тоо
    gamma    : feature reuse-г хянах relaxation parameter (paper default 1.3)
    lr, max_epochs, patience, batch_size : сургалтын тохиргоо

    Тэмдэглэл
    ---------
    · label=-1 (шошгогүй) автоматаар хасагдана.
    · class imbalance-д weights={0:w0, 1:w1} дамжуулна.
    """

    def __init__(self, input_dim: int, n_d: int = 32, n_a: int = 32,
                 n_steps: int = 3, dropout: float = 0.1,
                 gamma: float = 1.5,
                 lr: float = 2e-3, weight_decay: float = 1e-5,
                 max_epochs: int = 200, patience: int = 20,
                 batch_size: int = 64, device: str = "auto"):
        self.input_dim    = input_dim
        self.n_d          = n_d
        self.n_a          = n_a
        self.n_steps      = n_steps
        self.dropout      = dropout
        self.gamma        = gamma
        self.lr           = lr
        self.weight_decay = weight_decay
        self.max_epochs   = max_epochs
        self.patience     = patience
        self.batch_size   = batch_size
        self.device       = device

    @staticmethod
    def _check_available():
        if not _TABNET_AVAILABLE:
            raise ImportError(
                "TabNetClassifier ашиглахын тулд pytorch-tabnet суулгана уу:\n"
                "    pip install pytorch-tabnet"
            )

    def _get_device(self):
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def fit(self, X: np.ndarray, y: np.ndarray):
        self._check_available()

        # label=-1 хасна
        valid = (y == 0) | (y == 1)
        X_fit = X[valid].astype(np.float32)
        y_fit = y[valid].astype(np.int64)
        self.input_dim = X_fit.shape[1]

        # class imbalance weight (sklearn "balanced" зарчим)
        classes, counts = np.unique(y_fit, return_counts=True)
        total = len(y_fit)
        weights = {int(c): total / (2.0 * cnt)
                   for c, cnt in zip(classes, counts)}

        # Validation split — early stopping-д
        from sklearn.model_selection import train_test_split
        try:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_fit, y_fit, test_size=0.2, stratify=y_fit, random_state=42)
        except ValueError:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_fit, y_fit, test_size=0.2, random_state=42)

        self.model_ = _TabNetBase(
            n_d            = self.n_d,
            n_a            = self.n_a,
            n_steps        = self.n_steps,
            gamma          = self.gamma,
            optimizer_params = dict(lr=self.lr,
                                    weight_decay=self.weight_decay),
            device_name    = self._get_device(),
            verbose        = 0,
            seed           = 42,
        )

        self.model_.fit(
            X_tr, y_tr,
            eval_set        = [(X_val, y_val)],
            eval_metric     = ["auc"],
            max_epochs      = self.max_epochs,
            patience        = self.patience,
            batch_size      = self.batch_size,
            weights         = weights,
        )
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "model_")
        return self.model_.predict_proba(X.astype(np.float32))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


# ══════════════════════════════════════════════════════════════
# TabM  (Gorishniy et al., ICLR 2025)
# ══════════════════════════════════════════════════════════════
#
# Эшлэл:
#   Gorishniy, Y., Kotelnikov, A., & Babenko, A. (2025).
#   TabM: Advancing Tabular Deep Learning With Parameter-Efficient Ensembling.
#   International Conference on Representation Learning (ICLR 2025).
#
# Архитектур:
#   MLP backbone-г k ширхэг ensemble болгон хувиргадаг боловч
#   k тусдаа MLP биш — нэг shared backbone + lightweight per-sample
#   adapter (BatchEnsemble зарчим) ашиглан параметрийн зардлыг
#   эрс бууруулдаг. k=32 default.
#
#   Block_i(x) = Dropout(ReLU(Linear(x)))
#   Ensemble: shared weight W + diagonal adapter r_k → W * r_k
#
# Яагаад энэ өгөгдөлд тохиромжтой вэ:
#   · 46 tabular benchmark-д rank 1.7 (15+ загварын дотор) — ICLR 2025
#   · Ensembling нь жижиг, imbalanced датасетэд тогтвортой
#   · MLP-тай ижил тооцооллын зардал (MLP+adapter)
#   · MLP, TabNet-ээс зарчмын хувьд өөр — ensemble diversity


class _TabMNet(nn.Module):
    """
    TabM: parameter-efficient ensemble of MLPs.

    Gorishniy et al.(ICLR 2025) BatchEnsemble зарчим:
      Shared Linear W + diagonal adapter r ∈ R^{k × d_block}
      → k ensemble member бүр өөрийн adapter-тай боловч W хуваалцана.
      k prediction-г дундажлаж нэг output гаргана.
    """

    def __init__(self, input_dim: int, d_block: int, n_blocks: int,
                 dropout: float, k: int, out_dim: int = 2):
        super().__init__()
        self.k       = k
        self.d_block = d_block
        self.out_dim = out_dim

        # Input projection
        self.input_proj = nn.Linear(input_dim, d_block)
        # Adapter: [k, d_block], init ~1 (identity-ийн ойролцоо)
        self.input_r = nn.Parameter(torch.ones(k, d_block) +
                                    torch.randn(k, d_block) * 0.1)

        # Hidden blocks (shared weights)
        self.blocks   = nn.ModuleList([nn.Linear(d_block, d_block)
                                       for _ in range(n_blocks)])
        self.block_rs = nn.ParameterList([
            nn.Parameter(torch.ones(k, d_block) + torch.randn(k, d_block) * 0.1)
            for _ in range(n_blocks)])
        self.dropout  = nn.Dropout(dropout)
        self.bn       = nn.ModuleList([nn.LayerNorm(d_block)
                                       for _ in range(n_blocks)])

        # k тусдаа output head
        self.head = nn.Linear(d_block, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)

        # Input → [B, d_block] → [B, k, d_block] via adapter
        h = self.input_proj(x)                           # [B, d_block]
        h = h.unsqueeze(1).expand(-1, self.k, -1)        # [B, k, d_block]
        h = h * self.input_r.unsqueeze(0)                # [B, k, d_block]
        h = F.relu(h)

        # Hidden blocks: shared weight, per-member adapter
        for linear, r, bn in zip(self.blocks, self.block_rs, self.bn):
            # Shared linear: [B*k, d_block] → [B*k, d_block]
            h_flat = h.reshape(B * self.k, self.d_block)
            h_flat = linear(h_flat)                      # [B*k, d_block]
            h      = h_flat.reshape(B, self.k, self.d_block)
            h      = h * r.unsqueeze(0)                  # adapter
            h      = bn(h)
            h      = F.relu(h)
            h      = self.dropout(h)

        # Output: shared head → [B, k, out_dim] → mean → [B, out_dim]
        h_flat  = h.reshape(B * self.k, self.d_block)
        logits  = self.head(h_flat)                      # [B*k, out_dim]
        logits  = logits.reshape(B, self.k, self.out_dim)
        return logits.mean(dim=1)                        # [B, out_dim]


class TabMClassifier(BaseEstimator, ClassifierMixin):
    """
    TabM — Gorishniy et al.(ICLR 2025) parameter-efficient MLP ensemble.

    Paper-ийн search space (Appendix D.9):
      k       ∈ {8, 16, 32, 64}         — ensemble size
      n_blocks ∈ [1, 4]                  — MLP depth
      d_block  ∈ {64, 128, 256, 512}    — hidden dim
      dropout  ∈ [0.0, 0.5]
      lr       ∈ [1e-4, 1e-2] (log)
      weight_decay = 3e-4 (default, tunable)

    Тэмдэглэл
    ---------
    · label=-1 автоматаар хасагдана.
    · AdamW optimizer — paper-ийн default.
    · class imbalance-д weighted CE ашиглана.
    """

    def __init__(self, input_dim: int = 1,
                 k: int = 32, n_blocks: int = 3, d_block: int = 128,
                 dropout: float = 0.1,
                 lr: float = 2e-3, weight_decay: float = 3e-4,
                 max_epochs: int = 200, patience: int = 20,
                 batch_size: int = 256, device: str = "auto"):
        self.input_dim   = input_dim
        self.k           = k
        self.n_blocks    = n_blocks
        self.d_block     = d_block
        self.dropout     = dropout
        self.lr          = lr
        self.weight_decay = weight_decay
        self.max_epochs  = max_epochs
        self.patience    = patience
        self.batch_size  = batch_size
        self.device      = device

    def _get_device(self):
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _class_weight(self, y: np.ndarray) -> torch.Tensor:
        classes, counts = np.unique(y, return_counts=True)
        total = len(y)
        w = torch.ones(2, dtype=torch.float32)
        for c, cnt in zip(classes, counts):
            if 0 <= int(c) <= 1:
                w[int(c)] = total / (2.0 * cnt)
        return w

    def fit(self, X: np.ndarray, y: np.ndarray):
        dev = self._get_device()

        # label=-1 хасна
        valid = (y == 0) | (y == 1)
        X, y  = X[valid], y[valid]
        self.input_dim = X.shape[1]

        # Validation split 80/20
        from sklearn.model_selection import train_test_split
        try:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=42)
        except ValueError:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42)

        Xt  = torch.tensor(X_tr,  dtype=torch.float32)
        yt  = torch.tensor(y_tr,  dtype=torch.long)
        Xv  = torch.tensor(X_val, dtype=torch.float32)
        yv  = torch.tensor(y_val, dtype=torch.long)
        cw  = self._class_weight(y_tr).to(dev)

        self.net_ = _TabMNet(
            input_dim = self.input_dim,
            d_block   = self.d_block,
            n_blocks  = self.n_blocks,
            dropout   = self.dropout,
            k         = self.k,
        ).to(dev)

        # Paper default: AdamW
        opt   = torch.optim.AdamW(self.net_.parameters(),
                                  lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, patience=max(5, self.patience // 4), factor=0.5)

        loader = DataLoader(TensorDataset(Xt, yt),
                            batch_size=self.batch_size, shuffle=True,
                            drop_last=(len(Xt) > self.batch_size))

        best_val_loss, wait, best_state = float("inf"), 0, None

        for _ in range(self.max_epochs):
            self.net_.train()
            for xb, yb in loader:
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad()
                loss = F.cross_entropy(self.net_(xb), yb, weight=cw)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()

            self.net_.eval()
            with torch.no_grad():
                val_loss = F.cross_entropy(
                    self.net_(Xv.to(dev)), yv.to(dev), weight=cw).item()
            sched.step(val_loss)

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state    = {k: v.cpu().clone()
                                 for k, v in self.net_.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        if best_state:
            self.net_.load_state_dict(best_state)
        self.dev_     = dev
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "net_")
        self.net_.eval()
        with torch.no_grad():
            logits = self.net_(torch.tensor(X, dtype=torch.float32).to(self.dev_))
            return torch.softmax(logits, dim=-1).cpu().numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


# ══════════════════════════════════════════════════════════════
# Mambular  (Thielmann et al., arXiv:2408.06291, 2024)
# ══════════════════════════════════════════════════════════════
#
# Суулгах: pip install mambular
#
# Архитектур:
#   Feature тус бүрийг тусдаа embedding token болгон хувиргаад
#   Mamba SSM (Selective State Space Model) дарааллаар боловсруулдаг.
#   FT-Transformer-тай embedding аргын хувьд ижил боловч
#   Transformer-ийн O(L²) attention-г O(L) SSM-ээр орлуулсан.
#
# Эшлэл:
#   Thielmann, A. F., Kumar, M., Weisser, C., Reuter, A.,
#   Säfken, B., & Samiee, S. (2024). Mambular: A Sequential Model
#   for Tabular Deep Learning. arXiv:2408.06291.
#
# Яагаад энэ өгөгдөлд тохиромжтой вэ:
#   · 66 OOD метрик хоорондын урт хугацааны хамаарлыг SSM сурна
#     (CBO, CBO_all, CBO_dup гэх мэт семантикийн хувьд холбоотой
#      feature бүлгүүд дарааллын хамаарлаар тусгагдана).
#   · Жижиг датасетэд FT-Transformer-ээс бага параметртэй.
#   · Imbalanced өгөгдөлд class_weight дамжуулах боломжтой.

try:
    from mambular.models import MambularClassifier as _MambularBase
    _MAMBULAR_AVAILABLE = True
except ImportError:
    _MambularBase = None
    _MAMBULAR_AVAILABLE = False


class MambularClassifier(BaseEstimator, ClassifierMixin):
    """
    Mambular SSM-д суурилсан табуляр ангилагч.

    Thielmann et al. (arXiv:2408.06291, 2024)-н `MambularClassifier`-г
    энэхүү судалгааны pipeline-д нийцүүлсэн sklearn wrapper.

    Параметрүүд
    -----------
    d_model : int, default 64
        SSM-н hidden dimension. Feature тус бүр энэ хэмжээний
        embedding-д хөрвүүлэгдэнэ.
    n_layers : int, default 4
        Mamba block-уудын тоо (гүн).
    d_state : int, default 16
        SSM state-н dimension (A матрицын rank).
        Их байх тусам урт хугацааны хамаарал илүү сайн авдаг.
    d_conv : int, default 4
        Causal convolution kernel-ийн хэмжээ.
    dropout : float, default 0.1
        Dropout харьцаа.
    numerical_preprocessing : str, default "standardization"
        Тоон feature-ийн preprocessing.
        Сонголтууд: "standardization", "quantile", "robust", "ple".
    n_bins : int, default 50
        "ple" preprocessing-д ашиглах bin-ийн тоо.
    max_epochs : int, default 200
        Дээд давталтын тоо.
    lr : float, default 1e-3
        Adam optimizer-н суралцах хурд.
    patience : int, default 20
        Early stopping-н тэвчих давталтын тоо.
    batch_size : int, default 128
        Mini-batch-ийн хэмжээ.
    val_size : float, default 0.1
        Early stopping-д ашиглах validation хувь.
    class_weight : str or None, default "balanced"
        "balanced" → label=-1 хасаж, imbalanced class-д auto weight.
        None → жин тэгш.

    Тэмдэглэл
    ----------
    · label=-1 (шошгогүй зангилаа) автоматаар хасагдана.
    · `mambular` суулгаагүй тохиолдолд ImportError өндийнэ.
      Суулгах: pip install mambular
    """

    def __init__(
        self,
        d_model: int = 64,
        n_layers: int = 4,
        d_state: int = 16,
        d_conv: int = 4,
        dropout: float = 0.1,
        numerical_preprocessing: str = "standardization",
        n_bins: int = 50,
        max_epochs: int = 200,
        lr: float = 1e-3,
        patience: int = 20,
        batch_size: int = 128,
        val_size: float = 0.1,
        class_weight: str | None = "balanced",
    ):
        self.d_model                 = d_model
        self.n_layers                = n_layers
        self.d_state                 = d_state
        self.d_conv                  = d_conv
        self.dropout                 = dropout
        self.numerical_preprocessing = numerical_preprocessing
        self.n_bins                  = n_bins
        self.max_epochs              = max_epochs
        self.lr                      = lr
        self.patience                = patience
        self.batch_size              = batch_size
        self.val_size                = val_size
        self.class_weight            = class_weight

    # ------------------------------------------------------------------
    # Дотоод туслах
    # ------------------------------------------------------------------

    @staticmethod
    def _check_available():
        if not _MAMBULAR_AVAILABLE:
            raise ImportError(
                "MambularClassifier ашиглахын тулд mambular суулгана уу:\n"
                "    pip install mambular\n"
                "Эшлэл: Thielmann et al. (arXiv:2408.06291, 2024)"
            )

    def _compute_class_weight(self, y: np.ndarray) -> dict | None:
        """
        "balanced" горимд sklearn-тай адил тооцоолол.
        Одоогоор ашиглагдахгүй — Mambular fit()-д class_weights дэмжихгүй.
        """
        if self.class_weight != "balanced":
            return None
        classes, counts = np.unique(y, return_counts=True)
        n_samples = len(y)
        n_classes = len(classes)
        weights = n_samples / (n_classes * counts)
        return {int(c): float(w) for c, w in zip(classes, weights)}

    # ------------------------------------------------------------------
    # sklearn interface
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray):
        self._check_available()

        # label=-1 хасна
        valid_mask = (y == 0) | (y == 1)
        X_fit = X[valid_mask]
        y_fit = y[valid_mask].astype(int)

        # [ЗАСВАР 5] imblearn dependency-г хасаж numpy-р minority oversampling хийнэ.
        # Өмнөх код: RandomOverSampler (imblearn) ашигладаг байсан тул
        # pip install imblearn шаардаж import warning гардаг байсан.
        # numpy-р адил үр дүнтэй oversampling хэрэгжүүлэв — гадаад dependency байхгүй.
        if self.class_weight == "balanced":
            classes, counts = np.unique(y_fit, return_counts=True)
            if len(classes) == 2:
                min_cls = classes[np.argmin(counts)]
                n_maj   = counts.max()
                n_min   = counts.min()
                # [ЗАСВАР] Oversampling хязгаарлав: minority-г majority тоонд
                # бүрэн тэнцүүлэхгүй, харин minority-г 2× хүртэл нэмэнэ.
                # Өмнөх код: n_maj - n_min = ~16,000 нэмж датасет 2× томордог байсан
                # тул Mambular fit() маш удаан болж байсан.
                n_extra = min(n_maj - n_min, n_min)  # minority-г 2× хүртэл
                if n_extra > 0:
                    min_idx = np.where(y_fit == min_cls)[0]
                    extra   = np.random.RandomState(42).choice(
                        min_idx, size=n_extra, replace=True)
                    X_fit = np.concatenate([X_fit, X_fit[extra]], axis=0)
                    y_fit = np.concatenate([y_fit, y_fit[extra]], axis=0)

        import pandas as pd
        X_df = pd.DataFrame(
            X_fit,
            columns=[f"f{i}" for i in range(X_fit.shape[1])]
        )

        self.model_ = _MambularBase(
            d_model                 = self.d_model,
            n_layers                = self.n_layers,
            d_state                 = self.d_state,
            d_conv                  = self.d_conv,
            dropout                 = self.dropout,
            numerical_preprocessing = self.numerical_preprocessing,
            n_bins                  = self.n_bins,
        )

        fit_kwargs = dict(
            max_epochs  = self.max_epochs,
            lr          = self.lr,
            patience    = self.patience,
            batch_size  = self.batch_size,
            val_size    = self.val_size,
        )

        # Mambular/Lightning-ийн feature print болон log-г дарна
        import logging, os, sys
        _prev_level = logging.root.level
        logging.disable(logging.CRITICAL)
        _devnull = open(os.devnull, "w")
        _prev_stdout, _prev_stderr = sys.stdout, sys.stderr
        sys.stdout = _devnull
        sys.stderr = _devnull
        try:
            self.model_.fit(X_df, y_fit, **fit_kwargs)
        finally:
            sys.stdout = _prev_stdout
            sys.stderr = _prev_stderr
            _devnull.close()
            logging.disable(_prev_level)

        self.classes_    = np.array([0, 1])
        self.n_features_ = X_fit.shape[1]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Returns
        -------
        proba : ndarray of shape (n_samples, 2)

        Тэмдэглэл
        ---------
        Mambular binary classification-д BCEWithLogitsLoss ашиглах тул
        predict_proba() нь (N, 1) хэлбэрийн sigmoid утга буцааж болно.
        Энэ тохиолдолд [1-p, p] хэлбэрт хөрвүүлж (N, 2) болгоно.
        """
        check_is_fitted(self, "model_")
        import pandas as pd
        X_df = pd.DataFrame(
            X,
            columns=[f"f{i}" for i in range(X.shape[1])]
        )
        proba = self.model_.predict_proba(X_df)

        # Mambular нь (N, 1) буцаах тохиолдолд (N, 2) болгон хөрвүүлнэ
        if proba.ndim == 1 or proba.shape[1] == 1:
            p = proba.reshape(-1)
            proba = np.column_stack([1 - p, p])

        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def get_params(self, deep: bool = True) -> dict:
        return {
            "d_model":                  self.d_model,
            "n_layers":                 self.n_layers,
            "d_state":                  self.d_state,
            "d_conv":                   self.d_conv,
            "dropout":                  self.dropout,
            "numerical_preprocessing":  self.numerical_preprocessing,
            "n_bins":                   self.n_bins,
            "max_epochs":               self.max_epochs,
            "lr":                       self.lr,
            "patience":                 self.patience,
            "batch_size":               self.batch_size,
            "val_size":                 self.val_size,
            "class_weight":             self.class_weight,
        }

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self


# ══════════════════════════════════════════════════════════════
# Hyperparameter search space  (RandomizedSearchCV-д ашиглана)
# ══════════════════════════════════════════════════════════════

MAMBULAR_PARAM_GRID = {
    "d_model":                  [32, 64, 128],
    "n_layers":                 [2, 4, 6],
    "d_state":                  [8, 16, 32],
    "d_conv":                   [2, 4],
    "dropout":                  [0.0, 0.1, 0.2],
    "numerical_preprocessing":  ["standardization", "ple"],
    "lr":                       [5e-4, 1e-3, 2e-3],
    "batch_size":               [64, 128, 256],
}
"""
Mambular-н hyperparameter хайлтын орон зай.

Жишээ:
    from sklearn.model_selection import RandomizedSearchCV
    clf = MambularClassifier()
    search = RandomizedSearchCV(
        clf, MAMBULAR_PARAM_GRID,
        n_iter=20, cv=5, scoring="f1", n_jobs=1, random_state=42
    )
    search.fit(X_train, y_train)
"""