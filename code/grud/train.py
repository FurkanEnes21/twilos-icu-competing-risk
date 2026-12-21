"""Training, model selection and evaluation of GRU-D.

Everything that is learned from data (standardisation means / SDs, the GRU-D
x_mean, class weight, early-stopping epoch, hyper-parameters) is computed from
the SOURCE database only: statistics and class weight from the source train
partition, early stopping and model selection on the source validation
partition. The target database is used only for the final evaluation.
"""
from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch import nn

from .model import GRUD


# --------------------------------------------------------------------- utils
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@dataclass
class Standardiser:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X_train: np.ndarray) -> "Standardiser":
        flat = X_train.reshape(-1, X_train.shape[-1])
        with np.errstate(all="ignore"):
            mean = np.nanmean(flat, axis=0)
            std = np.nanstd(flat, axis=0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
        return cls(mean.astype("float32"), std.astype("float32"))

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean) / self.std
        return np.where(np.isnan(Z), 0.0, Z).astype("float32")  # mask carries missingness


def subset(t: dict, sel: np.ndarray) -> dict:
    return {k: (v[sel] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(sel) else v)
            for k, v in t.items()}


def to_torch(t: dict, scaler: Standardiser, device) -> tuple:
    return (torch.from_numpy(scaler.transform(t["X"])).to(device),
            torch.from_numpy(t["M"].astype("float32")).to(device),
            torch.from_numpy(t["D"].astype("float32")).to(device),
            torch.from_numpy(t["pad"].astype("float32")).to(device),
            torch.from_numpy(t["y"].astype("float32")).to(device))


@torch.no_grad()
def predict_logits(model: GRUD, data: tuple, batch_size: int) -> np.ndarray:
    model.eval()
    X, M, D, P, _ = data
    out = []
    for i in range(0, len(X), batch_size):
        out.append(model(X[i:i + batch_size], M[i:i + batch_size], D[i:i + batch_size],
                         P[i:i + batch_size]).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


# ------------------------------------------------------------------ training
def train_one(train: tuple, val: tuple, n_vars: int, hidden: int, lr: float, cfg: dict,
              pos_weight: float | None, device, log=print) -> tuple[GRUD, dict]:
    set_seed(cfg["seed"])
    model = GRUD(n_vars, hidden, x_mean=torch.zeros(n_vars), dropout=cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    pw = None if pos_weight is None else torch.tensor([pos_weight], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    X, M, D, P, y = train
    yv = val[4].cpu().numpy()
    g = torch.Generator().manual_seed(cfg["seed"])
    best = {"auroc": -np.inf, "epoch": -1, "state": None}
    history = []
    stale = 0
    for epoch in range(cfg["max_epochs"]):
        model.train()
        perm = torch.randperm(len(X), generator=g).to(device)
        tot = 0.0
        for i in range(0, len(X), cfg["batch_size"]):
            b = perm[i:i + cfg["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(model(X[b], M[b], D[b], P[b]), y[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(b)
        val_auroc = roc_auc_score(yv, predict_logits(model, val, cfg["batch_size"]))
        history.append({"epoch": epoch + 1, "train_loss": tot / len(X), "val_auroc": val_auroc})
        log(f"    hidden={hidden} lr={lr} epoch {epoch+1}: loss {tot/len(X):.4f} val AUROC {val_auroc:.4f}")
        if val_auroc > best["auroc"] + 1e-4:
            best = {"auroc": val_auroc, "epoch": epoch + 1, "state": copy.deepcopy(model.state_dict())}
            stale = 0
        else:
            stale += 1
            if stale >= cfg["patience"]:
                break
    model.load_state_dict(best["state"])
    return model, {"hidden_size": hidden, "lr": lr, "best_epoch": best["epoch"],
                   "val_auroc": best["auroc"], "history": history}


def fit_grud(src: dict, cfg: dict, device, log=print) -> tuple[GRUD, Standardiser, dict]:
    """Fit on the source train partition; select on the source validation partition."""
    tr = subset(src, src["partition"] == "train")
    va = subset(src, src["partition"] == "val")
    scaler = Standardiser.fit(tr["X"])
    n_pos = int(tr["y"].sum())
    n_neg = int(len(tr["y"]) - n_pos)
    pos_weight = (n_neg / n_pos) if cfg["class_weight"] == "balanced" else None
    train_t, val_t = to_torch(tr, scaler, device), to_torch(va, scaler, device)
    best_model, best_info = None, {"val_auroc": -np.inf}
    trials = []
    for hidden in cfg["grid"]["hidden_size"]:
        for lr in cfg["grid"]["lr"]:
            model, info = train_one(train_t, val_t, src["X"].shape[-1], hidden, lr, cfg,
                                    pos_weight, device, log)
            trials.append({k: v for k, v in info.items() if k != "history"})
            if info["val_auroc"] > best_info["val_auroc"]:
                best_model, best_info = model, info
    meta = {"n_train": len(tr["y"]), "n_val": len(va["y"]), "train_pos": n_pos,
            "pos_weight": pos_weight, "selected": {k: v for k, v in best_info.items()},
            "trials": trials, "scaler_mean": scaler.mean.tolist(), "scaler_std": scaler.std.tolist()}
    return best_model, scaler, meta


# ---------------------------------------------------------------- evaluation
def metrics(y: np.ndarray, p: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "prevalence": float(y.mean()) if len(y) else np.nan}
    if len(np.unique(y)) < 2:
        return {**out, "auroc": np.nan, "auroc_lo": np.nan, "auroc_hi": np.nan,
                "auprc": np.nan, "brier": np.nan}
    out.update(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p),
               brier=brier_score_loss(y, p))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            boots.append(roc_auc_score(y[i], p[i]))
    out["auroc_lo"], out["auroc_hi"] = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    return out


def evaluation_sets(src: dict, tgt: dict, w: int, landmark: bool) -> dict:
    """Named (y-source dict, selector) pairs. Landmark = still in the ICU at intime + w."""
    sets = {
        ("source_internal_test", "full"): (src, src["partition"] == "test"),
        ("target_external", "full"): (tgt, np.ones(len(tgt["y"]), dtype=bool)),
    }
    if landmark:
        sets[("source_internal_test", "landmark")] = (src, (src["partition"] == "test") & (src["icu_los_days"] > w / 24.0))
        sets[("target_external", "landmark")] = (tgt, tgt["icu_los_days"] > w / 24.0)
    return sets


def json_dump(obj, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))
