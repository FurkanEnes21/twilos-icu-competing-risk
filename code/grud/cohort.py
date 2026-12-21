"""Cohort and data partitions shared by GRU-D and the RF / XGBoost references.

The cohort is taken from the existing window feature files
(outputs/features/{db}_features_{w}h.parquet) with exactly the filtering of
academic_full_evaluation.load_dataset (non-missing target, first row per
stay_id). Adults, first ICU stay, the existing survival criterion and the
target ``los_binary_7d`` (ICU LoS > 7 days) are therefore unchanged.

Partitions reproduce the existing code: an 80/20 stratified split with seed 42
(academic_full_evaluation.py), and the 20% held-out part halved into a
validation and an internal-test set with seed 20260701
(robustness/reconcile_with_table2_models.py). The window files contain the
same stays in the same order, so each patient has the same partition in every
window; this is asserted.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "los_binary_7d"
WINDOWS = (6, 12, 24, 48)


def _feature_file(features_dir: Path, db: str, w: int) -> Path:
    return features_dir / f"{db}_features_{w}h.parquet"


def load_cohort(features_dir: Path, db: str, windows=WINDOWS) -> pd.DataFrame:
    cols = ["stay_id", "subject_id", "hadm_id", "intime", "outtime", "icu_los_days", TARGET]
    ref = None
    for w in windows:
        df = pd.read_parquet(_feature_file(features_dir, db, w), columns=cols)
        df = df[df[TARGET].notna()].copy()
        df[TARGET] = df[TARGET].astype(int)
        df = df.drop_duplicates(subset=["stay_id"], keep="first").reset_index(drop=True)
        if ref is None:
            ref = df
        elif not np.array_equal(ref["stay_id"].values, df["stay_id"].values):
            raise ValueError(f"{db}: stay order differs between window files; "
                             "partitions would not be identical across windows")
    ref["intime"] = pd.to_datetime(ref["intime"])
    ref["outtime"] = pd.to_datetime(ref["outtime"])
    for c in ("stay_id", "subject_id", "hadm_id"):
        ref[c] = ref[c].astype("int64")
    if ref["subject_id"].duplicated().any():
        raise ValueError(f"{db}: a subject appears more than once; labs are matched on subject_id")
    return ref


def make_partitions(y: np.ndarray, test_size: float = 0.20, seed: int = 42,
                    val_seed: int = 20260701) -> np.ndarray:
    """Return an array of 'train' | 'val' | 'test' labels in cohort row order."""
    idx = np.arange(len(y))
    idx_train, idx_hold = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
    val_pos, test_pos = train_test_split(np.arange(len(idx_hold)), test_size=0.5,
                                         random_state=val_seed, stratify=y[idx_hold])
    part = np.empty(len(y), dtype=object)
    part[idx_train] = "train"
    part[idx_hold[val_pos]] = "val"
    part[idx_hold[test_pos]] = "test"
    return part
