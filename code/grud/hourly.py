"""Hourly GRU-D inputs: value, observation mask and time since last observation.

Definitions (prediction time = ICU intime + w hours, window w in {6,12,24,48}):
  * Hour bin k (k = 0..w-1) covers [intime + k h, intime + (k+1) h).
    Events at t < 0 (before ICU admission) or t >= w are not used.
  * An event is used only if it was available at the prediction time: when a
    storetime is recorded, storetime <= intime + w h is required. MIMIC-III
    LABEVENTS has no storetime; for those events only charttime is checked.
  * Several measurements of one variable in one hour: the value with the
    latest charttime in that hour is used (mean of ties at that same time).
  * No back-filling and no carrying of future values: an hour without a
    measurement is NaN in X and 0 in the mask.
  * mask[k, d] = 1 iff variable d was measured in hour k; created from the raw
    hourly table before any imputation or scaling.
  * delta[k, d] follows Che et al. (2018) with s_k = k hours:
        delta[0] = 0
        delta[k] = 1                if mask[k-1] = 1
                 = 1 + delta[k-1]   if mask[k-1] = 0
  * Every sequence has exactly w steps, so no padding is needed. A separate
    padding mask (all ones here) is stored and accepted by the model so that
    padding is never confused with the observation mask.
LoS, ICU outtime and death information are not inputs; ``icu_los_days`` is
stored only to define the landmark subset at evaluation time.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .variables import VARIABLES, harmonise


def prepare_events(events: pd.DataFrame) -> pd.DataFrame:
    """Harmonise units and drop unmapped / implausible values."""
    var_idx, value = harmonise(events["itemid"].values, events["valuenum"].values)
    out = pd.DataFrame({
        "stay_id": events["stay_id"].values.astype("int64"),
        "var": var_idx,
        "t_hours": events["t_hours"].values.astype("float32"),
        "store_hours": events["store_hours"].values.astype("float32"),
        "value": value.astype("float32"),
    })
    return out[(out["var"] >= 0) & np.isfinite(out["value"])].reset_index(drop=True)


def window_events(ev: pd.DataFrame, w: int, require_storetime: bool = True) -> tuple[pd.DataFrame, dict]:
    """Events usable for a prediction made at intime + w hours."""
    n0 = len(ev)
    ev = ev[(ev["t_hours"] >= 0) & (ev["t_hours"] < w)]
    n_time = len(ev)
    if require_storetime:
        late = ev["store_hours"].notna() & (ev["store_hours"] > w)
        ev = ev[~late.values]
    report = {"window_h": w, "events_in_extract": n0, "events_charted_in_window": n_time,
              "dropped_stored_after_prediction": n_time - len(ev), "events_used": len(ev)}
    return ev, report


def hourly_tensor(ev: pd.DataFrame, stay_ids: np.ndarray, w: int) -> np.ndarray:
    """Return X with shape (n_stays, w, n_vars); NaN where not observed."""
    n, d = len(stay_ids), len(VARIABLES)
    X = np.full((n, w, d), np.nan, dtype="float32")
    if len(ev) == 0:
        return X
    row_of = pd.Series(np.arange(n), index=stay_ids)
    e = ev.assign(hour=np.floor(ev["t_hours"].values).astype("int64"))
    e = e[(e["hour"] >= 0) & (e["hour"] < w)]
    keys = ["stay_id", "var", "hour"]
    tmax = e.groupby(keys, sort=False)["t_hours"].transform("max")
    last = e[e["t_hours"].values == tmax.values]
    agg = last.groupby(keys, sort=False)["value"].mean().reset_index()
    r = row_of.reindex(agg["stay_id"].values).values
    ok = ~np.isnan(r)
    X[r[ok].astype(int), agg["hour"].values[ok], agg["var"].values[ok].astype(int)] = agg["value"].values[ok]
    return X


def mask_and_delta(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    M = (~np.isnan(X)).astype("float32")
    D = np.zeros_like(M)
    for k in range(1, X.shape[1]):
        D[:, k, :] = np.where(M[:, k - 1, :] == 1, 1.0, 1.0 + D[:, k - 1, :])
    return M, D


def build_window(ev: pd.DataFrame, cohort: pd.DataFrame, partitions: np.ndarray, w: int,
                 require_storetime: bool = True) -> tuple[dict, dict]:
    evw, report = window_events(ev, w, require_storetime)
    stay_ids = cohort["stay_id"].values.astype("int64")
    X = hourly_tensor(evw, stay_ids, w)
    M, D = mask_and_delta(X)
    arrays = dict(
        X=X, M=M.astype("uint8"), D=D, pad=np.ones(X.shape[:2], dtype="uint8"),
        y=cohort["los_binary_7d"].values.astype("int8"),
        stay_id=stay_ids, icu_los_days=cohort["icu_los_days"].values.astype("float32"),
        partition=partitions.astype("U5"), variables=np.array(VARIABLES),
        window_h=np.array(w),
    )
    report.update(n_stays=len(stay_ids), stays_with_any_observation=int((M.sum(axis=(1, 2)) > 0).sum()),
                  observed_cell_fraction=float(M.mean()))
    return arrays, report


def save_npz(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def observation_stats(ev_raw: pd.DataFrame, db: str) -> pd.DataFrame:
    """Per-item counts, recorded units and raw / harmonised medians (24 h)."""
    e = ev_raw[(ev_raw["t_hours"] >= 0) & (ev_raw["t_hours"] < 24)]
    _, harm = harmonise(e["itemid"].values, e["valuenum"].values)
    e = e.assign(harmonised=harm)
    g = e.groupby("itemid")
    uom = g["valueuom"].agg(lambda s: "; ".join(f"{k}:{v}" for k, v in s.value_counts(dropna=False).head(3).items()))
    return pd.DataFrame({
        f"{db}_n_events_24h": g.size(),
        f"{db}_units_recorded": uom,
        f"{db}_median_raw": g["valuenum"].median(),
        f"{db}_median_harmonised": g["harmonised"].median(),
        f"{db}_fraction_set_missing_implausible": g["harmonised"].apply(lambda s: float(s.isna().mean())),
    })
