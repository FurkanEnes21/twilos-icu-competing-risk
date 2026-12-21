"""Random Forest / XGBoost references on exactly the GRU-D patients and partitions.

The references use the existing aggregated features and the existing pipeline
(academic_full_evaluation.AcademicFeatureSelector -> median imputer -> scaler
-> classifier). Two sources are supported:

  refit  (default) fit the pipeline on the source TRAIN partition with the
         hyper-parameters already selected by the original grid search
         (best_params in all_performance_metrics.csv). The train partition is
         the same 80% used originally, so this reproduces the original model
         up to library versions while guaranteeing the same rows as GRU-D.
  joblib load the saved pipelines from outputs/academic_full_evaluation/models.

Both are then scored on the same source internal-test rows, the same target
rows and the same landmark subsets as GRU-D.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _ev(root: Path):
    sys.path.insert(0, str(root))
    import academic_full_evaluation as ev  # noqa: WPS433 (existing pipeline)
    sys.modules["__main__"].AcademicFeatureSelector = ev.AcademicFeatureSelector  # for joblib pickles
    return ev


def load_features(ev, db: str, w: int, stay_ids: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    df, _, target_col, id_col = ev.load_dataset(db, w)
    if not np.array_equal(df[id_col].values.astype("int64"), stay_ids):
        raise ValueError(f"{db} {w}h: feature rows differ from the GRU-D cohort")
    X, y, _ = ev.split_X_y(df, target_col, id_col)
    return X, y.values


def best_params(metrics_csv: Path, train_db: str, w: int, model: str) -> dict:
    m = pd.read_csv(metrics_csv)
    r = m[(m.train_db == train_db) & (m.window_h == w) & (m.model == model) & (m.eval_type == "internal_test")]
    if r.empty:
        raise ValueError(f"no stored best_params for {train_db} {w}h {model}")
    return json.loads(r.iloc[0]["best_params"])


def refit_reference(ev, model_name: str, params: dict, X_train: pd.DataFrame, y_train: np.ndarray):
    spec = ev.build_models()[model_name]
    pipe = Pipeline(steps=[
        ("selector", ev.AcademicFeatureSelector(
            missing_threshold=ev.MISSING_THRESHOLD, low_variance_threshold=ev.LOW_VARIANCE_THRESHOLD,
            corr_threshold=ev.CORR_THRESHOLD, elasticnet_keep_max=ev.ELASTICNET_KEEP_MAX,
            random_state=ev.RANDOM_STATE)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", clone(spec["estimator"])),
    ])
    pipe.set_params(**params)
    if model_name == "XGBoost":
        pos = int((y_train == 1).sum())
        pipe.named_steps["clf"].set_params(scale_pos_weight=(len(y_train) - pos) / pos)
    pipe.fit(X_train, y_train)
    return pipe


def load_reference(ev, models_dir: Path, train_db: str, w: int, model_name: str):
    from joblib import load
    return load(models_dir / f"{train_db}_{w}h_{model_name}.joblib")


def align_columns(X: pd.DataFrame, cols) -> pd.DataFrame:
    X = X.copy()
    for c in cols:
        if c not in X.columns:
            X[c] = np.nan
    return X[list(cols)]
