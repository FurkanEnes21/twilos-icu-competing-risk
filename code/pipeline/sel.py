import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV
def log(m): print(m,flush=True)
class AcademicFeatureSelector(BaseEstimator, TransformerMixin):
    """
    Missing filter + low variance + correlation filter + ElasticNet selection.

    Önemli:
    Bu transformer sklearn Pipeline içinde kullanılır.
    Böylece fit işlemi sadece train fold üzerinde yapılır.
    Test ve external validation setlerine sadece transform uygulanır.
    """

    def __init__(
        self,
        missing_threshold=0.60,
        low_variance_threshold=1e-8,
        corr_threshold=0.90,
        elasticnet_keep_max=120,
        random_state=42,
    ):
        self.missing_threshold = missing_threshold
        self.low_variance_threshold = low_variance_threshold
        self.corr_threshold = corr_threshold
        self.elasticnet_keep_max = elasticnet_keep_max
        self.random_state = random_state

    def fit(self, X, y):
        X = pd.DataFrame(X).copy()
        self.input_columns_ = list(X.columns)

        # 1. Missing filter
        miss = X.isna().mean()
        cols_after_missing = miss[miss <= self.missing_threshold].index.tolist()

        if len(cols_after_missing) == 0:
            raise ValueError("Missing filter sonrası kolon kalmadı.")

        X1 = X[cols_after_missing].copy()
        self.after_missing_cols_ = cols_after_missing

        # 2. Imputation for selector calculations
        self.selector_imputer_ = SimpleImputer(strategy="median")
        X1_imp = pd.DataFrame(
            self.selector_imputer_.fit_transform(X1),
            columns=X1.columns,
            index=X1.index,
        )

        # 3. Low variance filter
        variances = X1_imp.var(axis=0)
        cols_after_lowvar = variances[
            variances > self.low_variance_threshold
        ].index.tolist()

        if len(cols_after_lowvar) == 0:
            raise ValueError("Low variance filter sonrası kolon kalmadı.")

        X2 = X1_imp[cols_after_lowvar].copy()
        self.after_lowvar_cols_ = cols_after_lowvar

        # 4. Correlation filter
        corr = X2.corr(method="spearman").abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

        to_drop = set()
        miss2 = X1[cols_after_lowvar].isna().mean()

        for col in upper.columns:
            high_corr_rows = upper.index[upper[col] > self.corr_threshold].tolist()

            for row_col in high_corr_rows:
                if col in to_drop or row_col in to_drop:
                    continue

                drop_col = col if miss2.get(col, 0) >= miss2.get(row_col, 0) else row_col
                to_drop.add(drop_col)

        cols_after_corr = [c for c in cols_after_lowvar if c not in to_drop]

        if len(cols_after_corr) == 0:
            cols_after_corr = cols_after_lowvar

        X3 = X2[cols_after_corr].copy()
        self.after_corr_cols_ = cols_after_corr
        self.corr_dropped_ = sorted(list(to_drop))

        # 5. ElasticNet feature selection
        try:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X3)

            elastic = LogisticRegressionCV(
                Cs=3,
                cv=3,
                penalty="elasticnet",
                solver="saga",
                l1_ratios=[0.1, 0.5, 0.9],
                scoring="roc_auc",
                class_weight="balanced",
                max_iter=300, tol=1e-3,
                n_jobs=1,
                random_state=self.random_state,
                refit=True,
            )

            elastic.fit(X_scaled, y)

            coef = np.abs(elastic.coef_).ravel()
            coef_s = pd.Series(coef, index=cols_after_corr).sort_values(ascending=False)

            selected = coef_s[coef_s > 0].index.tolist()

            if len(selected) == 0:
                selected = coef_s.head(
                    min(self.elasticnet_keep_max, len(coef_s))
                ).index.tolist()

            selected = selected[:min(self.elasticnet_keep_max, len(selected))]

            self.elasticnet_coef_ = coef_s
            self.selected_cols_ = selected

        except Exception as e:
            log(f"UYARI: ElasticNet başarısız. Fallback correlation selection kullanılacak. Hata: {e}")

            y_s = pd.Series(y).reset_index(drop=True)
            X3r = X3.reset_index(drop=True)

            scores = {}

            for c in X3r.columns:
                try:
                    scores[c] = abs(pd.Series(X3r[c]).corr(y_s, method="spearman"))
                except Exception:
                    scores[c] = 0

            score_s = pd.Series(scores).fillna(0).sort_values(ascending=False)

            selected = score_s.head(
                min(self.elasticnet_keep_max, len(score_s))
            ).index.tolist()

            self.elasticnet_coef_ = score_s
            self.selected_cols_ = selected

        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()

        for c in self.after_missing_cols_:
            if c not in X.columns:
                X[c] = np.nan

        X = X[self.after_missing_cols_]

        X_imp = pd.DataFrame(
            self.selector_imputer_.transform(X),
            columns=self.after_missing_cols_,
            index=X.index,
        )

        for c in self.selected_cols_:
            if c not in X_imp.columns:
                X_imp[c] = np.nan

        return X_imp[self.selected_cols_].copy()

    def get_summary(self):
        return {
            "original_features": len(self.input_columns_),
            "after_missing_filter": len(self.after_missing_cols_),
            "after_low_variance_filter": len(self.after_lowvar_cols_),
            "after_correlation_filter": len(self.after_corr_cols_),
            "after_elasticnet": len(self.selected_cols_),
            "corr_dropped_n": len(self.corr_dropped_),
        }


