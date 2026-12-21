"""JBI revision, step 12: additional analyses requested by the reviewers (24 h landmark only). Aggregate output only.

No LLM is run (existing llm_v2 predictions are re-used). No class weighting anywhere.
Re-uses the paths, file names, columns, partitions, selector/imputer/scaler pipeline, tuning grid, metrics and
bootstrap conventions of 04_train_designs.py, 05_evaluate.py, 08_llm_compare.py, 09_extra_eval.py, 11_llm_sample_check.py.
Outcome everywhere: still in the ICU at day 7 (state7 == 2). For hospital survivors this equals ICU LoS > 7 d.

 R1  D1 (survivor-only) models in their OWN target population (hospital survivors): internal test, external,
     external overlap-free (definition A1 of step 9). AUROC, Brier, O/E, ECE (1000 bootstrap), CITL, slope (300).
 R2  new design D1p: trained on at-risk patients EXCLUDING ICU DEATHS ONLY (patients who die in hospital after
     ICU discharge are kept), y = still in ICU at day 7; LR and XGB with exactly the tuning of step 4.
     Predictions -> res/pred/{src}_24h_D1p_{M}.parquet (same format as step 4).
     Evaluation on ALL at-risk patients (internal, external, overlap-free external) + paired Brier/AUROC/|log O/E|
     differences D1p-D1 and D1p-D2 (same model), BH correction within R2.
 R3  bed-occupancy error: expected number still in the ICU at day 7 (sum of predicted probabilities) vs observed
     count, overall, by first_careunit and (external cohort) by admission-time blocks: calendar month of (shifted)
     intime, quarter, real-time era (MIMIC-IV anchor_year_group / MIMIC-III CareVue vs MetaVision) and overlap-free
     flag. Absolute (E-O) and relative ((E-O)/O) error with 1000-resample bootstrap CIs (paired across designs).
 R4  target-data intercept update: random 10 % of the external cohort (seed 20260701) refits the intercept only
     (logit offset; also intercept+slope as a secondary version); on the remaining 90 % and on its overlap-free part,
     for every design/model: O/E and Brier (1000 resamples, paired differences vs the original predictions), CITL (300),
     AUROC and slope (point estimates; AUROC is unchanged by these monotone updates). Spread of O/E over 100 other
     random 10 % update sets.
 R5  nearest-neighbour baselines for the LLM comparison on the same 1,000 patients: (a) kNN over the 10 few-shot
     examples each LLM saw (labels weighted by inverse distance in a scaled feature space; per-arm trimmed example
     lists are honoured), (b) kNN over the full source training set (hospital survivors, k = 8 and 25, weighted and
     unweighted). AUROC/Brier/O-E with paired comparisons vs every LLM arm and vs D1-XGB, BH within R5.
     Sensitivity: cases whose text is identical to one of their few-shot examples (detection of step 11) removed.
 R6  self-contained simulation of survivor-selection bias (no MIMIC data): 3-state outcome, ICU-death risk
     correlated with prolonged-stay risk, optional post-ICU hospital deaths; D1 / D1p / D2 / D3 compared on all
     at-risk patients over a grid of ICU-death prevalence (0.02-0.15) and correlation. -> res/reviewer_R6_simulation.csv
     and jbi/R6_derivation.md (Bayes-rule derivation).

Outputs (jbi/res/):  reviewer_24h_R1.csv, reviewer_24h_R2.csv, reviewer_24h_R2_pairs.csv, reviewer_24h_R3.csv,
                     reviewer_24h_R4.csv, reviewer_24h_R5.csv, reviewer_24h_R5_pairs.csv, reviewer_R6_simulation.csv,
                     reviewer_24h_log.json;  jbi/R6_derivation.md;  res/pred/{src}_24h_D1p_{LR,XGB}.parquet
Run (from Code):   python jbi\\12_reviewer_analyses.py                 (all)
                   python jbi\\12_reviewer_analyses.py --only R1,R3    (subset)
                   python jbi\\12_reviewer_analyses.py --only R2 --force   (recompute although outputs exist;
                                                    D1p models are retrained only with --retrain)
Resumable: an analysis whose main CSV exists is skipped unless --force; D1p predictions that exist are re-used.

Expected runtime on the study PC (i7-class CPU, RTX 4050; at-risk cohorts of a few 10^4 stays), rough:
  R1 3-10 min | R2 training 20-60 min (selector + 3-fold CV grid exactly as in step 4, LR and XGB, both sources)
  + R2 evaluation 5-15 min | R3 1-3 min | R4 5-15 min | R5 1-5 min | R6 3-8 min (no MIMIC data)
  -> total about 45 min - 2 h. `--boot 200` gives a quick preview (not for the paper).
Run R2 before R3/R4 (the default order) so that D1p is included in the bed-occupancy and intercept-update tables.
"""
import argparse, glob, json, re, sys, time, warnings, zlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")
W = 24
DESIGNS = ["D1", "D1p", "D2", "D3", "D4", "D4raw"]; MODELS = ["LR", "XGB", "RF", "GRUD"]
OTHER = {"mimiciii": "mimiciv", "mimiciv": "mimiciii"}
DIR = {"IIItoIV": ("mimiciii", "mimiciv", "III->IV"), "IVtoIII": ("mimiciv", "mimiciii", "IV->III")}  # source, target, label
BASE_SEED = 2026
T0 = time.time()

def say(*a): print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)
def RNG(*key):
    """deterministic generator per analysis cell (independent of which analyses are run, and in which order)"""
    return np.random.default_rng([BASE_SEED, zlib.crc32("|".join(map(str, key)).encode())])

# ---------------------------------------------------------------- metrics (as in 05 / 09)
def lp(p): return logit(np.clip(p, 1e-6, 1 - 1e-6))
def citl(y, p):
    o = lp(p)
    try: return brentq(lambda a: np.sum(y - expit(a + o)), -10, 10)
    except ValueError: return np.nan
def _lr_unpen():
    try: return LogisticRegression(penalty=None, max_iter=200)
    except Exception: return LogisticRegression(C=np.inf, max_iter=200)
def slope(y, p):
    if len(np.unique(p)) < 2: return np.nan
    return float(_lr_unpen().fit(lp(p).reshape(-1, 1), y).coef_[0, 0])
def ece(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))
def auroc(y, p):
    """Mann-Whitney AUROC with average ranks for ties (identical to sklearn roc_auc_score, much faster in bootstrap loops)"""
    y = np.asarray(y); r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def brier(y, p): return float(np.mean((p - y) ** 2))
def oe(y, p): return float(y.mean() / p.mean())
def abs_log_oe(y, p): return float(abs(np.log(y.mean() / p.mean())))
FAST = {"auroc": auroc, "brier": brier, "oe": oe, "ece": ece}
SLOW = {"citl": citl, "slope": slope}

def metric_block(y, p, key, which=("auroc", "brier", "oe", "ece", "citl", "slope")):
    """point estimates + percentile bootstrap CIs; fast metrics B resamples, CITL/slope the first B_SLOPE of them"""
    y = np.asarray(y).astype(int); p = np.asarray(p, float); n = len(y); rng = RNG(*key)
    fast = [k for k in which if k in FAST]; slow = [k for k in which if k in SLOW]
    allf = {**FAST, **SLOW}
    est = {k: (allf[k](y, p) if (k not in ("auroc", "slope", "citl") or 0 < y.sum() < n) else np.nan) for k in which}
    reps = {k: [] for k in which}
    for b in range(B):
        i = rng.integers(0, n, n); yy = y[i]
        if not 0 < yy.sum() < n: continue
        pp = p[i]
        for k in fast: reps[k].append(FAST[k](yy, pp))
        if b < B_SLOPE:
            for k in slow: reps[k].append(SLOW[k](yy, pp))
    out = {}
    for k in which:
        v = np.asarray(reps[k], float)
        lo, hi = (np.nanpercentile(v, [2.5, 97.5]) if np.isfinite(v).any() else (np.nan, np.nan))
        out[k], out[k + "_lo"], out[k + "_hi"] = est[k], lo, hi
    return out

def paired(y, pa, pb, key, metrics=("auroc", "brier", "abs_log_oe")):
    """paired bootstrap of metric(pa) - metric(pb) on the same patients; two-sided normal p (as in 05)"""
    F = {"auroc": auroc, "brier": brier, "abs_log_oe": abs_log_oe}
    y = np.asarray(y).astype(int); n = len(y); rng = RNG(*key); bs = {m: [] for m in metrics}
    for _ in range(B):
        i = rng.integers(0, n, n); yy = y[i]
        if not 0 < yy.sum() < n: continue
        for m in metrics: bs[m].append(F[m](yy, pa[i]) - F[m](yy, pb[i]))
    out = []
    for m in metrics:
        est = F[m](y, pa) - F[m](y, pb); v = np.asarray(bs[m]); se = v.std(ddof=1) if len(v) > 1 else np.nan
        out.append(dict(metric=m, diff=est, lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5),
                        p=2 * norm.sf(abs(est) / se) if se and se > 0 else np.nan))
    return out

def bh(df, col="p"):
    if not len(df): return df
    pv = df[col].values.astype(float); ok = np.isfinite(pv); adj = np.full(len(pv), np.nan)
    o = np.argsort(pv[ok]); m_ = ok.sum(); a = np.empty(m_); prev = 1.0
    for rank, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, pv[ok][i] * m_ / rank); a[i] = prev
    adj[ok] = a; df = df.copy(); df["p_bh"] = adj; return df

# ---------------------------------------------------------------- data access
def load_pred(src, d, m):
    f = PRED / f"{src}_{W}h_{d}_{m}.parquet"
    return pd.read_parquet(f) if f.exists() else None
def available(src, designs=DESIGNS, models=MODELS):
    out = {}
    for d in designs:
        for m in models:
            df = load_pred(src, d, m)
            if df is not None: out[(d, m)] = df
    return out
_CO = {}
def cohort(db):
    if db not in _CO: _CO[db] = pd.read_parquet(J / "data" / f"cohort_cr_{db}.parquet")
    return _CO[db]
_OF = {}
def overlap_free(db):
    """A1 of step 9: MIMIC-III CareVue stays (2001-2008); MIMIC-IV stays with estimated real admission year >= 2013.
    Returns a boolean Series indexed by stay_id, or None if the raw file needed is missing."""
    if db in _OF: return _OF[db]
    co = cohort(db).copy()
    if db == "mimiciii":
        s = co.dbsource.astype(str).str.lower().eq("carevue")
    else:
        f = M4 / "hosp" / "patients.csv.gz"
        if not f.exists():
            say("WARNING: missing", f, "-> overlap-free subsets of MIMIC-IV skipped"); _OF[db] = None; return None
        pa = pd.read_csv(f, usecols=["subject_id", "anchor_year"])
        co = co.merge(pa, on="subject_id", how="left")
        start = pd.to_numeric(co.anchor_year_group.astype(str).str[:4], errors="coerce")
        s = (start + (pd.to_datetime(co.intime).dt.year - co.anchor_year)) >= 2013
    _OF[db] = pd.Series(s.values.astype(bool), index=co.stay_id.values); return _OF[db]

def subset(df, part):
    d = df[df.partition == part]
    return d.stay_id.values, (d.state7.values == 2).astype(int), d.p.values, d.hosp_survivor.values == 1

# ================================================================ R1
def run_R1():
    rows = []
    for src in ("mimiciii", "mimiciv"):
        preds = available(src, ["D1"])
        if not preds: say("R1: no D1 predictions for", src); continue
        of = overlap_free(OTHER[src])
        for (d, m), df in preds.items():
            for cohort_name, part in (("internal", "test"), ("external", "external"), ("external_overlap_free", "external")):
                ids, y, p, hs = subset(df, part)
                s = hs.copy()
                if cohort_name == "external_overlap_free":
                    if of is None: continue
                    s &= of.reindex(ids).fillna(False).values
                if s.sum() < 50 or not 0 < y[s].sum() < s.sum(): continue
                t = time.time()
                r = metric_block(y[s], p[s], ("R1", src, d, m, cohort_name))
                rows.append(dict(source=src, cohort=cohort_name, population="hospital_survivors", design=d, model=m, n=int(s.sum()),
                                 prevalence=y[s].mean(), mean_pred=p[s].mean(), **r))
                say(f"R1 {src} {d}-{m} {cohort_name:22s} n={s.sum():6d} AUROC {r['auroc']:.3f} Brier {r['brier']:.4f} "
                    f"O/E {r['oe']:.2f} CITL {r['citl']:+.2f} slope {r['slope']:.2f} ({time.time() - t:.0f}s)")
    return {"R1": pd.DataFrame(rows)}

# ================================================================ R2: training (copied from 04_train_designs.py)
GRID = {"LR": [dict(C=c, l1_ratio=l) for c in (0.05, 0.5, 2.0) for l in (0.2, 0.8)],
        "XGB": [dict(max_depth=d, min_child_weight=m) for d in (3, 5) for m in (1, 10)]}
_DEV = None
def xgb_device():
    global _DEV
    if _DEV is None:
        from xgboost import XGBClassifier
        try:
            XGBClassifier(n_estimators=2, device="cuda").fit(np.random.rand(20, 3), np.r_[np.zeros(10), np.ones(10)]); _DEV = "cuda"
        except Exception:
            _DEV = "cpu"
        say("XGBoost device:", _DEV)
    return _DEV
def make(model, p, n_class=2):
    if model == "LR":
        return LogisticRegression(penalty="elasticnet", solver="saga", max_iter=2000, tol=1e-3, random_state=42, **p)
    from xgboost import XGBClassifier
    kw = dict(n_estimators=500, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
              device=xgb_device(), random_state=42, n_jobs=4, **p)
    kw.update(objective="binary:logistic", eval_metric="logloss")
    return XGBClassifier(**kw)
def load_xy(db):
    co = cohort(db)
    X = pd.read_parquet(J / "feat" / f"{db}_{W}h_agg.parquet").reset_index(drop=True)
    at = (co.icu_los_days * 24 > W).values
    return X[at].reset_index(drop=True), co[at].reset_index(drop=True)
class Prep:
    """selector -> median imputation -> scaling, fitted on training rows only (as in step 4)"""
    def fit(self, X, y):
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        sys.path.insert(0, str(J)); from sel import AcademicFeatureSelector
        self.sel = AcademicFeatureSelector(random_state=42).fit(X, y)
        Z = self.sel.transform(X); self.imp = SimpleImputer(strategy="median").fit(Z)
        self.sc = StandardScaler().fit(self.imp.transform(Z)); return self
    def __call__(self, X): return self.sc.transform(self.imp.transform(self.sel.transform(X)))
def cv_select(model, Xtr, ytr):
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import log_loss
    skf = StratifiedKFold(3, shuffle=True, random_state=42)
    folds = [(Prep().fit(Xtr.iloc[a], ytr[a]), a, b) for a, b in skf.split(Xtr, ytr)]
    best = (np.inf, None)
    for p in GRID[model]:
        losses = []
        for pr, a, b in folds:
            clf = make(model, p).fit(pr(Xtr.iloc[a]), ytr[a])
            losses.append(log_loss(ytr[b], clf.predict_proba(pr(Xtr.iloc[b])), labels=[0, 1]))
        if np.mean(losses) < best[0]: best = (np.mean(losses), p)
    return best
def train_D1p(src, models, log):
    Xs, cos = load_xy(src); Xt, cot = load_xy(OTHER[src])
    tr = (cos.partition == "train").values
    keep = tr & (cos.end_state.values != "icu_death")         # exclude ICU deaths only
    y = (cos.state7 == 2).astype(int).values                  # still in ICU at day 7 (= ICU LoS > 7 d for these patients)
    Xtr, ytr = Xs[keep].reset_index(drop=True), y[keep]
    say(f"R2 train D1p {src}: at-risk {len(cos)}, train {tr.sum()}, ICU deaths removed {int((tr & ~keep).sum())}, "
        f"post-ICU hospital deaths kept {int((keep & (cos.hosp_survivor.values == 0)).sum())}, prevalence {ytr.mean():.3f}")
    for m in models:
        f = PRED / f"{src}_{W}h_D1p_{m}.parquet"
        if f.exists() and not ARGS.retrain:
            say("R2 re-using", f.name); continue
        t = time.time()
        cvl, p = cv_select(m, Xtr, ytr)
        prep = Prep().fit(Xtr, ytr); clf = make(m, p).fit(prep(Xtr), ytr)
        a = pd.DataFrame({"stay_id": cos.stay_id, "partition": cos.partition, "state7": cos.state7, "hosp_survivor": cos.hosp_survivor,
                          "p": clf.predict_proba(prep(Xs))[:, 1]})
        b = pd.DataFrame({"stay_id": cot.stay_id, "partition": "external", "state7": cot.state7, "hosp_survivor": cot.hosp_survivor,
                          "p": clf.predict_proba(prep(Xt))[:, 1]})
        pd.concat([a, b]).to_parquet(f, index=False)
        log[f"D1p_{src}_{m}"] = dict(params=p, cv_logloss=float(cvl), n_train=int(len(ytr)), prevalence_train=float(ytr.mean()),
                                    n_icu_deaths_removed=int((tr & ~keep).sum()), seconds=round(time.time() - t))
        say(f"R2 trained D1p {src} {m}: {log[f'D1p_{src}_{m}']}")

def run_R2(log):
    for src in ("mimiciii", "mimiciv"):
        try: train_D1p(src, ["LR", "XGB"], log)
        except FileNotFoundError as e: say("R2: cannot train D1p for", src, "-", e)
    rows, pairs = [], []
    for src in ("mimiciii", "mimiciv"):
        of = overlap_free(OTHER[src])
        for m in ("LR", "XGB"):
            P = {d: load_pred(src, d, m) for d in ("D1p", "D1", "D2")}
            if P["D1p"] is None: say("R2: no D1p", src, m); continue
            for cohort_name, part in (("internal", "test"), ("external", "external"), ("external_overlap_free", "external")):
                ids, y, _, _ = subset(P["D1p"], part)
                s = np.ones(len(ids), bool)
                if cohort_name == "external_overlap_free":
                    if of is None: continue
                    s = of.reindex(ids).fillna(False).values
                if s.sum() < 50: continue
                pp = {}
                for d, df in P.items():
                    if df is None: continue
                    pp[d] = df[df.partition == part].set_index("stay_id").p.reindex(ids).values[s]
                yy = y[s]
                for d, p in pp.items():
                    r = metric_block(yy, p, ("R2", src, m, cohort_name))      # same resamples for every design
                    rows.append(dict(source=src, cohort=cohort_name, population="all_at_risk", design=d, model=m, n=int(s.sum()),
                                     prevalence=yy.mean(), mean_pred=p.mean(), **r))
                    say(f"R2 {src} {d:3s}-{m:3s} {cohort_name:22s} AUROC {r['auroc']:.3f} Brier {r['brier']:.4f} O/E {r['oe']:.2f} "
                        f"CITL {r['citl']:+.2f} slope {r['slope']:.2f}")
                for comp in ("D1", "D2"):
                    if comp not in pp: continue
                    for r in paired(yy, pp["D1p"], pp[comp], ("R2pair", src, m, cohort_name)):
                        pairs.append(dict(source=src, cohort=cohort_name, model=m, design="D1p", comparator=comp, n=int(s.sum()), **r))
    return {"R2": pd.DataFrame(rows), "R2_pairs": bh(pd.DataFrame(pairs))}

# ================================================================ R3 bed occupancy
def boot_sums(V, key, n_boot):
    """ordinary nonparametric bootstrap (resample counts as weights) of column sums of V, identical resamples for every column"""
    n = len(V); rng = RNG(*key); out = []
    for c in range(0, n_boot, 50):
        k = min(50, n_boot - c)
        Wm = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(k)]).astype(float)   # resample counts
        out.append(Wm @ V)
    return np.vstack(out)
def run_R3():
    rows = []
    for src in ("mimiciii", "mimiciv"):
        preds = available(src)
        if not preds: continue
        tgt = OTHER[src]
        for cohort_name, part, db in (("internal", "test", src), ("external", "external", tgt)):
            base = next(iter(preds.values())); ids = base[base.partition == part].stay_id.values
            keys, cols = [], []
            for k, df in preds.items():
                p = df[df.partition == part].set_index("stay_id").p.reindex(ids).values
                if np.isnan(p).any(): say("R3: skipping", k, "(stays missing)"); continue
                keys.append(k); cols.append(p)
            y = (base[base.partition == part].set_index("stay_id").state7.reindex(ids).values == 2).astype(float)
            V = np.column_stack(cols + [y])
            co = cohort(db).set_index("stay_id").reindex(ids)
            groups = [("overall", "all", np.ones(len(ids), bool))]
            for g, s in co.groupby("first_careunit").groups.items():
                groups.append(("first_careunit", g, np.isin(ids, s)))
            if cohort_name == "external":
                it = pd.to_datetime(co.intime)
                for mth in range(1, 13): groups.append(("intime_month", f"{mth:02d}", (it.dt.month == mth).values))
                for qt in range(1, 5): groups.append(("intime_quarter", f"Q{qt}", (it.dt.quarter == qt).values))
                if db == "mimiciv" and "anchor_year_group" in co:
                    for g in sorted(co.anchor_year_group.dropna().astype(str).unique()):
                        groups.append(("era_anchor_year_group", g, (co.anchor_year_group.astype(str) == g).values))
                if db == "mimiciii" and "dbsource" in co:
                    for g in sorted(co.dbsource.dropna().astype(str).unique()):
                        groups.append(("era_dbsource", g, (co.dbsource.astype(str) == g).values))
                of = overlap_free(db)
                if of is not None:
                    f = of.reindex(ids).fillna(False).values
                    groups += [("overlap", "overlap_free", f), ("overlap", "overlap_period", ~f)]
            for fam, g, s in groups:
                if s.sum() < 30: continue
                Vs = V[s]; E = Vs[:, :-1].sum(0); O = Vs[:, -1].sum()
                bs = boot_sums(Vs, ("R3", src, cohort_name, fam, g), B)
                Eb, Ob = bs[:, :-1], bs[:, -1:]
                with np.errstate(divide="ignore", invalid="ignore"):
                    rel_b = (Eb - Ob) / Ob
                for j, (d, m) in enumerate(keys):
                    rows.append(dict(source=src, cohort=cohort_name, grouping=fam, group=g, design=d, model=m, n=int(s.sum()),
                                     observed=O, expected=E[j], abs_error=E[j] - O,
                                     abs_error_lo=np.percentile(Eb[:, j] - Ob[:, 0], 2.5), abs_error_hi=np.percentile(Eb[:, j] - Ob[:, 0], 97.5),
                                     rel_error=(E[j] - O) / O if O > 0 else np.nan,
                                     rel_error_lo=np.nanpercentile(rel_b[:, j], 2.5) if O > 0 else np.nan,
                                     rel_error_hi=np.nanpercentile(rel_b[:, j], 97.5) if O > 0 else np.nan,
                                     expected_lo=np.percentile(Eb[:, j], 2.5), expected_hi=np.percentile(Eb[:, j], 97.5),
                                     observed_lo=np.percentile(Ob, 2.5), observed_hi=np.percentile(Ob, 97.5)))
            ov = [r for r in rows if r["source"] == src and r["cohort"] == cohort_name and r["grouping"] == "overall"]
            say(f"R3 {src} {cohort_name}: " + "  ".join(f"{r['design']}-{r['model']} {r['rel_error']:+.1%}" for r in ov))
    return {"R3": pd.DataFrame(rows)}

# ================================================================ R4 target-data intercept update
def run_R4():
    rows = []
    for src in ("mimiciii", "mimiciv"):
        preds = available(src)
        if not preds: continue
        tgt = OTHER[src]; of = overlap_free(tgt)
        base = next(iter(preds.values()))
        ids = np.sort(base[base.partition == "external"].stay_id.values)
        rng = np.random.default_rng(20260701)
        upd = np.zeros(len(ids), bool); upd[rng.permutation(len(ids))[: int(round(0.10 * len(ids)))]] = True
        alt = [np.random.default_rng(20260701 + 1 + r).permutation(len(ids))[: int(round(0.10 * len(ids)))] for r in range(100)]
        y = (base[base.partition == "external"].set_index("stay_id").state7.reindex(ids).values == 2).astype(int)
        f_of = of.reindex(ids).fillna(False).values if of is not None else None
        say(f"R4 {src}->{tgt}: update set {upd.sum()} (prev {y[upd].mean():.3f}), evaluation set {(~upd).sum()}")
        for (d, m), df in preds.items():
            p = df[df.partition == "external"].set_index("stay_id").p.reindex(ids).values
            if np.isnan(p).any(): continue
            a = citl(y[upd], p[upd])                              # intercept-only update (logit offset)
            rc = _lr_unpen().fit(lp(p[upd]).reshape(-1, 1), y[upd])   # secondary: intercept + slope
            versions = {"original": p, "intercept_update": expit(a + lp(p)), "intercept_slope_update": rc.predict_proba(lp(p).reshape(-1, 1))[:, 1]}
            # spread over 100 other random 10 % update sets (intercept only, O/E on their own remaining 90 %)
            spread = []
            for ix in alt:
                u = np.zeros(len(ids), bool); u[ix] = True
                aa = citl(y[u], p[u]); spread.append(oe(y[~u], expit(aa + lp(p[~u]))))
            for sub_name in ("remaining_90pct", "remaining_90pct_overlap_free"):
                s = ~upd
                if sub_name.endswith("overlap_free"):
                    if f_of is None: continue
                    s = s & f_of
                if s.sum() < 50: continue
                # O/E and Brier: 1000 multinomial-weight resamples shared by all versions (paired differences come free);
                # CITL: first B_SLOPE ordinary resamples; AUROC is unchanged by a monotone update (point estimate only)
                ys = y[s].astype(float); vs = {v: pv[s] for v, pv in versions.items()}; names = list(vs)
                V = np.column_stack([ys] + [vs[v] for v in names] + [(vs[v] - ys) ** 2 for v in names])
                S_ = boot_sums(V, ("R4", src, sub_name, d, m), B); k_ = len(names)
                Sy, Sp, Sb = S_[:, :1], S_[:, 1:1 + k_], S_[:, 1 + k_:]
                OEb = Sy / Sp; BRb = Sb / s.sum(); ALb = np.abs(np.log(OEb))
                rngc = RNG("R4citl", src, sub_name, d, m); cb = {v: [] for v in names}
                for _ in range(B_SLOPE):
                    i = rngc.integers(0, s.sum(), s.sum())
                    for v in names: cb[v].append(citl(ys[i], vs[v][i]))
                auc = roc_auc_score(ys, vs["original"]) if 0 < ys.sum() < len(ys) else np.nan
                for j, ver in enumerate(names):
                    pv_ = vs[ver]
                    row = dict(source=src, design=d, model=m, evaluation_set=sub_name, version=ver, n_update=int(upd.sum()), n=int(s.sum()),
                               prevalence=ys.mean(), mean_pred=pv_.mean(), intercept_shift=a if ver == "intercept_update" else np.nan,
                               oe=oe(ys, pv_), oe_lo=np.percentile(OEb[:, j], 2.5), oe_hi=np.percentile(OEb[:, j], 97.5),
                               brier=brier(ys, pv_), brier_lo=np.percentile(BRb[:, j], 2.5), brier_hi=np.percentile(BRb[:, j], 97.5),
                               citl=citl(ys, pv_), citl_lo=np.nanpercentile(cb[ver], 2.5), citl_hi=np.nanpercentile(cb[ver], 97.5),
                               slope=slope(ys, pv_), auroc=auc)
                    if ver == "intercept_update" and sub_name == "remaining_90pct":
                        row.update(oe_100splits_median=np.median(spread), oe_100splits_p2_5=np.percentile(spread, 2.5),
                                   oe_100splits_p97_5=np.percentile(spread, 97.5))
                    if ver != "original":
                        db_ = BRb[:, j] - BRb[:, 0]; da_ = ALb[:, j] - ALb[:, 0]
                        row.update(brier_diff_vs_original=row["brier"] - brier(ys, vs["original"]),
                                   brier_diff_lo=np.percentile(db_, 2.5), brier_diff_hi=np.percentile(db_, 97.5),
                                   abs_log_oe_diff_vs_original=abs(np.log(row["oe"])) - abs(np.log(oe(ys, vs["original"]))),
                                   abs_log_oe_diff_lo=np.percentile(da_, 2.5), abs_log_oe_diff_hi=np.percentile(da_, 97.5))
                    rows.append(row)
            r0 = [r for r in rows if r["source"] == src and r["design"] == d and r["model"] == m and r["evaluation_set"] == "remaining_90pct"]
            say(f"R4 {src} {d:5s}-{m:4s} O/E " + "  ".join(f"{r['version']} {r['oe']:.2f}" for r in r0))
    return {"R4": pd.DataFrame(rows)}

# ================================================================ R5 nearest-neighbour baselines for the LLM comparison
LABELS = {"age": "age", "heart rate": "heart_rate", "respiratory rate": "respiratory_rate", "SpO2": "spo2",
          "systolic bp": "systolic_bp", "diastolic bp": "diastolic_bp", "mean bp": "mean_bp", "temperature": "temperature",
          "GCS eye": "gcs_eye", "GCS verbal": "gcs_verbal", "GCS motor": "gcs_motor", "FiO2": "fio2", "PEEP": "peep",
          "tidal volume": "tidal_volume", "lactate": "lactate", "creatinine": "creatinine", "BUN": "blood_urea_nitrogen",
          "sodium": "sodium", "potassium": "potassium", "chloride": "chloride", "bicarbonate": "bicarbonate", "glucose": "glucose",
          "WBC": "wbc", "hemoglobin": "hemoglobin", "hematocrit": "hematocrit", "platelets": "platelets", "INR": "inr", "PT": "pt",
          "PTT": "ptt", "bilirubin": "bilirubin", "ALT": "alt", "AST": "ast", "ALP": "alp", "pH": "ph", "PaO2": "po2",
          "PaCO2": "pco2", "base excess": "base_excess", "calcium": "calcium", "phosphate": "phosphate", "magnesium": "magnesium"}
NUM = r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?"
PART = re.compile(rf"^(?P<lab>[A-Za-z][A-Za-z0-9 /]*?) (?P<v>{NUM})(?: \((?P<lo>{NUM})-(?P<hi>{NUM})\))?")
def parse_text(t):
    """case/example text (mean (min-max) over the first 24 h) -> {feature column: value}; std/range are not in the text"""
    out, n_part, n_ok = {}, 0, 0
    for part in t.split("; "):
        part = part.strip(); n_part += 1
        if part in ("male", "female"): out["male"] = 1.0 if part == "male" else 0.0; n_ok += 1; continue
        m = PART.match(part)
        if not m or m.group("lab") not in LABELS: continue
        v = LABELS[m.group("lab")]; x = float(m.group("v")); n_ok += 1
        if v == "age": out["age"] = x; continue
        out[f"{v}_mean"] = x
        out[f"{v}_min"] = float(m.group("lo")) if m.group("lo") else x
        out[f"{v}_max"] = float(m.group("hi")) if m.group("hi") else x
    return out, n_part, n_ok
def trim_examples(examples, k):          # identical to run_llm_benchmark_v2.trim_examples
    ex = list(examples)
    while len(ex) > k:
        for flag in (1, 0):
            idx = [i for i, e in enumerate(ex) if e["prolonged"] == flag]
            if idx and len(ex) > k: ex.pop(idx[-1])
    return ex

def run_R5(log):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import NearestNeighbors
    cf = LLM / "llm_cases_24h.jsonl"
    if not cf.exists(): say("R5: missing", cf); return {}
    cases = [json.loads(l) for l in open(cf, encoding="utf-8")]
    # ---- LLM predictions, validity rule of step 8
    llm, kused = {}, {}
    for f in sorted(glob.glob(str(LLM / "preds" / "*.json"))):
        name = Path(f).stem
        if name.endswith(".before_fix"): continue
        d = json.load(open(f))
        llm[name] = pd.Series({cid: (float(v["p"]) if v.get("p") is not None and "probability" in str(v.get("raw", "")) else np.nan)
                               for cid, v in d.items()})
        kused[name] = {cid: v.get("k") for cid, v in d.items()}
    trimmed_any = {n: sum(1 for c in cases if (kused[n].get(c["case_id"]) or 99) < len(c["examples"])) for n in llm if n.endswith("fewshot")}
    say("R5 LLM arms:", list(llm), "; few-shot cases with trimmed example lists:", trimmed_any)
    chk = {"n_cases": len(cases), "fewshot_cases_with_trimmed_examples": trimmed_any}
    meta = pd.DataFrame([dict(case_id=c["case_id"], tag=c["case_id"].split("_")[0], stay_id=int(c["case_id"].split("_")[1]),
                              direction=DIR[c["case_id"].split("_")[0]][2],
                              identical=any(e["text"].strip() == c["case_text"].strip() for e in c["examples"])) for c in cases]).set_index("case_id")
    chk["cases_with_identical_example_text"] = int(meta.identical.sum())
    arms = {f"LLM:{k}": v for k, v in llm.items()}
    knn = {}; parse_stats = []; agree = []
    for tag, (src, tgt, lab) in DIR.items():
        cs = [c for c in cases if c["case_id"].startswith(tag)]
        if not cs: continue
        # feature space: age, male and mean/min/max of every variable that appears in the texts (what the LLM saw);
        # median imputation + standardisation fitted on the SOURCE training partition (hospital survivors at risk at 24 h,
        # i.e. the D1 development population from which the few-shot examples were drawn)
        co_s = cohort(src); Xs = pd.read_parquet(J / "feat" / f"{src}_{W}h_agg.parquet"); Xs.index = co_s.stay_id.values
        cols = ["age", "male"] + [f"{v}_{s}" for v in LABELS.values() if v != "age" for s in ("mean", "min", "max")]
        cols = [c for c in cols if c in Xs.columns]
        trm = ((co_s.icu_los_days * 24 > W) & (co_s.partition == "train") & (co_s.hosp_survivor == 1)).values
        Xtr = Xs.loc[co_s.stay_id.values[trm], cols].astype(float)
        ytr = (co_s.icu_los_days.values[trm] > 7).astype(int)
        imp = SimpleImputer(strategy="median").fit(Xtr); sc = StandardScaler().fit(imp.transform(Xtr))
        Z = lambda D: sc.transform(imp.transform(pd.DataFrame(D).reindex(columns=cols).astype(float)))
        # (a) few-shot kNN
        for c in cs:
            pc, n1, n2 = parse_text(c["case_text"]); parse_stats.append(n2 / n1)
            zc = Z([pc])[0]
            arm_lists = {"all": c["examples"]}
            for name in llm:                  # only if that arm ever used fewer than all examples (otherwise identical to 'all')
                if name.endswith("fewshot") and trimmed_any.get(name):
                    k = kused[name].get(c["case_id"])
                    arm_lists[name] = trim_examples(c["examples"], k) if k is not None and 0 < k < len(c["examples"]) else c["examples"]
            for an, exs in arm_lists.items():
                pe = [parse_text(e["text"])[0] for e in exs]; ye = np.array([e["prolonged"] for e in exs], float)
                dist = np.sqrt(((Z(pe) - zc) ** 2).sum(1)); w = 1.0 / (dist + 1e-3)
                knn.setdefault("kNN:fewshot_w" + ("" if an == "all" else f"[{an}]"), {})[c["case_id"]] = float((w * ye).sum() / w.sum())
        # (b) kNN over the full source training set (actual feature values of the case, from the target release)
        co_t = cohort(tgt); Xt = pd.read_parquet(J / "feat" / f"{tgt}_{W}h_agg.parquet"); Xt.index = co_t.stay_id.values
        ids = [int(c["case_id"].split("_")[1]) for c in cs]
        Zc = Z(Xt.reindex(ids)[cols]); Ztr = Z(Xtr)
        nn = NearestNeighbors(n_neighbors=25).fit(Ztr); dist, ind = nn.kneighbors(Zc)
        for k in (8, 25):
            d_, i_ = dist[:, :k], ind[:, :k]; w = 1.0 / (d_ + 1e-3)
            for c, pw, pu in zip(cs, (w * ytr[i_]).sum(1) / w.sum(1), ytr[i_].mean(1)):
                knn.setdefault(f"kNN:train_k{k}_w", {})[c["case_id"]] = float(pw)
                knn.setdefault(f"kNN:train_k{k}_unw", {})[c["case_id"]] = float(pu)
        # agreement of the parsed case text with this pipeline's feature file (scaled units; information only)
        Zp = Z([parse_text(c["case_text"])[0] for c in cs])
        agree.append(float(np.nanmedian(np.abs(Zp - Zc))))
        say(f"R5 {lab}: {len(cs)} cases, source-train survivors {trm.sum()}, kNN space {len(cols)} columns")
    chk["text_parts_parsed_share"] = float(np.mean(parse_stats)) if parse_stats else np.nan
    chk["median_abs_diff_scaled_text_vs_featurefile"] = agree
    arms.update({k: pd.Series(v) for k, v in knn.items()})
    # trained comparators (external predictions of the same stays), as in step 8
    for dm in ("D1_XGB", "D1_LR", "D1p_XGB", "D3_XGB", "D2_XGB"):
        d, m = dm.split("_"); parts = []
        for tag, (src, tgt, lab) in DIR.items():
            df = load_pred(src, d, m)
            if df is None: continue
            df = df[df.partition == "external"].set_index("stay_id").p
            mt = meta[meta.tag == tag]; parts.append(pd.Series(df.reindex(mt.stay_id.values).values, index=mt.index))
        if len(parts) == 2: arms[f"trained:{dm}"] = pd.concat(parts)
    # outcome (state7 == 2 in the target release; all LLM patients are hospital survivors -> same as LoS > 7 d)
    y_all = pd.concat([pd.Series((cohort(DIR[t][1]).set_index("stay_id").state7.reindex(meta[meta.tag == t].stay_id.values).values == 2).astype(float),
                                 index=meta[meta.tag == t].index) for t in DIR if (meta.tag == t).any()])
    chk["all_found_in_cohort"] = bool(cohort("mimiciv").stay_id.isin(meta.stay_id).sum() + cohort("mimiciii").stay_id.isin(meta.stay_id).sum() == len(meta))
    rows, pairs = [], []
    subsets = {"both": meta.index, "III->IV": meta.index[meta.direction == "III->IV"], "IV->III": meta.index[meta.direction == "IV->III"],
               "both_excl_identical_text": meta.index[~meta.identical],
               "III->IV_excl_identical_text": meta.index[(meta.direction == "III->IV") & ~meta.identical],
               "IV->III_excl_identical_text": meta.index[(meta.direction == "IV->III") & ~meta.identical]}
    llm_arms = [a for a in arms if a.startswith("LLM:")]
    for sn, idx in subsets.items():
        y = y_all.reindex(idx).values
        for an, s in arms.items():
            p = s.reindex(idx).values.astype(float); ok = ~np.isnan(p) & ~np.isnan(y)
            if ok.sum() < 20 or not 0 < y[ok].sum() < ok.sum(): continue
            r = metric_block(y[ok], p[ok], ("R5", sn, an), which=("auroc", "brier", "oe"))
            rows.append(dict(subset=sn, arm=an, n=int(ok.sum()), missing=int((~ok).sum()), prevalence=y[ok].mean(), mean_pred=p[ok].mean(),
                             distinct_values=int(len(np.unique(p[ok]))), auprc=average_precision_score(y[ok], p[ok]), **r))
        # pairs: every LLM arm vs every kNN arm and vs D1-XGB; kNN arms vs D1-XGB
        comps = [a for a in arms if a.startswith("kNN:") and "[" not in a] + [a for a in ("trained:D1_XGB",) if a in arms]
        plan = [(la, c) for la in llm_arms for c in comps]
        for la in llm_arms:                       # the few-shot kNN built on exactly the examples this arm saw
            if f"kNN:fewshot_w[{la[4:]}]" in arms: plan.append((la, f"kNN:fewshot_w[{la[4:]}]"))
        if "trained:D1_XGB" in arms: plan += [(c, "trained:D1_XGB") for c in comps if c.startswith("kNN:")]
        for a1, a2 in plan:
            p1 = arms[a1].reindex(idx).values.astype(float); p2 = arms[a2].reindex(idx).values.astype(float)
            ok = ~np.isnan(p1) & ~np.isnan(p2) & ~np.isnan(y)
            if ok.sum() < 20 or not 0 < y[ok].sum() < ok.sum(): continue
            for r in paired(y[ok], p1[ok], p2[ok], ("R5pair", sn, a1, a2), metrics=("auroc", "brier")):
                pairs.append(dict(subset=sn, arm=a1, comparator=a2, n=int(ok.sum()), **r))
    log["R5_checks"] = chk; say("R5 checks:", chk)
    R = pd.DataFrame(rows)
    if len(R):
        pd.set_option("display.width", 220)
        print(R[R.subset == "both"][["arm", "n", "auroc", "auroc_lo", "auroc_hi", "brier", "oe"]].round(3).to_string(index=False), flush=True)
    return {"R5": R, "R5_pairs": bh(pd.DataFrame(pairs))}

# ================================================================ R6 simulation (no MIMIC data)
DERIVATION = r"""# Why survivor-trained probabilities differ from the target probability (R6)

Notation, for a patient still in the ICU at the landmark (the at-risk population, where the model is used):
X features at the landmark; Y the state at day 7 (0 = left the ICU alive, 1 = died in the ICU, 2 = still in the ICU);
Z = 1{Y = 2} (prolonged stay); S = 1 if the patient is alive at hospital discharge (the survivor-only selection).
Write pi_y(X) = P(Y = y | X) and s_y(X) = P(S = 1 | Y = y, X). An ICU death before day 7 is never a survivor: s_1(X) = 0.

**Target (what is needed at prediction time):** pi_2(X) = P(Z = 1 | X).

**What a survivor-only model estimates (Bayes' rule):**

    q(X) = P(Z = 1 | X, S = 1) = P(S = 1 | Z = 1, X) P(Z = 1 | X) / P(S = 1 | X)
         = s_2 pi_2 / (s_0 pi_0 + s_2 pi_2),                      because P(S = 1 | X) = s_0 pi_0 + 0 * pi_1 + s_2 pi_2.

On the logit scale:

    logit q(X)    = log(pi_2 / pi_0) + log(s_2 / s_0)
    logit pi_2(X) = log(pi_2 / (pi_0 + pi_1))
    logit q(X) - logit pi_2(X) = log(1 + pi_1 / pi_0)  +  log(s_2 / s_0)
                                 [removal of ICU deaths, >= 0]   [post-ICU deaths, usually <= 0]

Consequences:
1. q(X) = pi_2(X) for every X only if pi_1(X) = 0 (no deaths in the ICU before day 7) and s_2(X) = s_0(X)
   (post-ICU death is unrelated to being still in the ICU at day 7). Otherwise the survivor-only model is calibrated in
   survivors (its own population) but not in the at-risk population in which it is applied.
2. The first term over-predicts, and most for patients with a high ICU-death risk relative to their chance of leaving
   alive (pi_1/pi_0 large). When ICU-death risk and prolonged-stay risk are correlated, this distortion varies with X,
   so it is not a constant shift: an intercept update cannot remove it, and calibration slope and the ranking
   (AUROC) can change as well.
3. The second term (patients still in the ICU at day 7 are more likely to die later in hospital, s_2 < s_0) pulls the
   other way; the net error depends on both mechanisms, so its sign cannot be assumed in advance.
4. Summed over the at-risk population, sum_i q(X_i) also counts patients who die in the ICU (observed Z = 0), so the
   expected number of occupied beds at day 7 is biased (R3).
5. Excluding only ICU deaths (design D1p, R2) removes the selection on Y = 1 but keeps patients who die after ICU
   discharge: P(Z = 1 | X, Y != 1) = pi_2 / (pi_0 + pi_2), i.e. the first term remains and only the second disappears.
   Modelling all three states (D3) or the cause-specific hazards (D4) targets pi_2(X) directly.

The simulation in R6 (`res/reviewer_R6_simulation.csv`) generates data from exactly this structure (multinomial model
for Y with correlated linear predictors for ICU death and prolonged stay, post-ICU death depending on Y and X) and
reports, for D1, D1p, D2 and D3 fitted by logistic regression, the calibration (O/E, CITL, slope), Brier score and AUROC
on all at-risk patients, together with the oracle Brier score of pi_2(X) and the mean absolute difference between the
fitted D1 probabilities and the analytic q(X) above (`d1_vs_q_mae`, which should be close to 0).
"""

def run_R6():
    (J / "R6_derivation.md").write_text(DERIVATION, encoding="utf-8")
    from sklearn.linear_model import LogisticRegression as LR_
    def lr():
        try: return LR_(penalty=None, max_iter=500)
        except Exception: return LR_(C=np.inf, max_iter=500)
    PREV2 = 0.18; NTR, NTE, P_ = ARGS.sim_ntrain, 50000, 6
    death_grid = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]
    rho_grid = [0.0, 0.25, 0.5, 0.75, 0.9]
    # post-ICU hospital death (after leaving the ICU alive, or after day 7 for patients still in the ICU):
    # logit P = a1 + shift + LP_death(X) + log-OR * 1{still in ICU at day 7}
    scen = {"no_post_icu_death": None, "post_icu_death": (-0.5, 1.0)}
    b2 = np.zeros(P_); b2[0] = 1.0
    def model_probs(X, a1, a2, rho):
        b1 = np.zeros(P_); b1[0] = rho; b1[1] = np.sqrt(1 - rho ** 2)
        e1 = np.exp(a1 + 1.0 * X @ b1); e2 = np.exp(a2 + X @ b2); den = 1 + e1 + e2
        return np.column_stack([1 / den, e1 / den, e2 / den]), X @ b1
    def tune(rho, prev_d, rng):
        """intercepts giving the target 7-day ICU-death and prolonged-stay prevalences (alternating 1-D root finding)"""
        X = rng.standard_normal((100000, P_)); b1 = np.zeros(P_); b1[0] = rho; b1[1] = np.sqrt(1 - rho ** 2)
        l1, l2 = X @ b1, X @ b2; a1, a2 = np.log(prev_d), np.log(PREV2)
        pr = lambda a1, a2, j: (np.exp([a1 + l1, a2 + l2][j - 1]) / (1 + np.exp(a1 + l1) + np.exp(a2 + l2))).mean()
        for _ in range(12):
            a1 = brentq(lambda a: pr(a, a2, 1) - prev_d, -15, 5, xtol=1e-6)
            a2 = brentq(lambda a: pr(a1, a, 2) - PREV2, -15, 5, xtol=1e-6)
        return a1, a2
    def draw(n, a1, a2, rho, sc, rng):
        X = rng.standard_normal((n, P_)); pi, l1 = model_probs(X, a1, a2, rho)
        u = rng.random(n); Y = (u > pi[:, 0]).astype(int) + (u > pi[:, 0] + pi[:, 1]).astype(int)
        if sc is None: s0 = s2 = np.ones(n)
        else:
            sh, orr = sc
            s0 = 1 - expit(a1 + sh + l1); s2 = 1 - expit(a1 + sh + l1 + orr)
        S = np.where(Y == 1, 0, (rng.random(n) < np.where(Y == 2, s2, s0)).astype(int))
        q = s2 * pi[:, 2] / (s0 * pi[:, 0] + s2 * pi[:, 2])
        return X, Y, S, pi, q
    rows = []; t = time.time()
    for prev_d in death_grid:
        for rho in rho_grid:
            a1, a2 = tune(rho, prev_d, RNG("R6tune", prev_d, rho))
            for sn, sc in scen.items():
                acc = []
                for rep in range(ARGS.sim_reps):
                    rng = RNG("R6", prev_d, rho, sn, rep)
                    Xa, Ya, Sa, _, _ = draw(NTR, a1, a2, rho, sc, rng)
                    Xe, Ye, Se, pie, qe = draw(NTE, a1, a2, rho, sc, rng)
                    ye = (Ye == 2).astype(int); fits = {}
                    m = Sa == 1; fits["D1"] = lr().fit(Xa[m], (Ya[m] == 2).astype(int)).predict_proba(Xe)[:, 1]
                    m = Ya != 1; fits["D1p"] = lr().fit(Xa[m], (Ya[m] == 2).astype(int)).predict_proba(Xe)[:, 1]
                    fits["D2"] = lr().fit(Xa, (Ya == 2).astype(int)).predict_proba(Xe)[:, 1]
                    fits["D3"] = lr().fit(Xa, Ya).predict_proba(Xe)[:, 2]
                    fits["oracle"] = pie[:, 2]
                    for d, p in fits.items():
                        r = dict(design=d, oe=oe(ye, p), citl=citl(ye, p), slope=slope(ye, p), brier=brier(ye, p),
                                 auroc=roc_auc_score(ye, p), ece=ece(ye, p), mean_pred_icu_deaths=p[Ye == 1].mean(),
                                 oe_in_survivors=oe(ye[Se == 1], p[Se == 1]),
                                 expected_minus_observed_per_1000=1000 * (p.sum() - ye.sum()) / len(ye))
                        if d == "D1": r["d1_vs_q_mae"] = float(np.mean(np.abs(p - qe)))
                        acc.append(r)
                    acc.append(dict(design="_data", icu_death7=(Ye == 1).mean(), prolonged7=ye.mean(), hosp_survivor=Se.mean(),
                                    post_icu_death=((Ye != 1) & (Se == 0)).mean()))
                A = pd.DataFrame(acc); dat = A[A.design == "_data"]
                for d, g in A[A.design != "_data"].groupby("design", sort=False):
                    row = dict(icu_death_prevalence_target=prev_d, rho_death_prolonged=rho, scenario=sn, design=d, reps=ARGS.sim_reps,
                               n_train=NTR, n_test=NTE, icu_death7_obs=dat.icu_death7.mean(), prolonged7_obs=dat.prolonged7.mean(),
                               hosp_survivor_obs=dat.hosp_survivor.mean(), post_icu_death_obs=dat.post_icu_death.mean())
                    for k in g.columns.drop("design"):
                        v = g[k].dropna()
                        if not len(v): continue
                        row[k] = v.mean(); row[k + "_p2_5"] = np.percentile(v, 2.5); row[k + "_p97_5"] = np.percentile(v, 97.5)
                    rows.append(row)
            d1 = [r for r in rows if r["icu_death_prevalence_target"] == prev_d and r["rho_death_prolonged"] == rho and r["design"] == "D1"]
            say(f"R6 death {prev_d:.2f} rho {rho:.2f}: D1 O/E " + ", ".join(f"{r['scenario']} {r['oe']:.2f}" for r in d1) + f"  ({time.time() - t:.0f}s)")
    return {"R6": pd.DataFrame(rows)}

# ================================================================ driver
OUTFILES = {"R1": ["R1"], "R2": ["R2", "R2_pairs"], "R3": ["R3"], "R4": ["R4"], "R5": ["R5", "R5_pairs"], "R6": ["R6"]}
def out_path(tab): return RES / ("reviewer_R6_simulation.csv" if tab == "R6" else f"reviewer_{W}h_{tab}.csv")

def main():
    global ARGS, ROOT, J, PRED, RES, LLM, M4, B, B_SLOPE
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default="R1,R2,R3,R4,R5,R6", help="comma-separated subset, e.g. R1,R3")
    ap.add_argument("--force", action="store_true", help="recompute analyses whose output CSV exists")
    ap.add_argument("--retrain", action="store_true", help="R2: retrain D1p even if its predictions exist")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples (default 1000)")
    ap.add_argument("--boot-slope", type=int, default=300, help="resamples for CITL/slope (default 300)")
    ap.add_argument("--sim-reps", type=int, default=20, help="R6 Monte Carlo repetitions per grid cell")
    ap.add_argument("--sim-ntrain", type=int, default=20000, help="R6 training sample size")
    ap.add_argument("--root", default=None, help="Code folder (default: parent of this script's folder)")
    ARGS = ap.parse_args()
    ROOT = Path(ARGS.root).resolve() if ARGS.root else Path(__file__).resolve().parents[1]
    J = ROOT / "jbi"; PRED = J / "res" / "pred"; RES = J / "res"; LLM = ROOT / "llm_v2"; M4 = ROOT / "mimic-iv-2.2"
    RES.mkdir(parents=True, exist_ok=True); PRED.mkdir(parents=True, exist_ok=True)
    B, B_SLOPE = ARGS.boot, min(ARGS.boot_slope, ARGS.boot)
    lf = RES / f"reviewer_{W}h_log.json"
    log = json.load(open(lf)) if lf.exists() else {}
    say(f"root {ROOT}; bootstrap {B} (CITL/slope {B_SLOPE}); analyses {ARGS.only}")
    funcs = {"R1": run_R1, "R2": lambda: run_R2(log), "R3": run_R3, "R4": run_R4, "R5": lambda: run_R5(log), "R6": run_R6}
    for R in [r.strip().upper() for r in ARGS.only.split(",") if r.strip()]:
        if R not in funcs: say("unknown analysis", R); continue
        if out_path(OUTFILES[R][0]).exists() and not ARGS.force:
            say(f"{R}: {out_path(OUTFILES[R][0]).name} exists -> skipped (use --force)"); continue
        t = time.time(); say(f"===== {R} start")
        try:
            res = funcs[R]()
        except Exception as e:
            import traceback; traceback.print_exc()
            log[R] = dict(status="error", error=f"{type(e).__name__}: {e}", finished=time.strftime("%Y-%m-%d %H:%M:%S"))
            json.dump(log, open(lf, "w"), indent=1, default=str); continue
        files = []
        for tab, df in res.items():
            if df is None or not len(df): say(f"{R}: table {tab} empty, not written"); continue
            df.to_csv(out_path(tab), index=False); files.append(out_path(tab).name)
        if R == "R6": files.append("../R6_derivation.md")
        log[R] = dict(status="ok" if files else "empty", files=files, rows={k: int(len(v)) for k, v in res.items() if v is not None},
                      seconds=round(time.time() - t), bootstrap=B, bootstrap_slope=B_SLOPE, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        json.dump(log, open(lf, "w"), indent=1, default=str)
        say(f"===== {R} done in {time.time() - t:.0f}s -> {files}")
    say("ALL DONE; log:", lf)

if __name__ == "__main__":
    main()
