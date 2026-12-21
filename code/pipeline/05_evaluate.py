"""JBI revision, step 5: evaluate the four designs (aggregate results only; no patient-level output).

For every source release, design (D1-D4) and model (LR, XGB), on
  internal = source test partition,  external = whole at-risk cohort of the other release:
  - prolonged stay (still in ICU at day 7): AUROC, AUPRC, Brier, O/E, calibration intercept (CITL) and slope, ECE
    with bootstrap 95% CIs (1000 resamples; 300 for slope/intercept)
  - paired differences vs D1 (same model, same patients) with BH-adjusted p-values
  - calibration by quintile of predicted 7-day ICU-death risk (common stratifier: D3 XGB of the same source)
  - patients excluded by the survivor-only design (died in hospital): mean predicted risk vs observed
  - D1 in its own development population (survivors) vs in the full at-risk population
  - D3/D4: 7-day ICU-death discrimination; D4: prolonged stay at 3, 5, 10, 14 days
  - transportability after logistic recalibration fitted on the SOURCE validation partition
Writes jbi/res/eval_{W}h_*.csv and prints a compact summary.
Run (from Code):  python jbi\\05_evaluate.py 24
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
J = ROOT / "jbi"; PRED = J / "res" / "pred"; OUT = J / "res"
W = int(sys.argv[1]) if len(sys.argv) > 1 else 24
B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
B_SLOPE = 300
DESIGNS = ["D1", "D2", "D3", "D4", "D4raw"]; MODELS = ["LR", "XGB", "RF", "GRUD"]
rng = np.random.default_rng(2026)

def lp(p): return logit(np.clip(p, 1e-6, 1 - 1e-6))
def citl(y, p):
    o = lp(p)
    f = lambda a: np.sum(y - expit(a + o))
    try: return brentq(f, -10, 10)
    except ValueError: return np.nan
def slope(y, p):
    m = LogisticRegression(penalty=None, max_iter=200).fit(lp(p).reshape(-1, 1), y); return float(m.coef_[0, 0])
def ece(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))
FAST = {"auroc": roc_auc_score, "auprc": average_precision_score, "brier": lambda y, p: float(np.mean((p - y) ** 2)),
        "oe": lambda y, p: float(y.mean() / p.mean())}
SLOW = {"citl": citl, "slope": slope}

def boot_idx(n, b): return rng.integers(0, n, size=(b, n))
def metrics(y, p, idx, idx_s):
    out = {}
    for k, f in FAST.items():
        est = f(y, p); bs = np.array([f(y[i], p[i]) for i in idx if 0 < y[i].sum() < len(i)])
        out[k] = (est, *np.percentile(bs, [2.5, 97.5]))
    for k, f in SLOW.items():
        est = f(y, p); bs = np.array([f(y[i], p[i]) for i in idx_s if 0 < y[i].sum() < len(i)])
        out[k] = (est, *np.nanpercentile(bs, [2.5, 97.5]))
    out["ece"] = (ece(y, p), np.nan, np.nan)
    return out

def load(src, d, m):
    f = PRED / f"{src}_{W}h_{d}_{m}.parquet"
    return pd.read_parquet(f) if f.exists() else None

rows, pairs, subg, excl, hor, death, recal = [], [], [], [], [], [], []
for src in ["mimiciii", "mimiciv"]:
    base = load(src, "D3", "XGB")
    if base is None: print("missing predictions for", src); continue
    for cohort in ["internal", "external"]:
        sel = (base.partition == "test") if cohort == "internal" else (base.partition == "external")
        ids = base.loc[sel, "stay_id"].values
        b0 = base[sel].set_index("stay_id").loc[ids]
        y = (b0.state7.values == 2).astype(int); n = len(y)
        idx, idx_s = boot_idx(n, B), boot_idx(n, B_SLOPE)
        P = {}
        for d in DESIGNS:
            for m in MODELS:
                df = load(src, d, m)
                if df is None: continue
                df = df[df.partition.isin(["test"] if cohort == "internal" else ["external"])].set_index("stay_id").loc[ids]
                P[(d, m)] = df
                r = metrics(y, df.p.values, idx, idx_s)
                rows.append(dict(source=src, cohort=cohort, design=d, model=m, n=n, prevalence=y.mean(), mean_pred=df.p.mean(),
                                 **{f"{k}{s}": v[j] for k, v in r.items() for j, s in enumerate(["", "_lo", "_hi"])}))
                print(f"{src:9s} {cohort:8s} {d} {m:3s} AUROC {r['auroc'][0]:.3f} [{r['auroc'][1]:.3f},{r['auroc'][2]:.3f}]  "
                      f"Brier {r['brier'][0]:.4f}  O/E {r['oe'][0]:.2f} [{r['oe'][1]:.2f},{r['oe'][2]:.2f}]  CITL {r['citl'][0]:+.2f}  slope {r['slope'][0]:.2f}  ECE {r['ece'][0]:.3f}", flush=True)
                # 7-day ICU death (D3, D4)
                if "p_death7" in df:
                    yd = (df.state7.values == 1).astype(int)
                    death.append(dict(source=src, cohort=cohort, design=d, model=m, n=n, prevalence=yd.mean(), mean_pred=df.p_death7.mean(),
                                      auroc=roc_auc_score(yd, df.p_death7), auprc=average_precision_score(yd, df.p_death7),
                                      brier=float(np.mean((df.p_death7 - yd) ** 2)), oe=yd.mean() / df.p_death7.mean()))
                # D4 other horizons (observed: still in ICU at day h)
                if d.startswith("D4"):
                    co = pd.read_parquet(J / "data" / f"cohort_cr_{src if cohort == 'internal' else ('mimiciv' if src == 'mimiciii' else 'mimiciii')}.parquet",
                                         columns=["stay_id", "icu_los_days"]).set_index("stay_id").loc[ids]
                    for h in (3, 5, 7, 10, 14):
                        if f"S_{h}" not in df: continue
                        yh = (co.icu_los_days.values > h).astype(int)
                        hor.append(dict(source=src, cohort=cohort, design=d, model=m, horizon_d=h, prevalence=yh.mean(), mean_pred=df[f"S_{h}"].mean(),
                                        auroc=roc_auc_score(yh, df[f"S_{h}"]), brier=float(np.mean((df[f"S_{h}"] - yh) ** 2)), oe=yh.mean() / df[f"S_{h}"].mean()))
        # paired differences vs D1
        for m in MODELS:
            if ("D1", m) not in P: continue
            p1 = P[("D1", m)].p.values
            for d in DESIGNS[1:]:
                if (d, m) not in P: continue
                p2 = P[(d, m)].p.values
                for k in ("auroc", "brier"):
                    f = FAST[k]; est = f(y, p2) - f(y, p1)
                    bs = np.array([f(y[i], p2[i]) - f(y[i], p1[i]) for i in idx])
                    se = bs.std(ddof=1); pv = 2 * norm.sf(abs(est) / se) if se > 0 else np.nan
                    pairs.append(dict(source=src, cohort=cohort, model=m, design=d, metric=k, diff_vs_D1=est,
                                      lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=pv))
                est = abs(np.log(FAST["oe"](y, p2))) - abs(np.log(FAST["oe"](y, p1)))
                bs = np.array([abs(np.log(FAST["oe"](y[i], p2[i]))) - abs(np.log(FAST["oe"](y[i], p1[i]))) for i in idx])
                se = bs.std(ddof=1)
                pairs.append(dict(source=src, cohort=cohort, model=m, design=d, metric="abs_log_OE", diff_vs_D1=est,
                                  lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=2 * norm.sf(abs(est) / se) if se > 0 else np.nan))
        # calibration by quintile of predicted ICU-death risk (common stratifier)
        q = pd.qcut(b0.p_death7.values, 5, labels=False, duplicates="drop")
        for (d, m), df in P.items():
            for k in range(int(q.max()) + 1):
                s = q == k
                subg.append(dict(source=src, cohort=cohort, design=d, model=m, death_risk_quintile=k + 1, n=int(s.sum()),
                                 observed=y[s].mean(), mean_pred=df.p.values[s].mean(), oe=y[s].mean() / df.p.values[s].mean(),
                                 observed_icu_death7=(b0.state7.values[s] == 1).mean()))
        # patients the survivor-only design excludes (died in hospital), and D1 in its own population
        hs = b0.hosp_survivor.values == 1
        for (d, m), df in P.items():
            for grp, s in (("survivors", hs), ("died_in_hospital", ~hs), ("all", np.ones(n, bool))):
                if s.sum() < 20: continue
                excl.append(dict(source=src, cohort=cohort, design=d, model=m, group=grp, n=int(s.sum()), observed=y[s].mean(),
                                 mean_pred=df.p.values[s].mean(), oe=y[s].mean() / df.p.values[s].mean(),
                                 auroc=roc_auc_score(y[s], df.p.values[s]) if 0 < y[s].sum() < s.sum() else np.nan))
    # recalibration on the source validation partition, applied externally
    for d in DESIGNS:
        for m in MODELS:
            df = load(src, d, m)
            if df is None: continue
            va = df[df.partition == "val"]; ex = df[df.partition == "external"]
            yv = (va.state7.values == 2).astype(int); ye = (ex.state7.values == 2).astype(int)
            rc = LogisticRegression(penalty=None, max_iter=200).fit(lp(va.p.values).reshape(-1, 1), yv)
            pe = rc.predict_proba(lp(ex.p.values).reshape(-1, 1))[:, 1]
            recal.append(dict(source=src, design=d, model=m, oe_before=ye.mean() / ex.p.mean(), oe_after=ye.mean() / pe.mean(),
                              citl_before=citl(ye, ex.p.values), citl_after=citl(ye, pe), slope_before=slope(ye, ex.p.values), slope_after=slope(ye, pe),
                              brier_before=float(np.mean((ex.p.values - ye) ** 2)), brier_after=float(np.mean((pe - ye) ** 2)),
                              ece_before=ece(ye, ex.p.values), ece_after=ece(ye, pe)))

pr = pd.DataFrame(pairs)
if len(pr):
    o = np.argsort(pr.p.values); m_ = len(pr); adj = np.empty(m_); prev = 1.0
    for rank, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, pr.p.values[i] * m_ / rank); adj[i] = prev
    pr["p_bh"] = adj
for name, df in (("main", pd.DataFrame(rows)), ("pairs", pr), ("death_quintiles", pd.DataFrame(subg)), ("excluded_groups", pd.DataFrame(excl)),
                 ("d4_horizons", pd.DataFrame(hor)), ("death7", pd.DataFrame(death)), ("recalibration", pd.DataFrame(recal))):
    df.to_csv(OUT / f"eval_{W}h_{name}.csv", index=False)
print("\nwrote", OUT, "eval_%dh_*.csv" % W)
