"""JBI revision, step 9: additional evaluations requested by the methodology/statistics audit.
EVALUATION ONLY: re-uses the existing predictions in jbi/res/pred (no model is re-trained).
Writes aggregate CSVs only: jbi/res/extra_{W}h_*.csv

 A1  overlap-free cross-release evaluation (MIMIC-III and MIMIC-IV share 2008-2012 admissions):
       IV->III on MIMIC-III CareVue stays (2001-2008);  III->IV on MIMIC-IV stays with real admission year >= 2013
       (estimated as anchor_year_group start + (shifted admission year - anchor_year)).
 A3  death-risk quintiles with stratifiers that are NOT the model being evaluated (D3-LR and D4-LR p_death7,
       and the D3-XGB stratifier of the previous analysis), with bootstrap CIs for quintile O/E and for the
       top-quintile difference D1 minus Dk.
 A4  equal-footing recalibration: logistic (intercept + slope) recalibration fitted on the SOURCE validation partition
       for every design, applied to the internal test and external sets.
 A6  subgroups: sex, age group, race/ethnicity (n >= 100), first care unit.
 B9  decision curves (net benefit) for thresholds 0.05-0.40.
 B10 calibration curves: observed vs mean predicted in deciles of predicted risk (for figures).

Run (from Code):  python jbi\\09_extra_eval.py 24        (other windows optional: 6, 12, 48)
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit, logit
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
J = ROOT / "jbi"; PRED = J / "res" / "pred"; OUT = J / "res"
M3 = ROOT / "mimic-iii-clinical-database-1.4" / "mimic-iii-clinical-database-1.4"; M4 = ROOT / "mimic-iv-2.2"
W = int(sys.argv[1]) if len(sys.argv) > 1 else 24
B = int(sys.argv[2]) if len(sys.argv) > 2 else 500
DESIGNS = ["D1", "D2", "D3", "D4", "D4raw"]; MODELS = ["LR", "XGB", "RF", "GRUD"]
OTHER = {"mimiciii": "mimiciv", "mimiciv": "mimiciii"}
rng = np.random.default_rng(7)

def lp(p): return logit(np.clip(p, 1e-6, 1 - 1e-6))
def citl(y, p):
    o = lp(p)
    try: return brentq(lambda a: np.sum(y - expit(a + o)), -10, 10)
    except ValueError: return np.nan
def slope(y, p): return float(LogisticRegression(penalty=None, max_iter=200).fit(lp(p).reshape(-1, 1), y).coef_[0, 0])
def brier(y, p): return float(np.mean((p - y) ** 2))
def oe(y, p): return float(y.mean() / p.mean())
def ci(f, y, p, b=B):
    v = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i): v.append(f(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5]) if v else (np.nan, np.nan)

def load_pred(src, d, m):
    f = PRED / f"{src}_{W}h_{d}_{m}.parquet"
    return pd.read_parquet(f) if f.exists() else None

# ---------- cohort attributes (patient-level, stay on this PC; only aggregates are written)
def cohort_attrs(db):
    co = pd.read_parquet(J / "data" / f"cohort_cr_{db}.parquet")
    if db == "mimiciii":
        ad = pd.read_csv(M3 / "ADMISSIONS.csv.gz", usecols=["HADM_ID", "ETHNICITY"]).rename(columns={"HADM_ID": "hadm_id", "ETHNICITY": "race"})
        co = co.merge(ad, on="hadm_id", how="left")
        co["overlap_free"] = co.dbsource.astype(str).str.lower().eq("carevue")
    else:
        ad = pd.read_csv(M4 / "hosp" / "admissions.csv.gz", usecols=["hadm_id", "race"])
        pa = pd.read_csv(M4 / "hosp" / "patients.csv.gz", usecols=["subject_id", "anchor_year"])
        co = co.merge(ad, on="hadm_id", how="left").merge(pa, on="subject_id", how="left")
        start = pd.to_numeric(co.anchor_year_group.astype(str).str[:4], errors="coerce")
        co["real_year_lb"] = start + (pd.to_datetime(co.intime).dt.year - co.anchor_year)
        co["overlap_free"] = co.real_year_lb >= 2013
    r = co.race.astype(str).str.upper()
    co["race_group"] = np.select([r.str.contains("WHITE"), r.str.contains("BLACK"), r.str.contains("HISPANIC|LATINO"),
                                  r.str.contains("ASIAN")], ["White", "Black", "Hispanic/Latino", "Asian"], "Other/unknown")
    co["age_group"] = pd.cut(co.age, [0, 64.999, 79.999, 200], labels=["<65", "65-79", ">=80"]).astype(str)
    co["sex"] = np.where(co.male == 1, "male", "female")
    return co.set_index("stay_id")
ATTR = {db: cohort_attrs(db) for db in ("mimiciii", "mimiciv")}

rows_a1, rows_a3, rows_a4, rows_a6, rows_dca, rows_cal = [], [], [], [], [], []
for src in ("mimiciii", "mimiciv"):
    tgt = OTHER[src]
    preds = {(d, m): load_pred(src, d, m) for d in DESIGNS for m in MODELS}
    preds = {k: v for k, v in preds.items() if v is not None}
    if not preds: continue
    for cohort in ("internal", "external"):
        part = "test" if cohort == "internal" else "external"
        sub = {k: v[v.partition == part].set_index("stay_id") for k, v in preds.items()}
        any_df = next(iter(sub.values()))
        ids = any_df.index
        at = ATTR[src if cohort == "internal" else tgt].reindex(ids)
        y = (any_df["state7"].values == 2).astype(int)
        died = any_df["hosp_survivor"].values == 0
        P = {k: v.loc[ids, "p"].values for k, v in sub.items()}
        # ---- A1 overlap-free external
        if cohort == "external":
            of = at.overlap_free.values.astype(bool)
            for (d, m), p in P.items():
                for grp, s in (("overlap_free", of), ("overlap_period", ~of)):
                    if s.sum() < 50 or y[s].sum() < 5: continue
                    lo, hi = ci(roc_auc_score, y[s], p[s]); blo, bhi = ci(brier, y[s], p[s]); olo, ohi = ci(oe, y[s], p[s])
                    r = dict(source=src, design=d, model=m, subset=grp, n=int(s.sum()), prevalence=y[s].mean(), mean_pred=p[s].mean(),
                             auroc=roc_auc_score(y[s], p[s]), auroc_lo=lo, auroc_hi=hi, brier=brier(y[s], p[s]), brier_lo=blo, brier_hi=bhi,
                             oe=oe(y[s], p[s]), oe_lo=olo, oe_hi=ohi, citl=citl(y[s], p[s]), slope=slope(y[s], p[s]))
                    sd = s & died
                    if sd.sum() >= 30 and 0 < y[sd].sum() < sd.sum():
                        r.update(died_n=int(sd.sum()), died_obs=y[sd].mean(), died_pred=p[sd].mean(), died_auroc=roc_auc_score(y[sd], p[sd]))
                    if d != "D1" and ("D1", m) in P:
                        p1 = P[("D1", m)][s]; yy = y[s]; diffs = []
                        for _ in range(B):
                            i = rng.integers(0, len(yy), len(yy)); diffs.append(brier(yy[i], p[s][i]) - brier(yy[i], p1[i]))
                        r.update(brier_diff_vs_D1=brier(yy, p[s]) - brier(yy, p1), brier_diff_lo=np.percentile(diffs, 2.5), brier_diff_hi=np.percentile(diffs, 97.5))
                    rows_a1.append(r)
            print(src, "A1 overlap-free external n =", int(of.sum()), "of", len(of), flush=True)
        # ---- A3 independent stratifiers
        for strat_name in ("D3_LR", "D4_LR", "D3_XGB"):
            key = tuple(strat_name.split("_"))
            if key not in sub or "p_death7" not in sub[key]: continue
            q = pd.qcut(sub[key].loc[ids, "p_death7"].values, 5, labels=False, duplicates="drop")
            top = q == q.max()
            for (d, m), p in P.items():
                if f"{d}_{m}" == strat_name: continue           # never stratify a model by its own output
                for k in range(int(q.max()) + 1):
                    s = q == k
                    lo, hi = ci(oe, y[s], p[s])
                    rows_a3.append(dict(source=src, cohort=cohort, stratifier=strat_name, design=d, model=m, quintile=k + 1, n=int(s.sum()),
                                        observed=y[s].mean(), mean_pred=p[s].mean(), oe=oe(y[s], p[s]), oe_lo=lo, oe_hi=hi))
                if d != "D1" and ("D1", m) in P:
                    p1 = P[("D1", m)][top]; pk = p[top]; yy = y[top]; diffs = []
                    for _ in range(B):
                        i = rng.integers(0, len(yy), len(yy)); diffs.append(abs(np.log(oe(yy[i], pk[i]))) - abs(np.log(oe(yy[i], p1[i]))))
                    rows_a3.append(dict(source=src, cohort=cohort, stratifier=strat_name, design=d, model=m, quintile="top_diff_vs_D1",
                                        n=int(top.sum()), oe=oe(yy, pk), oe_D1=oe(yy, p1),
                                        abs_log_oe_diff=abs(np.log(oe(yy, pk))) - abs(np.log(oe(yy, p1))),
                                        oe_lo=np.percentile(diffs, 2.5), oe_hi=np.percentile(diffs, 97.5)))
        # ---- A6 subgroups
        for var in ("sex", "age_group", "race_group", "first_careunit"):
            for g, s in at.groupby(var).groups.items():
                s = np.isin(ids, s)
                if s.sum() < 100 or not (0 < y[s].sum() < s.sum()): continue
                for (d, m), p in P.items():
                    if m not in ("LR", "XGB") or d == "D4raw": continue
                    rows_a6.append(dict(source=src, cohort=cohort, variable=var, group=g, design=d, model=m, n=int(s.sum()),
                                        prevalence=y[s].mean(), auroc=roc_auc_score(y[s], p[s]), brier=brier(y[s], p[s]), oe=oe(y[s], p[s])))
        # ---- B9 decision curves, B10 calibration deciles
        for (d, m), p in P.items():
            for t in np.round(np.arange(0.05, 0.401, 0.025), 3):
                tp = ((p >= t) & (y == 1)).mean(); fp = ((p >= t) & (y == 0)).mean()
                rows_dca.append(dict(source=src, cohort=cohort, design=d, model=m, threshold=t, net_benefit=tp - fp * t / (1 - t),
                                     treat_all=y.mean() - (1 - y.mean()) * t / (1 - t)))
            dec = pd.qcut(p, 10, labels=False, duplicates="drop")
            for k in range(int(dec.max()) + 1):
                s = dec == k
                rows_cal.append(dict(source=src, cohort=cohort, design=d, model=m, decile=k + 1, n=int(s.sum()), mean_pred=p[s].mean(), observed=y[s].mean()))
    # ---- A4 equal-footing recalibration on the source validation partition
    for (d, m), df in preds.items():
        va = df[df.partition == "val"]; yv = (va.state7.values == 2).astype(int)
        rc = LogisticRegression(penalty=None, max_iter=200).fit(lp(va.p.values).reshape(-1, 1), yv)
        for cohort, part in (("internal", "test"), ("external", "external")):
            dd = df[df.partition == part]; yy = (dd.state7.values == 2).astype(int)
            for ver, pp in (("raw", dd.p.values), ("val_recalibrated", rc.predict_proba(lp(dd.p.values).reshape(-1, 1))[:, 1])):
                lo, hi = ci(oe, yy, pp); blo, bhi = ci(brier, yy, pp)
                rows_a4.append(dict(source=src, cohort=cohort, design=d, model=m, version=ver, n=len(yy), brier=brier(yy, pp), brier_lo=blo, brier_hi=bhi,
                                    oe=oe(yy, pp), oe_lo=lo, oe_hi=hi, citl=citl(yy, pp), slope=slope(yy, pp)))
    print(src, "done", flush=True)

for name, rows in (("A1_overlap_free", rows_a1), ("A3_independent_strata", rows_a3), ("A4_val_recalibration", rows_a4),
                   ("A6_subgroups", rows_a6), ("B9_decision_curves", rows_dca), ("B10_calibration_deciles", rows_cal)):
    pd.DataFrame(rows).to_csv(OUT / f"extra_{W}h_{name}.csv", index=False)
print("wrote", OUT, f"extra_{W}h_*.csv")
a1 = pd.DataFrame(rows_a1)
if len(a1):
    pd.set_option("display.width", 200)
    print(a1[(a1.subset == "overlap_free") & a1.model.isin(["LR", "XGB"])][["source", "design", "model", "n", "prevalence", "auroc", "brier", "oe", "slope"]].round(3).to_string(index=False))
