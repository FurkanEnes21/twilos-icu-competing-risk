"""JBI revision, step 4: train the four designs on one source release and predict on both releases.

  D1 survivor-only : train on patients alive at hospital discharge, y = ICU LoS > 7 d          (the original design)
  D2 naive         : train on everyone at risk,                  y = still in ICU at 7 d (death = 0)
  D3 multinomial   : train on everyone at risk,                  y = state at 7 d (0 left alive, 1 died in ICU, 2 still in ICU)
  D4 discrete-time competing risks: person-day data from the landmark to day 14, daily outcome
                     (0 still in ICU, 1 left alive, 2 died in ICU); gives cumulative incidence curves.
                     Daily hazards are recalibrated on the source validation partition (saved as D4);
                     the unrecalibrated version is saved as D4raw.

Same features, same feature selector (fitted on each design's own training data with y = prolonged),
same imputation/scaling, same model families (LR elastic net, XGBoost), no class weighting (calibration matters),
hyperparameters by 3-fold CV log-loss on the source training partition.
Predictions are made for ALL at-risk patients in the source (train/val/test) and in the target release.

Run (from Code):  python jbi\\04_train_designs.py mimiciii 24
                  python jbi\\04_train_designs.py mimiciv 24
Optional: designs/models as 3rd/4th arguments, e.g.  python jbi\\04_train_designs.py mimiciii 24 D1,D2 LR
Random forest (24 h only, D1-D3):  python jbi\\04_train_designs.py mimiciii 24 D1,D2,D3 RF
"""
import itertools, json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "jbi"))
from sel import AcademicFeatureSelector

J = ROOT / "jbi"; FEAT = J / "feat"; RES = J / "res" / "pred"; RES.mkdir(parents=True, exist_ok=True)
SRC = sys.argv[1]; W = int(sys.argv[2])
DESIGNS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["D1", "D2", "D3", "D4"]
MODELS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["LR", "XGB"]
TGT = "mimiciv" if SRC == "mimiciii" else "mimiciii"
MAXDAY = 14
HORIZONS = [3, 5, 7, 10, 14]

def xgb_device():
    try:
        XGBClassifier(n_estimators=2, device="cuda").fit(np.random.rand(20, 3), np.r_[np.zeros(10), np.ones(10)])
        return "cuda"
    except Exception:
        return "cpu"
DEV = xgb_device(); print("XGBoost device:", DEV, flush=True)

GRID = {"LR": [dict(C=c, l1_ratio=l) for c in (0.05, 0.5, 2.0) for l in (0.2, 0.8)],
        "RF": [dict(max_depth=d, min_samples_leaf=m) for d in (None, 12) for m in (5, 20)],
        "XGB": [dict(max_depth=d, min_child_weight=m) for d in (3, 5) for m in (1, 10)]}

def make(model, p, n_class):
    if model == "LR":
        return LogisticRegression(penalty="elasticnet", solver="saga", max_iter=2000, tol=1e-3, random_state=42, **p)
    if model == "RF":
        return RandomForestClassifier(n_estimators=500, max_features="sqrt", random_state=42, n_jobs=-1, **p)
    kw = dict(n_estimators=500, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
              device=DEV, random_state=42, n_jobs=4, **p)
    if n_class > 2: kw.update(objective="multi:softprob", num_class=n_class, eval_metric="mlogloss")
    else: kw.update(objective="binary:logistic", eval_metric="logloss")
    return XGBClassifier(**kw)

def load(db):
    co = pd.read_parquet(J / "data" / f"cohort_cr_{db}.parquet")
    X = pd.read_parquet(FEAT / f"{db}_{W}h_agg.parquet").reset_index(drop=True)
    at = (co.icu_los_days * 24 > W).values
    return X[at].reset_index(drop=True), co[at].reset_index(drop=True)

class Prep:
    """selector -> median imputation -> scaling, fitted on training rows only"""
    def fit(self, X, y):
        self.sel = AcademicFeatureSelector(random_state=42).fit(X, y)
        Z = self.sel.transform(X); self.imp = SimpleImputer(strategy="median").fit(Z)
        self.sc = StandardScaler().fit(self.imp.transform(Z)); return self
    def __call__(self, X): return self.sc.transform(self.imp.transform(self.sel.transform(X)))

# ---------- person-day expansion for D4
FIRST_DAY = W // 24 + 1                       # first (partial) day at risk after the landmark
DAYS = list(range(FIRST_DAY, MAXDAY + 1))
def person_days(Z, co):
    T = co.icu_los_days.values * 24.0
    dend = np.ceil(T / 24.0).astype(int)                       # day in which the ICU stay ends
    ev = np.where(co.end_state.values == "icu_death", 2, 1)
    rows, ys, ids = [], [], []
    for i in range(len(co)):
        last = min(dend[i], MAXDAY)
        for d in range(FIRST_DAY, last + 1):
            rows.append((i, d)); ys.append(ev[i] if d == dend[i] else 0); ids.append(i)
    idx = np.array([r[0] for r in rows]); day = np.array([r[1] for r in rows])
    return idx, day, np.array(ys)
def day_onehot(day):
    return np.stack([(day == d).astype(float) for d in DAYS], axis=1)
class HazardRecal:
    """multinomial logistic recalibration of the daily hazards (day-specific intercepts),
    fitted on the source VALIDATION partition; corrects drift that compounds over days"""
    def __init__(self, clf): self.clf = clf
    def raw(self, Z, day): return self.clf.predict_proba(np.hstack([Z, day_onehot(day)]))
    def feats(self, H, day):
        H = np.clip(H, 1e-6, 1)
        return np.hstack([np.log(H[:, 1:2] / H[:, 0:1]), np.log(H[:, 2:3] / H[:, 0:1]), day_onehot(day)])
    def fit(self, Z, day, y):
        self.rc = LogisticRegression(C=100.0, max_iter=2000).fit(self.feats(self.raw(Z, day), day), y); return self
    def predict_proba(self, X):
        Z, day = X[:, :-len(DAYS)], np.array(DAYS)[X[:, -len(DAYS):].argmax(1)]
        return self.rc.predict_proba(self.feats(self.raw(Z, day), day))
def d4_curves(clf, Z):
    """hazards for every patient and day -> survival and cumulative incidence at the horizons"""
    n = len(Z); S = np.ones(n); C1 = np.zeros(n); C2 = np.zeros(n); out = {}
    for d in DAYS:
        H = clf.predict_proba(np.hstack([Z, day_onehot(np.full(n, d))]))
        h1, h2 = H[:, 1], H[:, 2]
        C1 += S * h1; C2 += S * h2; S = S * (1 - h1 - h2)
        if d in HORIZONS:
            out[f"S_{d}"] = S.copy(); out[f"cif_disch_{d}"] = C1.copy(); out[f"cif_death_{d}"] = C2.copy()
    return out

# ---------- data
Xs, cos = load(SRC); Xt, cot = load(TGT)
tr = (cos.partition == "train").values
y_prol = (cos.state7 == 2).astype(int).values
y_d1 = (cos.icu_los_days > 7).astype(int).values
surv = (cos.hosp_survivor == 1).values
print(f"{SRC} {W}h at risk {len(cos)} (train {tr.sum()}), target {TGT} at risk {len(cot)}", flush=True)
mf = J / "res" / f"meta_{SRC}_{W}h.json"
meta = json.load(open(mf)) if mf.exists() else {}

def cv_select(model, Xtr, ytr, strat, n_class, expand=None):
    skf = StratifiedKFold(3, shuffle=True, random_state=42); folds = []
    for a, b in skf.split(Xtr, strat):
        pr = Prep().fit(Xtr.iloc[a], (strat[a] == strat.max()).astype(int) if n_class > 2 or expand else ytr[a])
        folds.append((pr, a, b))
    best = (np.inf, None)
    for p in GRID[model]:
        losses = []
        for pr, a, b in folds:
            if expand is None:
                clf = make(model, p, n_class).fit(pr(Xtr.iloc[a]), ytr[a])
                losses.append(log_loss(ytr[b], clf.predict_proba(pr(Xtr.iloc[b])), labels=list(range(max(n_class, 2)))))
            else:
                Za, Zb = pr(Xtr.iloc[a]), pr(Xtr.iloc[b])
                ia, da, ya = expand(Za, a); ib, db_, yb = expand(Zb, b)
                clf = make(model, p, 3).fit(np.hstack([Za[ia], day_onehot(da)]), ya)
                losses.append(log_loss(yb, clf.predict_proba(np.hstack([Zb[ib], day_onehot(db_)])), labels=[0, 1, 2]))
        if np.mean(losses) < best[0]: best = (np.mean(losses), p)
    return best

def save(design, model, ps, pt, extra_s=None, extra_t=None):
    a = pd.DataFrame({"stay_id": cos.stay_id, "partition": cos.partition, "state7": cos.state7, "hosp_survivor": cos.hosp_survivor, "p": ps})
    b = pd.DataFrame({"stay_id": cot.stay_id, "partition": "external", "state7": cot.state7, "hosp_survivor": cot.hosp_survivor, "p": pt})
    for df, ex in ((a, extra_s), (b, extra_t)):
        if ex:
            for k, v in ex.items(): df[k] = v
    pd.concat([a, b]).to_parquet(RES / f"{SRC}_{W}h_{design}_{model}.parquet", index=False)

for design in DESIGNS:
    for model in MODELS:
        t0 = time.time()
        if design in ("D1", "D2"):
            rows = tr & surv if design == "D1" else tr
            y = y_d1 if design == "D1" else y_prol
            Xtr, ytr = Xs[rows].reset_index(drop=True), y[rows]
            cvl, p = cv_select(model, Xtr, ytr, ytr, 2)
            prep = Prep().fit(Xtr, ytr); clf = make(model, p, 2).fit(prep(Xtr), ytr)
            save(design, model, clf.predict_proba(prep(Xs))[:, 1], clf.predict_proba(prep(Xt))[:, 1])
        elif design == "D3":
            Xtr, ytr = Xs[tr].reset_index(drop=True), cos.state7.values[tr]
            cvl, p = cv_select(model, Xtr, ytr, ytr, 3)
            prep = Prep().fit(Xtr, (ytr == 2).astype(int)); clf = make(model, p, 3).fit(prep(Xtr), ytr)
            Ps, Pt = clf.predict_proba(prep(Xs)), clf.predict_proba(prep(Xt))
            save(design, model, Ps[:, 2], Pt[:, 2], {"p_death7": Ps[:, 1], "p_alive7": Ps[:, 0]}, {"p_death7": Pt[:, 1], "p_alive7": Pt[:, 0]})
        elif design == "D4":
            cotr = cos[tr].reset_index(drop=True); Xtr = Xs[tr].reset_index(drop=True); s7 = cotr.state7.values
            expand = lambda Z, sub: person_days(Z, cotr.iloc[sub].reset_index(drop=True))
            cvl, p = cv_select(model, Xtr, s7, s7, 3, expand=expand)
            prep = Prep().fit(Xtr, (s7 == 2).astype(int)); Z = prep(Xtr)
            i, d, yy = person_days(Z, cotr)
            clf = make(model, p, 3).fit(np.hstack([Z[i], day_onehot(d)]), yy)
            cs, ct = d4_curves(clf, prep(Xs)), d4_curves(clf, prep(Xt))
            save("D4raw", model, cs["S_7"], ct["S_7"], {**cs, "p_death7": cs["cif_death_7"]}, {**ct, "p_death7": ct["cif_death_7"]})
            # recalibrated hazards (source validation partition) -> main D4 result
            va_ = (cos.partition == "val").values; cova = cos[va_].reset_index(drop=True); Zv = prep(Xs[va_].reset_index(drop=True))
            iv, dv, yv = person_days(Zv, cova)
            rc = HazardRecal(clf).fit(Zv[iv], dv, yv)
            cs, ct = d4_curves(rc, prep(Xs)), d4_curves(rc, prep(Xt))
            save(design, model, cs["S_7"], ct["S_7"], {**cs, "p_death7": cs["cif_death_7"]}, {**ct, "p_death7": ct["cif_death_7"]})
        meta[f"{design}_{model}"] = dict(params=p, cv_logloss=float(cvl), seconds=round(time.time() - t0))
        print(SRC, W, design, model, meta[f"{design}_{model}"], flush=True)
        json.dump(meta, open(mf, "w"), indent=1)
print("DONE", SRC, W, flush=True)
