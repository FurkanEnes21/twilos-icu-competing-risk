"""JBI revision, step 8: compare the existing local-LLM predictions (llm_v2, NOT re-run) with the new
trained models on exactly the same patients. Aggregate output only.

The 1,000 LLM patients (500 per external direction, 24 h landmark) were drawn from the earlier
survivor-only cohort, so all of them are hospital survivors. For survivors, 'ICU LoS > 7 d' equals
'still in the ICU at day 7' (state7 == 2), so the outcome is identical; this is checked below.
Trained models: every design/model of the new analysis at 24 h, external predictions for the same stay_ids.

Output: jbi/res/llm_compare_24h_main.csv, _pairs.csv, _checks.json
Run (from Code):  python jbi\\08_llm_compare.py
"""
import glob, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
J = ROOT / "jbi"; PRED = J / "res" / "pred"; LLM = ROOT / "llm_v2"
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
rng = np.random.default_rng(2026)
DIR = {"IIItoIV": ("mimiciii", "III->IV"), "IVtoIII": ("mimiciv", "IV->III")}

# ---------- LLM predictions
llm = {}
for f in sorted(glob.glob(str(LLM / "preds" / "*.json"))):
    name = Path(f).stem                                   # e.g. qwen2.5_7b__fewshot
    if name.endswith(".before_fix"): continue
    d = json.load(open(f))
    rows = []
    for cid, v in d.items():
        m = re.match(r"(IIItoIV|IVtoIII)_(\d+)$", cid)
        raw = str(v.get("raw", ""))
        valid = v.get("p") is not None and "probability" in raw
        rows.append(dict(case_id=cid, direction=DIR[m.group(1)][1], source=DIR[m.group(1)][0], stay_id=int(m.group(2)),
                         p=float(v["p"]) if valid else np.nan))
    llm[name] = pd.DataFrame(rows)
cases = pd.concat([d[["case_id", "direction", "source", "stay_id"]] for d in llm.values()]).drop_duplicates("case_id")
print("LLM arms:", list(llm), " patients:", len(cases), cases.direction.value_counts().to_dict(), flush=True)

# ---------- trained-model predictions on the same patients
ref_old = pd.read_csv(LLM / "reference_predictions_24h.csv")            # old y_true for the consistency check
trained = {}; checks = {}
for f in sorted(glob.glob(str(PRED / "*_24h_*.parquet"))):
    m = re.match(r"(mimiciii|mimiciv)_24h_(D\w+?)_(LR|XGB|RF|GRUD)$", Path(f).stem)
    if not m: continue
    src, design, model = m.groups()
    df = pd.read_parquet(f, columns=["stay_id", "partition", "state7", "hosp_survivor", "p"])
    df = df[df.partition == "external"]
    sub = cases[cases.source == src].merge(df, on="stay_id", how="left")
    trained.setdefault(f"{design}_{model}", []).append(sub)
trained = {k: pd.concat(v) for k, v in trained.items() if len(v) == 2}
any_t = next(iter(trained.values()))
base = cases.merge(any_t[["case_id", "state7", "hosp_survivor"]], on="case_id", how="left")
chk = base.merge(ref_old[["case_id", "y_true"]], on="case_id", how="left")
checks["patients_found_in_new_cohort"] = int(base.state7.notna().sum())
checks["all_hospital_survivors"] = bool((base.hosp_survivor == 1).all())
checks["outcome_identical_to_old_definition"] = int(((chk.state7 == 2).astype(int) == chk.y_true).sum())
checks["n"] = len(base)
print("checks:", checks, flush=True)
y_all = (base.set_index("case_id").state7 == 2).astype(int)

def lp(p): return logit(np.clip(p, 1e-6, 1 - 1e-6))
def slope(y, p):
    return float(LogisticRegression(penalty=None, max_iter=200).fit(lp(p).reshape(-1, 1), y).coef_[0, 0]) if len(np.unique(p)) > 1 else np.nan
F = {"auroc": roc_auc_score, "auprc": average_precision_score, "brier": lambda y, p: float(np.mean((p - y) ** 2))}

arms = {**{f"LLM:{k}": v.set_index("case_id").p for k, v in llm.items()},
        **{f"trained:{k}": v.set_index("case_id").p for k, v in trained.items()}}
rows, pairs = [], []
for subset in ["both", "III->IV", "IV->III"]:
    ids = base.case_id.values if subset == "both" else base.case_id[base.direction == subset].values
    y = y_all.loc[ids].values
    idx = rng.integers(0, len(ids), size=(B, len(ids)))
    for name, s in arms.items():
        p = s.reindex(ids).values; ok = ~np.isnan(p)
        yy, pp = y[ok], p[ok]
        r = dict(subset=subset, arm=name, n=int(ok.sum()), missing=int((~ok).sum()), prevalence=yy.mean(), mean_pred=pp.mean(),
                 distinct_values=int(len(np.unique(pp))), oe=yy.mean() / pp.mean(), slope=slope(yy, pp))
        for k, f in F.items():
            bs = [f(yy[i], pp[i]) for i in rng.integers(0, len(yy), size=(B, len(yy))) if 0 < yy[i].sum() < len(i)]
            r[k] = f(yy, pp); r[k + "_lo"], r[k + "_hi"] = np.percentile(bs, [2.5, 97.5])
        rows.append(r)
    # paired AUROC differences: every LLM arm vs the main trained comparators (same patients)
    comps = [c for c in ("trained:D1_XGB", "trained:D3_XGB", "trained:D1_RF", "trained:D3_RF", "trained:D2_GRUD") if c in arms]
    for la in [a for a in arms if a.startswith("LLM:")]:
        pl = arms[la].reindex(ids).values
        for c in comps:
            pc = arms[c].reindex(ids).values; ok = ~np.isnan(pl) & ~np.isnan(pc)
            yy, a1, a2 = y[ok], pl[ok], pc[ok]
            est = roc_auc_score(yy, a1) - roc_auc_score(yy, a2)
            bs = np.array([roc_auc_score(yy[i], a1[i]) - roc_auc_score(yy[i], a2[i]) for i in rng.integers(0, len(yy), size=(B, len(yy)))])
            se = bs.std(ddof=1)
            pairs.append(dict(subset=subset, llm=la, comparator=c, n=int(ok.sum()), auroc_diff=est,
                              lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=2 * norm.sf(abs(est) / se) if se > 0 else np.nan))
pr = pd.DataFrame(pairs)
if len(pr):
    o = np.argsort(pr.p.values); m_ = len(pr); adj = np.empty(m_); prev = 1.0
    for rank, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, pr.p.values[i] * m_ / rank); adj[i] = prev
    pr["p_bh"] = adj
R = pd.DataFrame(rows)
R.to_csv(J / "res" / "llm_compare_24h_main.csv", index=False); pr.to_csv(J / "res" / "llm_compare_24h_pairs.csv", index=False)
json.dump(checks, open(J / "res" / "llm_compare_24h_checks.json", "w"), indent=1)
pd.set_option("display.width", 220)
print(R[R.subset == "both"][["arm", "n", "missing", "auroc", "auroc_lo", "auroc_hi", "auprc", "brier", "oe", "slope", "distinct_values"]].round(3).to_string(index=False))
print("\nwrote", J / "res", "llm_compare_24h_*")
