"""Compare local LLM arms with LR/RF/XGB/GRU-D on the same 1,000 external 24 h landmark patients."""
import json, glob, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score as A, average_precision_score as P, brier_score_loss as B
H = Path(__file__).resolve().parent
d = pd.read_csv(H / "reference_predictions_24h.csv")
arms = {}
for f in sorted(glob.glob(str(H / "preds" / "*.json"))):
    name = Path(f).stem; pr = json.load(open(f))
    d[f"prob_{name}"] = d.case_id.map(lambda c: (pr.get(c) or {}).get("p"))
    arms[name] = d[f"prob_{name}"].isna().sum()
cols = [c for c in d.columns if c.startswith("prob_")]
rng = np.random.default_rng(42)
def boot(y, p, f, n=1000):
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i): v.append(f(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5])
rows = []
for lab, s in [("both", d), ("III->IV", d[d.direction == "III->IV"]), ("IV->III", d[d.direction == "IV->III"])]:
    for c in cols:
        t = s[s[c].notna()]; y, p = t.y_true.values, t[c].astype(float).values
        if len(np.unique(y)) < 2: continue
        lo, hi = boot(y, p, A); l2, h2 = boot(y, p, P)
        rf = t.prob_RF.values; diff = []
        for _ in range(1000):
            i = rng.integers(0, len(y), len(y)); diff.append(A(y[i], p[i]) - A(y[i], rf[i]))
        rows.append(dict(subset=lab, model=c[5:], n=len(t), missing=len(s) - len(t), auroc=A(y, p), auroc_lo=lo, auroc_hi=hi,
                         auprc=P(y, p), auprc_lo=l2, auprc_hi=h2, brier=B(y, p), distinct_values=len(np.unique(p)),
                         d_auroc_vs_RF=A(y, p) - A(y, rf), d_lo=np.percentile(diff, 2.5), d_hi=np.percentile(diff, 97.5)))
R = pd.DataFrame(rows); R.to_csv(H / "llm_v2_results.csv", index=False)
pd.set_option("display.width", 200); print(R.round(3).to_string(index=False)); print("unparsed/missing per arm:", arms)
