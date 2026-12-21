"""Recompute every number used in the LLM comparison and write latex/numbers_llm.tex.

* Validity: an LLM output counts only if its raw text contains an explicit "probability"
  field and a numeric value was stored. Invalid or missing cases are excluded from that arm,
  and every arm is evaluated on its available cases (counts printed and written as macros).
* Reproduces evaluate_llm_v2.py (same column order, one shared RNG, seed 42, 1,000 bootstrap
  resamples) and cross-checks it against llm_v2_results.csv for every arm whose n matches.
* Adds: paired few-shot minus zero-shot AUROC, two-sided bootstrap p-values (same rule as the
  main analysis, v2/evaluate.py) with Benjamini-Hochberg correction across the 6 LLM-vs-RF and
  3 few-shot-vs-zero-shot comparisons, trimmed-k counts per model from the 'k' field, null
  Brier, output-format shares, and generated sentences whose wording depends on the data.
Usage: python make_llm_numbers.py [path/to/latex/numbers_llm.tex]
"""
import json, glob, sys
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score as A, average_precision_score as P, brier_score_loss as B

H = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else H.parent / "latex" / "numbers_llm.tex"
SHORT = {"qwen2.5_7b": "qwen", "gemma3_4b": "gemma", "llama3_latest": "llama"}
NICE = {"qwen": "Qwen2.5", "gemma": "Gemma~3", "llama": "Llama~3"}
ARM = {"zeroshot": "Z", "fewshot": "F"}

d = pd.read_csv(H / "reference_predictions_24h.csv")
NCASE = len(d)
info = {}
for f in sorted(glob.glob(str(H / "preds" / "*.json"))):
    name = Path(f).stem; pr = json.load(open(f))
    valid = {c: v["p"] for c, v in pr.items()
             if v.get("p") is not None and "probability" in str(v.get("raw", ""))}
    d[f"prob_{name}"] = d.case_id.map(valid)          # NaN = missing or invalid
    ks = [v.get("k") for v in pr.values()]
    info[name] = dict(stored=len(pr), valid=int(d[f"prob_{name}"].notna().sum()),
                      ktrim=sum(1 for k in ks if k is not None and 0 < k < 10),
                      knone=sum(1 for k in ks if k is None))
    print(f"{name:26s} stored {len(pr):5d}  valid {info[name]['valid']:5d}  "
          f"k<10 {info[name]['ktrim']:3d}  no k field {info[name]['knone']:4d}")
cols = [c for c in d.columns if c.startswith("prob_")]

# ---- replication of evaluate_llm_v2.py (+ p-values of the RF comparisons) ----
rng = np.random.default_rng(42)
def boot(y, p, f, n=1000):
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i): v.append(f(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5])
def pval(diffs):        # same rule as v2/evaluate.py
    diffs = np.asarray(diffs)
    return max(min(1, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())), 1 / len(diffs))
rows = []
subsets = [("both", d), ("III->IV", d[d.direction == "III->IV"]), ("IV->III", d[d.direction == "IV->III"])]
for lab, s in subsets:
    for c in cols:
        t = s[s[c].notna()]; y, p = t.y_true.values, t[c].astype(float).values
        lo, hi = boot(y, p, A); l2, h2 = boot(y, p, P)
        rf = t.prob_RF.values; diff = []
        for _ in range(1000):
            i = rng.integers(0, len(y), len(y)); diff.append(A(y[i], p[i]) - A(y[i], rf[i]))
        rows.append(dict(subset=lab, model=c[5:], n=len(t), pos=int(y.sum()), auroc=A(y, p), auroc_lo=lo,
                         auroc_hi=hi, auprc=P(y, p), auprc_lo=l2, auprc_hi=h2, brier=B(y, p),
                         nullbrier=y.mean() * (1 - y.mean()), distinct_values=len(np.unique(p)),
                         d_auroc_vs_RF=A(y, p) - A(y, rf), d_lo=np.percentile(diff, 2.5),
                         d_hi=np.percentile(diff, 97.5), p_rf=pval(diff), meanp=p.mean(),
                         high=np.mean(p >= 0.5)))
R = pd.DataFrame(rows)

# ---- cross-check against the stored results (arms whose case count is unchanged) ----
ref = pd.read_csv(H / "llm_v2_results.csv")
m = R.merge(ref, on=["subset", "model"], suffixes=("", "_ref"))
same = m[m.n == m.n_ref]; changed = m[m.n != m.n_ref]
bad = 0
for k in ["auroc", "auprc", "brier", "d_auroc_vs_RF"]:
    dd = (same[k].round(3) - same[k + "_ref"].round(3)).abs().max()
    print(f"check {k:14s} max |diff| (3 dp) = {dd:.4f}"); bad += dd > 0.0005
for k in ["auroc_lo", "auroc_hi", "d_lo", "d_hi"]:      # CIs: RNG stream shifts if an arm lost cases
    dd = (same[k] - same[k + "_ref"]).abs().max()
    print(f"check {k:14s} max |diff|        = {dd:.4f}"); bad += dd > 0.015
print("CROSS-CHECK", "PASSED" if bad == 0 else "FAILED", f"({len(same)} rows compared;",
      f"{len(changed)} rows skipped because n changed: {sorted(set(changed.model))})")
assert bad == 0

# ---- paired few-shot minus zero-shot ----
rng2 = np.random.default_rng(42); fz = {}
for mod, sh in SHORT.items():
    t = d[d[f"prob_{mod}__fewshot"].notna() & d[f"prob_{mod}__zeroshot"].notna()]
    y = t.y_true.values; pf = t[f"prob_{mod}__fewshot"].values; pz = t[f"prob_{mod}__zeroshot"].values
    diff = []
    for _ in range(1000):
        i = rng2.integers(0, len(y), len(y)); diff.append(A(y[i], pf[i]) - A(y[i], pz[i]))
    fz[sh] = dict(est=A(y, pf) - A(y, pz), lo=np.percentile(diff, 2.5), hi=np.percentile(diff, 97.5),
                  p=pval(diff), n=len(y))

# ---- Benjamini-Hochberg over the 9 LLM comparisons (pooled) ----
both = R[R.subset == "both"].set_index("model")
llmnames = [c[5:] for c in cols if "__" in c[5:]]
tests = [("rf", nm, both.loc[nm, "p_rf"]) for nm in llmnames] + [("fz", sh, fz[sh]["p"]) for sh in fz]
pv = np.array([t[2] for t in tests]); order = np.argsort(pv); mtests = len(pv)
adj = np.empty(mtests); run = 1.0
for rank, idx in reversed(list(enumerate(order, start=1))):
    run = min(run, pv[idx] * mtests / rank); adj[idx] = run
padj = {(t[0], t[1]): a for t, a in zip(tests, adj)}
for t, a in zip(tests, adj): print(f"BH {t[0]} {t[1]:26s} p={t[2]:.4f} p_adj={a:.4f}")

# ---- macros ----
KEY = {"LR": "LR", "RF": "RF", "XGB": "XGB", "GRUD": "GRUD"}
for mod, sh in SHORT.items():
    for arm, a in ARM.items(): KEY[f"{mod}__{arm}"] = sh + a
SUB = {"both": "All", "III->IV": "A", "IV->III": "B"}
f3 = lambda x: f"{x:.3f}"; f2 = lambda x: f"{x:.2f}"
s3 = lambda x: ("$+$" if x >= 0.0005 else ("$-$" if x <= -0.0005 else "")) + f"{abs(x):.3f}"
fp = lambda p: "$<$0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")
V = {}
for _, r in R.iterrows():
    k = KEY[r.model] + SUB[r.subset]
    V[f"llmAuc{k}"] = f3(r.auroc); V[f"llmAucLo{k}"] = f3(r.auroc_lo); V[f"llmAucHi{k}"] = f3(r.auroc_hi)
    V[f"llmAuprc{k}"] = f3(r.auprc); V[f"llmBrier{k}"] = f3(r.brier); V[f"llmDist{k}"] = f"{r.distinct_values:,}"
    V[f"llmDrf{k}"] = s3(r.d_auroc_vs_RF); V[f"llmDrfLo{k}"] = s3(r.d_lo); V[f"llmDrfHi{k}"] = s3(r.d_hi)
    V[f"llmN{k}"] = f"{r.n:,}"; V[f"llmHigh{k}"] = f"{100*r.high:.0f}"; V[f"llmMeanP{k}"] = f2(r.meanp)
for sh, z in fz.items():
    V[f"llmFZ{sh}"], V[f"llmFZLo{sh}"], V[f"llmFZHi{sh}"] = s3(z["est"]), s3(z["lo"]), s3(z["hi"])
    V[f"llmFZPadj{sh}"] = fp(padj[("fz", sh)])
for lab, s in subsets:
    y = s.y_true.values; prev = y.mean()
    V[f"llmN{SUB[lab]}"] = f"{len(y):,}"; V[f"llmPos{SUB[lab]}"] = str(int(y.sum()))
    V[f"llmPrev{SUB[lab]}"] = f"{100*prev:.1f}"; V[f"llmNullBrier{SUB[lab]}"] = f3(prev * (1 - prev))
llm = both.loc[llmnames]; ml = both.loc[["LR", "RF", "XGB", "GRUD"]]
nb = both.nullbrier.loc["RF"]
V["llmAucMin"] = f3(llm.auroc.min()); V["llmAucMax"] = f3(llm.auroc.max())
V["llmAucMinTwo"] = f2(llm.auroc.min()); V["llmAucMaxTwo"] = f2(llm.auroc.max())
V["mlAucMin"] = f3(ml.auroc.min()); V["mlAucMax"] = f3(ml.auroc.max())
V["mlAucMinTwo"] = f2(ml.auroc.min()); V["mlAucMaxTwo"] = f2(ml.auroc.max())
V["llmDistMin"] = str(int(llm.distinct_values.min())); V["llmDistMax"] = str(int(llm.distinct_values.max()))
V["llmDrfLeast"] = s3(llm.d_auroc_vs_RF.max()); V["llmDrfMost"] = s3(llm.d_auroc_vs_RF.min())
V["llmGapMin"] = f3(-llm.d_auroc_vs_RF.max())
V["llmBrierMin"] = f3(llm.brier.min()); V["llmBrierMax"] = f3(llm.brier.max())
V["llmBHnRF"] = str(sum(padj[("rf", nm)] < 0.05 for nm in llmnames)); V["llmNrfTests"] = str(len(llmnames))
V["llmBHmaxRF"] = fp(max(padj[("rf", nm)] for nm in llmnames)); V["llmNtests"] = str(mtests)
sig = [NICE[sh] for sh in fz if padj[("fz", sh)] < 0.05]
V["llmFZsigText"] = ("for none of the three models" if not sig else
                     "only for " + sig[0] if len(sig) == 1 else
                     "for all three models" if len(sig) == 3 else "for " + " and ".join(sig))
for mod, sh in SHORT.items():
    V[f"llmKtrim{sh}"] = str(info[f"{mod}__fewshot"]["ktrim"])
    for arm, a in ARM.items(): V[f"llmNvalid{sh}{a}"] = f"{info[f'{mod}__{arm}']['valid']:,}"
inv = {nm: NCASE - info[nm]["valid"] for nm in info}
ninv = sum(inv.values()); V["llmNinvalid"] = str(ninv)
if ninv == 0:
    V["llmInvalidText"] = "After these retries, every response contained a valid probability."
else:
    parts = [f"{v} {NICE[SHORT[nm.split('__')[0]]]} {'few-shot' if nm.endswith('fewshot') else 'zero-shot'}"
             for nm, v in inv.items() if v]
    V["llmInvalidText"] = ("At the time of analysis, " + ", ".join(parts) +
                           (" response" if ninv == 1 else " responses") +
                           " had no valid probability; the affected arm was evaluated on its remaining patients.")
sp = {}
for l in open(H / "llm_cases_24h.jsonl", encoding="utf-8"):
    c = json.loads(l); sp[c["case_id"]] = c["source_prevalence"]
for nm in llmnames:
    t = d[d[f"prob_{nm}"].notna()]; p = t[f"prob_{nm}"].astype(float).values; ids = t.case_id.values
    k = KEY[nm]
    V[f"llmRound{k}"] = f"{100*np.mean(np.abs(p*20 - np.round(p*20)) < 1e-9):.0f}"
    V[f"llmEcho{k}"] = f"{100*np.mean([abs(x - round(sp[i], 2)) < 1e-9 or abs(x - round(sp[i] - 0.005, 2)) < 1e-9 for x, i in zip(p, ids)]):.0f}"

# ---- guards for data-dependent statements in the text ----
warn = []
if not (llm.brier > nb).all(): warn.append("an LLM arm beats the null Brier: revise 'no LLM arm beat the null Brier'")
if not (ml.brier > nb).all(): warn.append("a trained model beats the null Brier: revise 'nor did the trained models'")
if not (llm.d_hi < 0).all(): warn.append("an LLM-vs-RF CI includes zero: revise 'all intervals excluded zero'")
if not (both.loc["GRUD", "d_lo"] < 0 < both.loc["GRUD", "d_hi"]):
    warn.append("GRU-D vs RF CI excludes zero in the sample: revise sample-variability sentence")
if not (both.loc["gemma3_4b__fewshot", "high"] > 0.5 and both.loc["qwen2.5_7b__fewshot", "high"] > 0.5):
    warn.append("Gemma/Qwen few-shot no longer >=0.5 for most patients: revise anchoring sentence")
if not all(z["est"] > 0 for z in fz.values()): warn.append("a few-shot arm is below zero-shot: revise 'increased AUROC for all three'")
if not (llm.loc[[n for n in llmnames if "zeroshot" in n and "qwen" not in n]].auroc_lo < 0.5).all():
    warn.append("Gemma/Llama zero-shot CI excludes 0.5: revise 'no better than chance'")
for w in warn: print("WARNING:", w)

with open(OUT, "w") as fh:
    fh.write("% generated by llm_v2/make_llm_numbers.py -- do not edit by hand\n\\makeatletter\n")
    for k, v in V.items():
        fh.write(f"\\expandafter\\def\\csname v@{k}\\endcsname{{{v}}}\n")
    fh.write("\\makeatother\n")
print(f"wrote {len(V)} macros to {OUT}; {len(warn)} warning(s)")
for k in ["llmInvalidText", "llmFZsigText", "llmBHnRF", "llmBHmaxRF", "llmAucMin", "llmAucMax", "llmGapMin",
          "llmKtrimgemma", "llmKtrimqwen", "llmKtrimllama", "llmHighgemmaFAll", "llmHighqwenFAll",
          "llmNvalidqwenF", "llmBrierMin", "llmDrfLeast", "llmDistMin", "llmDistMax"]:
    print(k, "=", V[k])
