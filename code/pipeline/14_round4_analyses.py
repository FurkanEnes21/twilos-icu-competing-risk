"""JBI revision, step 14: round-4 reviewer analyses (24 h landmark unless stated). Aggregate output only.

No LLM is run (existing llm_v2 predictions are re-used). No class weighting in any model trained here.
Re-uses the paths, columns, partitions, selector/imputer/scaler pipeline, tuning grid, metrics, bootstrap and BH
conventions of 04_train_designs.py, 05_evaluate.py, 08_llm_compare.py, 09_extra_eval.py and 12_reviewer_analyses.py.
Outcome everywhere: still in the ICU at day 7 (state7 == 2).

Parts
 ENV  software versions (Python, numpy, pandas, scipy, scikit-learn, XGBoost (+CUDA), torch, GPU/driver, Ollama
      version and installed model tags/digests from the local Ollama server if it is running; nothing is generated)
      -> res/round4_software_versions.json
 PT   exact LLM prompt templates (system prompt, zero-shot / few-shot user prompt, example block, Ollama options)
      parsed from llm_v2/run_llm_benchmark_v2.py (not executed as a program) -> res/round4_llm_prompt_templates.txt
 P1   design D1p2 (corrected 'exclude ICU deaths' design): training excludes ONLY patients who died in the ICU on or
      before day 7 (state7 == 1); ICU deaths after day 7 (state7 == 2, positives) and post-ICU hospital deaths are KEPT.
      y = state7 == 2. LR and XGB with exactly the tuning of step 4 (3-fold CV log-loss, same grid, same Prep).
      Predictions -> res/pred/{src}_24h_D1p2_{LR,XGB}.parquet (old D1p files are NOT touched).
      Evaluation as R2 of step 12 on all at-risk patients (internal test, external, external overlap-free):
      AUROC/Brier/O-E/ECE (1000 bootstrap), CITL/slope (300); paired AUROC/Brier/|log O/E| D1p2-D1 and D1p2-D2
      (BH within that family; D1p2-D1p (old definition) reported as a separate family). R3 (bed occupancy) and R4
      (10 % target intercept update) rows for D1p2 with the same seeds/resamples as step 12.
      -> res/round4_24h_P1_D1p2.csv, _pairs.csv, _R3.csv, _R4.csv, _training.csv
 P2   Table 1 (at-risk 24 h cohort, by release and by partition; small cells (1-10) shown as "<11" with complementary
      suppression), predictor missingness by release, predictor dictionary (from the code: variables.py / step 3)
      -> res/round4_table1.csv (wide), round4_table1_long.csv, round4_missingness.csv, round4_predictor_dictionary.csv
 P2S  predictors actually selected by the feature selector of each design's final model (deterministic refit of the
      selector exactly as in step 4: D1, D2 (= D3 = D4) and D1p2 per source)
      -> res/round4_selected_predictors.csv, round4_predictor_dictionary_with_selection.csv
 P3   paired bootstrap (1000) for logistically recalibrated models (09 A4: intercept + slope on the SOURCE validation
      partition): recal-D1 vs recal-Dk, recal-D1 vs uncalibrated Dk, recal-D1 vs uncalibrated D1; Brier, AUROC,
      |log O/E|; internal, external, external overlap-free; all models; BH within each comparison family
      -> res/round4_P3_recal_pairs.csv, round4_P3_recal_metrics.csv
 P4   LLM / kNN / trained-model comparison (R5 of step 12) restricted to the overlap-free and overlap-period parts of
      the 1,000-patient LLM sample -> res/round4_P4_llm_overlapfree.csv, _pairs.csv
 P5   seed variability: D1 and D2 XGB at 24 h refitted with 5 XGBoost seeds (42 = original, 1-4), hyperparameters
      fixed from res/meta_{src}_24h.json, same Prep; SD of AUROC/Brier/O-E (internal, external, overlap-free)
      -> res/round4_P5_seeds.csv

Run (from Code):  python jbi\\14_round4_analyses.py                      (all parts, in the order above)
                  python jbi\\14_round4_analyses.py --only P1,P3         (subset)
                  python jbi\\14_round4_analyses.py --only P1 --force    (re-evaluate although outputs exist;
                                                           D1p2 models are retrained only with --retrain)
                  python jbi\\14_round4_analyses.py --skip-seeds         (everything except P5)
Resumable: a part whose main output exists is skipped unless --force. Errors are logged per part
(res/round4_24h_log.json) and the next part runs.

Expected runtime on the study PC (i7-class CPU, RTX 4050; ~32k / 40k at-risk stays), rough:
  ENV/PT < 1 min | P1 training 20-60 min + evaluation 5-15 min | P2 1-3 min | P2S 5-20 min (4 selector fits)
  P3 5-15 min | P4 1-5 min | P5 10-25 min (4 selector fits + 20 GPU XGBoost fits)  -> total about 1-2.5 h.
  `--boot 200` gives a quick preview (not for the paper).
"""
import argparse, ast, glob, hashlib, importlib.util, json, platform, re, subprocess, sys, time, traceback, warnings, zlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")
W = 24
DESIGNS = ["D1", "D1p", "D1p2", "D2", "D3", "D4", "D4raw"]; MODELS = ["LR", "XGB", "RF", "GRUD"]
OTHER = {"mimiciii": "mimiciv", "mimiciv": "mimiciii"}
DIR = {"IIItoIV": ("mimiciii", "mimiciv", "III->IV"), "IVtoIII": ("mimiciv", "mimiciii", "IV->III")}  # source, target, label
STATS = ["mean", "min", "max", "std", "range"]
BASE_SEED = 2026
SMALL = 11                      # PhysioNet: no cell with 1-10 patients
T0 = time.time()

def say(*a): print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)
def RNG(*key):
    """deterministic generator per analysis cell (same convention as step 12)"""
    return np.random.default_rng([BASE_SEED, zlib.crc32("|".join(map(str, key)).encode())])

# ---------------------------------------------------------------- metrics (as in 05 / 09 / 12)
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
    y = np.asarray(y); r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def brier(y, p): return float(np.mean((p - y) ** 2))
def oe(y, p): return float(y.mean() / p.mean())
def abs_log_oe(y, p): return float(abs(np.log(y.mean() / p.mean())))
FAST = {"auroc": auroc, "brier": brier, "oe": oe, "ece": ece}
SLOW = {"citl": citl, "slope": slope}

def metric_block(y, p, key, which=("auroc", "brier", "oe", "ece", "citl", "slope")):
    """identical to step 12: point estimates + percentile bootstrap CIs (B resamples; CITL/slope first B_SLOPE)"""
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
    """identical to step 12: paired bootstrap of metric(pa) - metric(pb); two-sided normal p"""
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

def bh(df, col="p", by=None, out="p_bh"):
    """Benjamini-Hochberg; within groups of `by` columns if given"""
    if not len(df): return df
    df = df.copy(); df[out] = np.nan
    groups = [df.index] if by is None else [g.index for _, g in df.groupby(by, sort=False)]
    for ix in groups:
        pv = df.loc[ix, col].values.astype(float); ok = np.isfinite(pv); adj = np.full(len(pv), np.nan)
        if ok.any():
            o = np.argsort(pv[ok]); m_ = ok.sum(); a = np.empty(m_); prev = 1.0
            for rank, i in reversed(list(enumerate(o, 1))):
                prev = min(prev, pv[ok][i] * m_ / rank); a[i] = prev
            adj[ok] = a
        df.loc[ix, out] = adj
    return df

# ---- fast multi-arm paired bootstrap (multinomial resample counts as weights; exact equivalent of index resampling)
class _Arm:
    def __init__(self, y, p):
        self.y = y.astype(float); self.p = np.asarray(p, float)
        self.o = np.argsort(self.p, kind="mergesort"); ps = self.p[self.o]; self.ys = self.y[self.o]
        self.g = np.r_[0, np.cumsum(ps[1:] != ps[:-1])]; self.ng = int(self.g[-1]) + 1
    def metrics(self, w):
        ws = w[self.o]; w1 = ws * self.ys; w0 = ws - w1
        G1 = np.bincount(self.g, w1, self.ng); G0 = np.bincount(self.g, w0, self.ng)
        c0 = np.cumsum(G0) - G0; S1, S0 = G1.sum(), G0.sum()
        auc = float((G1 * (c0 + 0.5 * G0)).sum() / (S1 * S0))
        return auc, float((w * (self.p - self.y) ** 2).sum() / w.sum()), float((w * self.y).sum() / (w * self.p).sum())
MIDX = {"auroc": 0, "brier": 1, "oe": 2}
def boot_multi(y, arms, key, n_boot):
    """point metrics and n_boot x 3 bootstrap metrics (auroc, brier, oe) per arm, same resamples for every arm"""
    y = np.asarray(y).astype(int); n = len(y); A = {k: _Arm(y, p) for k, p in arms.items()}
    point = {k: np.array(a.metrics(np.ones(n))) for k, a in A.items()}
    rng = RNG(*key); R = {k: [] for k in A}
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float); s1 = (w * y).sum()
        if s1 == 0 or s1 == n: continue
        for k, a in A.items(): R[k].append(a.metrics(w))
    return point, {k: np.asarray(v) for k, v in R.items()}
def _val(M, m):
    """metric column from an array of (auroc, brier, oe) rows / a single row; abs_log_oe derived"""
    if m == "abs_log_oe": return np.abs(np.log(M[..., MIDX["oe"]]))
    return M[..., MIDX[m]]
def pair_rows(point, R, a, b, metrics):
    out = []
    for m in metrics:
        est = float(_val(point[a], m) - _val(point[b], m)); v = _val(R[a], m) - _val(R[b], m)
        se = v.std(ddof=1) if len(v) > 1 else np.nan
        out.append(dict(metric=m, diff=est, lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5),
                        p=2 * norm.sf(abs(est) / se) if se and se > 0 else np.nan))
    return out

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
    """A1 of step 9: MIMIC-III CareVue stays (2001-2008); MIMIC-IV stays with estimated real admission year >= 2013"""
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
    _OF[db] = pd.Series(np.asarray(s, dtype=bool), index=co.stay_id.values); return _OF[db]
def subset(df, part):
    d = df[df.partition == part]
    return d.stay_id.values, (d.state7.values == 2).astype(int), d.p.values, d.hosp_survivor.values == 1

# ---------------------------------------------------------------- training pieces (copied from 04 / 12)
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
def make(model, p, seed=42):
    if model == "LR":
        return LogisticRegression(penalty="elasticnet", solver="saga", max_iter=2000, tol=1e-3, random_state=42, **p)
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=500, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                         device=xgb_device(), random_state=seed, n_jobs=4, objective="binary:logistic", eval_metric="logloss", **p)
def load_xy(db):
    co = cohort(db)
    X = pd.read_parquet(J / "feat" / f"{db}_{W}h_agg.parquet").reset_index(drop=True)
    at = (co.icu_los_days * 24 > W).values
    return X[at].reset_index(drop=True), co[at].reset_index(drop=True)
def _selector():
    if str(J) not in sys.path: sys.path.insert(0, str(J))
    from sel import AcademicFeatureSelector
    return AcademicFeatureSelector(random_state=42)
class Prep:
    """selector -> median imputation -> scaling, fitted on training rows only (as in step 4)"""
    def fit(self, X, y):
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        self.sel = _selector().fit(X, y)
        Z = self.sel.transform(X); self.imp = SimpleImputer(strategy="median").fit(Z)
        self.sc = StandardScaler().fit(self.imp.transform(Z)); return self
    def __call__(self, X): return self.sc.transform(self.imp.transform(self.sel.transform(X)))
def cv_folds(Xtr, ytr):
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(3, shuffle=True, random_state=42)
    return [(Prep().fit(Xtr.iloc[a], ytr[a]), a, b) for a, b in skf.split(Xtr, ytr)]
def cv_select(model, Xtr, ytr, folds):
    """step 4 / step 12 tuning; the fold preprocessors (deterministic) are shared between LR and XGB"""
    from sklearn.metrics import log_loss
    best = (np.inf, None)
    for p in GRID[model]:
        losses = []
        for pr, a, b in folds:
            clf = make(model, p).fit(pr(Xtr.iloc[a]), ytr[a])
            losses.append(log_loss(ytr[b], clf.predict_proba(pr(Xtr.iloc[b])), labels=[0, 1]))
        if np.mean(losses) < best[0]: best = (np.mean(losses), p)
    return best

# ================================================================ ENV
def run_ENV(log):
    import scipy, sklearn
    info = dict(python=sys.version, platform=platform.platform(), processor=platform.processor(),
                numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__)
    for mod in ("xgboost", "torch", "pyarrow"):
        try:
            m = __import__(mod); info[mod] = m.__version__
            if mod == "xgboost":
                try: info["xgboost_build"] = {k: v for k, v in m.build_info().items() if k.startswith(("USE_", "CUDA"))}
                except Exception: pass
            if mod == "torch":
                info["torch_cuda"] = m.version.cuda; info["torch_cuda_available"] = bool(m.cuda.is_available())
                if m.cuda.is_available(): info["gpu"] = m.cuda.get_device_name(0)
        except Exception as e: info[mod] = f"not available ({type(e).__name__})"
    def cmd(c):
        try: return subprocess.run(c, capture_output=True, text=True, timeout=20).stdout.strip() or None
        except Exception as e: return f"not available ({type(e).__name__})"
    info["nvidia_smi"] = cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    info["ollama_cli_version"] = cmd(["ollama", "--version"])
    info["ollama_list"] = cmd(["ollama", "list"])
    import urllib.request
    for ep in ("version", "tags"):                  # metadata only; no model is loaded or run
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:11434/api/{ep}", timeout=5) as r: info[f"ollama_api_{ep}"] = json.loads(r.read().decode())
        except Exception as e: info[f"ollama_api_{ep}"] = f"server not reachable ({type(e).__name__}); start Ollama and re-run --only ENV --force"
    info["llm_prediction_files"] = sorted(Path(f).name for f in glob.glob(str(LLM / "preds" / "*.json")))
    f = LLM / "run_llm_benchmark_v2.py"
    if f.exists(): info["run_llm_benchmark_v2_sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
    info["xgboost_device_used_here"] = xgb_device()
    for k in ("python", "scikit_learn", "xgboost", "torch", "ollama_cli_version"): say(f"ENV {k}: {info.get(k)}")
    (RES / "round4_software_versions.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    return {}

# ================================================================ PT prompt templates
def prompt_templates_text(script_path):
    src = Path(script_path).read_text(encoding="utf-8"); tree = ast.parse(src)
    seg, system = {}, None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "SYSTEM" for t in node.targets):
            system = ast.literal_eval(node.value)
        if isinstance(node, ast.FunctionDef) and node.name in ("trim_examples", "prompt", "ask"):
            seg[node.name] = ast.get_source_segment(src, node)
    ns = {}
    exec(seg["trim_examples"] + "\n" + seg["prompt"], ns)        # only these two pure string functions
    demo = {"source_prevalence": 0.141, "case_text": "<CASE TEXT>",
            "examples": [{"text": f"<EXAMPLE {i} TEXT>", "prolonged": int(i % 2 == 1)} for i in range(1, 11)]}
    prev = {}
    cf = Path(script_path).parent / "llm_cases_24h.jsonl"
    if cf.exists():
        for l in open(cf, encoding="utf-8"):
            c = json.loads(l); prev.setdefault(c.get("direction", c["case_id"].split("_")[0]), c.get("source_prevalence"))
    opts = re.search(r"body = (\{.*?\}\})", seg.get("ask", ""), re.S)
    L = ["LLM prompt templates (extracted verbatim from %s)" % Path(script_path).name,
         "sha256 of the script: " + hashlib.sha256(src.encode("utf-8")).hexdigest(), "",
         "=" * 100, "SYSTEM PROMPT (sent as the Ollama 'system' field, identical for both arms)", "=" * 100, system, "",
         "=" * 100, "USER PROMPT - ZERO-SHOT (rendered with placeholders; {source_prevalence} = training-release prevalence)", "=" * 100,
         ns["prompt"](demo, "zeroshot"), "",
         "=" * 100, "USER PROMPT - FEW-SHOT (k = 10: 5 prolonged + 5 not, nearest neighbours; rendered with placeholders)", "=" * 100,
         ns["prompt"](demo, "fewshot"), "",
         "=" * 100, "NOTES", "=" * 100,
         "- The prevalence sentence uses each case's 'source_prevalence' field from llm_cases_24h.jsonl\n"
         "  (rendered above with 0.141 -> '14%'; values per direction: "
         + ", ".join(f"{d} {p}" for d, p in sorted(prev.items())) + ").\n"
         "- Few-shot examples are listed in the order stored in llm_cases_24h.jsonl (not alternating as in the placeholder\n"
         "  rendering); 'prolonged' = 1 -> 'ICU stay > 7 days'.\n"
         "- Few-shot retry rule of this script: if the prompt exceeds the context window (and, in this version, also if the answer\n"
         "  has no explicitly labelled 'probability'), k is reduced by 2 (one prolonged + one non-prolonged example, see\n"
         "  trim_examples) and the request repeated; the k used is stored per case in preds/*.json ('k') when present.", "",
         "=" * 100, "EXAMPLE / CASE TEXT FORMAT", "=" * 100,
         "'; '-separated items: 'age <years> y'; 'male'|'female'; then per measured variable\n"
         "'<label> <mean> (<min>-<max>) <unit>' (or '<label> <value> <unit>' when min = max), 3 significant digits,\n"
         "values = mean (min-max) over the first 24 h; variables not measured are omitted.\n"
         "Outcome line of a few-shot example: 'Outcome: ICU stay > 7 days' or 'Outcome: ICU stay <= 7 days'.", "",
         "=" * 100, "SOURCE: prompt() and trim_examples()", "=" * 100, seg["prompt"], "", seg["trim_examples"], "",
         "=" * 100, "OLLAMA REQUEST (ask())", "=" * 100, opts.group(1) if opts else seg.get("ask", "")]
    return "\n".join(L) + "\n"
def run_PT(log):
    f = LLM / "run_llm_benchmark_v2.py"
    if not f.exists(): raise FileNotFoundError(f)
    (RES / "round4_llm_prompt_templates.txt").write_text(prompt_templates_text(f), encoding="utf-8")
    say("PT written from", f)
    return {}

# ================================================================ P1 D1p2
def train_D1p2(src, log):
    Xs, cos = load_xy(src); Xt, cot = load_xy(OTHER[src])
    tr = (cos.partition == "train").values; s7 = cos.state7.values
    keep = tr & (s7 != 1)                                       # exclude ICU deaths on/before day 7 only
    y = (s7 == 2).astype(int)
    icu_d = cos.end_state.values == "icu_death"
    hd = cos.hosp_death.values == 1 if "hosp_death" in cos else cos.hosp_survivor.values == 0
    info = dict(source=src, at_risk=int(len(cos)), train_partition=int(tr.sum()),
                removed_icu_death_by_day7=int((tr & (s7 == 1)).sum()),
                kept_icu_death_after_day7=int((keep & icu_d).sum()),
                kept_post_icu_hospital_death=int((keep & hd & ~icu_d).sum()),
                n_train=int(keep.sum()), n_pos_train=int(y[keep].sum()), prevalence_train=float(y[keep].mean()))
    say("P1 D1p2", src, info)
    Xtr, ytr = Xs[keep].reset_index(drop=True), y[keep]
    todo = [m for m in ("LR", "XGB") if ARGS.retrain or not (PRED / f"{src}_{W}h_D1p2_{m}.parquet").exists()]
    for m in ("LR", "XGB"):
        if m not in todo: say("P1 re-using", f"{src}_{W}h_D1p2_{m}.parquet")
    if todo:
        t = time.time(); folds = cv_folds(Xtr, ytr); say(f"P1 {src}: CV fold preprocessors fitted ({time.time() - t:.0f}s)")
        prep = Prep().fit(Xtr, ytr); Ztr, Zs, Zt = prep(Xtr), prep(Xs), prep(Xt)
        log.setdefault("P1_selected", {})[src] = list(prep.sel.selected_cols_)
        log.setdefault("P1_selected_coef", {})[src] = {k: float(v) for k, v in prep.sel.elasticnet_coef_.items()}
        for m in todo:
            t = time.time()
            cvl, p = cv_select(m, Xtr, ytr, folds)
            clf = make(m, p).fit(Ztr, ytr)
            a = pd.DataFrame({"stay_id": cos.stay_id, "partition": cos.partition, "state7": cos.state7, "hosp_survivor": cos.hosp_survivor,
                              "p": clf.predict_proba(Zs)[:, 1]})
            b = pd.DataFrame({"stay_id": cot.stay_id, "partition": "external", "state7": cot.state7, "hosp_survivor": cot.hosp_survivor,
                              "p": clf.predict_proba(Zt)[:, 1]})
            pd.concat([a, b]).to_parquet(PRED / f"{src}_{W}h_D1p2_{m}.parquet", index=False)
            log[f"D1p2_{src}_{m}"] = dict(params=p, cv_logloss=float(cvl), n_selected=len(prep.sel.selected_cols_), seconds=round(time.time() - t), **info)
            say(f"P1 trained D1p2 {src} {m}: params {p}, CV log-loss {cvl:.4f} ({time.time() - t:.0f}s)")
    return info

def run_R3_rows(designs, models=("LR", "XGB")):
    """R3 of step 12 restricted to `designs` (same bootstrap keys -> same resamples as step 12)"""
    def boot_sums(V, key, n_boot):
        n = len(V); rng = RNG(*key); out = []
        for c in range(0, n_boot, 50):
            k = min(50, n_boot - c)
            Wm = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(k)]).astype(float)
            out.append(Wm @ V)
        return np.vstack(out)
    rows = []
    for src in ("mimiciii", "mimiciv"):
        preds = available(src, designs, models)
        if not preds: continue
        tgt = OTHER[src]
        for cohort_name, part, db in (("internal", "test", src), ("external", "external", tgt)):
            base = next(iter(preds.values())); ids = base[base.partition == part].stay_id.values
            keys, cols = [], []
            for k, df in preds.items():
                p = df[df.partition == part].set_index("stay_id").p.reindex(ids).values
                if np.isnan(p).any(): continue
                keys.append(k); cols.append(p)
            y = (base[base.partition == part].set_index("stay_id").state7.reindex(ids).values == 2).astype(float)
            V = np.column_stack(cols + [y]); co = cohort(db).set_index("stay_id").reindex(ids)
            groups = [("overall", "all", np.ones(len(ids), bool))]
            for g, s in co.groupby("first_careunit").groups.items(): groups.append(("first_careunit", g, np.isin(ids, s)))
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
                    f = of.reindex(ids).fillna(False).values.astype(bool)
                    groups += [("overlap", "overlap_free", f), ("overlap", "overlap_period", ~f)]
            for fam, g, s in groups:
                if s.sum() < 30: continue
                Vs = V[s]; E = Vs[:, :-1].sum(0); O = Vs[:, -1].sum()
                bs = boot_sums(Vs, ("R3", src, cohort_name, fam, g), B); Eb, Ob = bs[:, :-1], bs[:, -1:]
                with np.errstate(divide="ignore", invalid="ignore"): rel_b = (Eb - Ob) / Ob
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
            say(f"P1/R3 {src} {cohort_name}: " + "  ".join(f"{r['design']}-{r['model']} {r['rel_error']:+.1%}" for r in ov))
    R = pd.DataFrame(rows)
    if len(R):     # PhysioNet: observed counts of 1-10 are not reported
        small = (R.observed > 0) & (R.observed < SMALL)
        for c in ("observed", "observed_lo", "observed_hi", "abs_error", "abs_error_lo", "abs_error_hi", "rel_error", "rel_error_lo", "rel_error_hi"):
            R[c] = R[c].astype(float); R.loc[small, c] = np.nan
        R["small_cell_suppressed"] = small
    return R

def run_R4_rows(designs, models=("LR", "XGB")):
    """R4 of step 12 restricted to `designs` (same update set and seeds as step 12)"""
    rows = []
    for src in ("mimiciii", "mimiciv"):
        preds = available(src, designs, models)
        if not preds: continue
        tgt = OTHER[src]; of = overlap_free(tgt)
        base = next(iter(preds.values()))
        ids = np.sort(base[base.partition == "external"].stay_id.values)
        rng = np.random.default_rng(20260701)
        upd = np.zeros(len(ids), bool); upd[rng.permutation(len(ids))[: int(round(0.10 * len(ids)))]] = True
        alt = [np.random.default_rng(20260701 + 1 + r).permutation(len(ids))[: int(round(0.10 * len(ids)))] for r in range(100)]
        y = (base[base.partition == "external"].set_index("stay_id").state7.reindex(ids).values == 2).astype(int)
        f_of = of.reindex(ids).fillna(False).values.astype(bool) if of is not None else None
        for (d, m), df in preds.items():
            p = df[df.partition == "external"].set_index("stay_id").p.reindex(ids).values
            if np.isnan(p).any(): continue
            a = citl(y[upd], p[upd]); rc = _lr_unpen().fit(lp(p[upd]).reshape(-1, 1), y[upd])
            versions = {"original": p, "intercept_update": expit(a + lp(p)), "intercept_slope_update": rc.predict_proba(lp(p).reshape(-1, 1))[:, 1]}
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
                ys = y[s].astype(float); vs = {v: pv[s] for v, pv in versions.items()}; names = list(vs)
                V = np.column_stack([ys] + [vs[v] for v in names] + [(vs[v] - ys) ** 2 for v in names])
                n_ = len(V); rngb = RNG("R4", src, sub_name, d, m); S_ = []
                for c in range(0, B, 50):
                    k = min(50, B - c)
                    S_.append(np.stack([np.bincount(rngb.integers(0, n_, n_), minlength=n_) for _ in range(k)]).astype(float) @ V)
                S_ = np.vstack(S_); k_ = len(names)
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
            say(f"P1/R4 {src} {d}-{m} O/E " + "  ".join(f"{r['version']} {r['oe']:.2f}" for r in r0))
    return pd.DataFrame(rows)

def run_P1(log):
    info = []
    for src in ("mimiciii", "mimiciv"):
        try: info.append(train_D1p2(src, log))
        except FileNotFoundError as e: say("P1: cannot train D1p2 for", src, "-", e); log.setdefault("P1_errors", []).append(str(e))
    rows, pairs = [], []
    for src in ("mimiciii", "mimiciv"):
        of = overlap_free(OTHER[src])
        for m in ("LR", "XGB"):
            P = {d: load_pred(src, d, m) for d in ("D1p2", "D1", "D2", "D1p")}
            if P["D1p2"] is None: say("P1: no D1p2", src, m); continue
            for cohort_name, part in (("internal", "test"), ("external", "external"), ("external_overlap_free", "external")):
                ids, y, _, _ = subset(P["D1p2"], part)
                s = np.ones(len(ids), bool)
                if cohort_name == "external_overlap_free":
                    if of is None: continue
                    s = of.reindex(ids).fillna(False).values.astype(bool)
                if s.sum() < 50: continue
                pp = {d: df[df.partition == part].set_index("stay_id").p.reindex(ids).values[s] for d, df in P.items() if df is not None}
                yy = y[s]; t = time.time()
                for d, p in pp.items():
                    r = metric_block(yy, p, ("R2", src, m, cohort_name))          # same resamples as R2 of step 12
                    rows.append(dict(source=src, cohort=cohort_name, population="all_at_risk", design=d, model=m, n=int(s.sum()),
                                     prevalence=yy.mean(), mean_pred=p.mean(), **r))
                    say(f"P1 {src} {d:4s}-{m:3s} {cohort_name:22s} AUROC {r['auroc']:.3f} Brier {r['brier']:.4f} O/E {r['oe']:.2f} "
                        f"CITL {r['citl']:+.2f} slope {r['slope']:.2f}")
                for comp, fam in (("D1", "D1p2_vs_D1_D2"), ("D2", "D1p2_vs_D1_D2"), ("D1p", "D1p2_vs_old_D1p")):
                    if comp not in pp: continue
                    for r in paired(yy, pp["D1p2"], pp[comp], ("R2pair", src, m, cohort_name)):
                        pairs.append(dict(family=fam, source=src, cohort=cohort_name, model=m, design="D1p2", comparator=comp, n=int(s.sum()), **r))
                say(f"P1 {src} {m} {cohort_name} evaluated ({time.time() - t:.0f}s)")
    out = {"P1": pd.DataFrame(rows), "P1_pairs": bh(pd.DataFrame(pairs), by="family"), "P1_training": pd.DataFrame(info)}
    t = time.time(); out["P1_R3"] = run_R3_rows(["D1p2"]); say(f"P1 R3 rows ({time.time() - t:.0f}s)")
    t = time.time(); out["P1_R4"] = run_R4_rows(["D1p2"]); say(f"P1 R4 rows ({time.time() - t:.0f}s)")
    return out

# ================================================================ P2 Table 1, missingness, predictor dictionary
def _load_variables_module():
    f = ROOT / "src" / "grud" / "variables.py"
    spec = importlib.util.spec_from_file_location("grud_variables", f); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod); return mod
TEXT_LABEL = {"heart_rate": "heart rate", "respiratory_rate": "respiratory rate", "spo2": "SpO2", "systolic_bp": "systolic bp",
              "diastolic_bp": "diastolic bp", "mean_bp": "mean bp", "temperature": "temperature", "gcs_eye": "GCS eye",
              "gcs_verbal": "GCS verbal", "gcs_motor": "GCS motor", "fio2": "FiO2", "peep": "PEEP", "tidal_volume": "tidal volume",
              "lactate": "lactate", "creatinine": "creatinine", "blood_urea_nitrogen": "BUN", "sodium": "sodium", "potassium": "potassium",
              "chloride": "chloride", "bicarbonate": "bicarbonate", "glucose": "glucose", "wbc": "WBC", "hemoglobin": "hemoglobin",
              "hematocrit": "hematocrit", "platelets": "platelets", "inr": "INR", "pt": "PT", "ptt": "PTT", "bilirubin": "bilirubin",
              "alt": "ALT", "ast": "AST", "alp": "ALP", "ph": "pH", "po2": "PaO2", "pco2": "PaCO2", "base_excess": "base excess",
              "calcium": "calcium", "phosphate": "phosphate", "magnesium": "magnesium"}
STAT_TEXT = {"mean": "mean of all values", "min": "minimum", "max": "maximum", "std": "standard deviation (pandas, ddof=1; NaN if one value)",
             "range": "max - min"}
WINDOW = ("charttime in [ICU intime, intime + 24 h), before the end of the ICU stay, and storetime <= intime + 24 h where recorded "
          "(MIMIC-III LABEVENTS has no storetime); labs matched on subject_id")
def predictor_dictionary(V):
    items = {**{k: ("chart",) + v for k, v in V.CHART_ITEMS.items()}, **{k: ("lab",) + v for k, v in V.LAB_ITEMS.items()}}
    rows = [dict(predictor="age", variable="age", statistic="", source="demographics",
                 table_mimiciii="PATIENTS.DOB, ADMISSIONS.ADMITTIME", table_mimiciv="hosp/patients.anchor_age, anchor_year; hosp/admissions.admittime",
                 itemids_mimiciii="", itemids_mimiciv="", unit="years", raw_units="", conversion="",
                 definition="MIMIC-III: admission year - birth year (shifted ages > 100 set to 90); MIMIC-IV: anchor_age + (admission year - anchor_year)",
                 plausible_range="", llm_text_label="age"),
            dict(predictor="male", variable="sex", statistic="", source="demographics", table_mimiciii="PATIENTS.GENDER",
                 table_mimiciv="hosp/patients.gender", itemids_mimiciii="", itemids_mimiciv="", unit="1 = male, 0 = female", raw_units="",
                 conversion="", definition="recorded sex", plausible_range="", llm_text_label="male / female")]
    for v in V.VARIABLES:
        its = sorted(k for k, x in items.items() if x[1] == v); src = items[its[0]][0]
        units = sorted({items[k][2] for k in its}); conv = sorted({items[k][3] for k in its if items[k][3]})
        unit = V.UNIT_OUT.get(v, units[0])
        if src == "chart":
            cv = [k for k in its if k < 220000]; mv = [k for k in its if k >= 220000]
            i3 = f"CareVue: {', '.join(map(str, cv))}; MetaVision: {', '.join(map(str, mv))}"; i4 = ", ".join(map(str, mv))
            t3, t4 = "CHARTEVENTS (ERROR = 1 rows dropped)", "icu/chartevents"
        else:
            i3 = i4 = ", ".join(map(str, its)); t3, t4 = "LABEVENTS", "hosp/labevents"
        excl = "; ".join(f"{k}: {why}" for k, (vv, why) in V.EXCLUDED_ITEMIDS.items() if vv == v)
        lo, hi = V.PLAUSIBLE[v]
        cdesc = {"f_to_c": "Fahrenheit items converted to Celsius; values > 50 treated as mislabelled Fahrenheit",
                 "fio2_to_pct": "values <= 1 treated as fractions and multiplied by 100"}
        for s in STATS:
            rows.append(dict(predictor=f"{v}_{s}", variable=v, statistic=s, source=src, table_mimiciii=t3, table_mimiciv=t4,
                             itemids_mimiciii=i3, itemids_mimiciv=i4, unit=unit, raw_units=" / ".join(units),
                             conversion="; ".join(cdesc[c] for c in conv), definition=f"{STAT_TEXT[s]} of valuenum; window: {WINDOW}",
                             plausible_range=f"[{lo}, {hi}] {unit}; values outside set to missing", llm_text_label=TEXT_LABEL.get(v, ""),
                             excluded_itemids=excl))
    return pd.DataFrame(rows)

def _race(db, co):
    try:
        if db == "mimiciii":
            ad = pd.read_csv(M3 / "ADMISSIONS.csv.gz", usecols=["HADM_ID", "ETHNICITY"]).rename(columns={"HADM_ID": "hadm_id", "ETHNICITY": "race"})
        else:
            ad = pd.read_csv(M4 / "hosp" / "admissions.csv.gz", usecols=["hadm_id", "race"])
    except Exception as e:
        say(f"P2 WARNING: race for {db} not available ({type(e).__name__}: {e})"); return pd.Series("unavailable", index=co.index)
    r = co[["hadm_id"]].merge(ad.drop_duplicates("hadm_id"), on="hadm_id", how="left").race.astype(str).str.upper().values
    r = pd.Series(r, index=co.index)
    return pd.Series(np.select([r.str.contains("WHITE"), r.str.contains("BLACK"), r.str.contains("HISPANIC|LATINO"), r.str.contains("ASIAN")],
                               ["White", "Black", "Hispanic/Latino", "Asian"], "Other/unknown"), index=co.index)

def _fmt_n(n): return "<11" if 0 < n < SMALL else f"{int(n)}"
def table1_rows(co, release, part):
    rows = []; N = len(co)
    def cont(name, x, unit=""):
        x = pd.Series(x).dropna()
        if len(x) < SMALL:
            rows.append(dict(characteristic=name, level=unit, n=len(x), display="<11 observations")); return
        q1, md, q3 = np.percentile(x, [25, 50, 75])
        rows.append(dict(characteristic=name, level=unit, n=len(x), median=md, q1=q1, q3=q3, display=f"{md:.1f} ({q1:.1f}-{q3:.1f})"))
    def cat(name, s, order=None):
        vc = pd.Series(s).astype(str).value_counts()
        levels = order if order is not None else sorted(vc.index)
        counts = {l: int(vc.get(l, 0)) for l in levels}
        supp = {l for l, c in counts.items() if 0 < c < SMALL}
        if len(supp) == 1 and len(counts) > 1:        # complementary suppression: one hidden cell could be derived from N
            rest = sorted((c, l) for l, c in counts.items() if l not in supp and c > 0)
            if rest: supp.add(rest[0][1])
        for l in levels:
            c = counts[l]
            if l in supp: rows.append(dict(characteristic=name, level=l, n=np.nan, pct=np.nan, display="<11" if c < SMALL else "suppressed (complementary)"))
            else: rows.append(dict(characteristic=name, level=l, n=c, pct=100 * c / N, display=f"{c} ({100 * c / N:.1f}%)"))
    rows.append(dict(characteristic="stays (n)", level="", n=N, display=_fmt_n(N)))
    cont("age, years, median (IQR)", co.age)
    cat("sex", np.where(co.male == 1, "male", "female"), ["male", "female"])
    cat("race/ethnicity", co.race_group, ["White", "Black", "Hispanic/Latino", "Asian", "Other/unknown"])
    cat("first care unit", co.first_careunit.fillna("unknown"))
    if "dbsource" in co: cat("era: MIMIC-III database source", co.dbsource.fillna("unknown"))
    if "anchor_year_group" in co: cat("era: MIMIC-IV anchor_year_group", co.anchor_year_group.fillna("unknown"))
    cat("state at day 7", co.state7.map({0: "left ICU alive", 1: "died in ICU", 2: "still in ICU (prolonged)"}),
        ["left ICU alive", "died in ICU", "still in ICU (prolonged)"])
    cont("ICU length of stay, days, median (IQR)", co.icu_los_days)
    icu_d = co.end_state.astype(str).eq("icu_death")
    hd = co.hosp_death == 1 if "hosp_death" in co else co.hosp_survivor == 0
    cat("ICU death (any time)", np.where(icu_d, "yes", "no"), ["yes", "no"])
    cat("hospital death after ICU discharge", np.where(hd & ~icu_d, "yes", "no"), ["yes", "no"])
    cat("alive at hospital discharge", np.where(co.hosp_survivor == 1, "yes", "no"), ["yes", "no"])
    if co.overlap_free.notna().any():
        cat("admission period", np.where(co.overlap_free.astype(bool), "overlap-free", "2008-2012 overlap period (estimated)"),
            ["overlap-free", "2008-2012 overlap period (estimated)"])
    for r in rows: r.update(release=release, partition=part)
    return rows

def run_P2(log):
    out_long, miss = [], []
    for db, rel in (("mimiciii", "MIMIC-III"), ("mimiciv", "MIMIC-IV")):
        co = cohort(db).copy(); co["los_h"] = co.icu_los_days * 24
        at = (co.los_h > W).values
        co["race_group"] = _race(db, co).values
        of = overlap_free(db); co["overlap_free"] = of.reindex(co.stay_id.values).values if of is not None else np.nan
        ca = co[at]
        for part in ("all", "train", "val", "test"):
            sub = ca if part == "all" else ca[ca.partition == part]
            out_long += table1_rows(sub, rel, part)
        say(f"P2 {rel}: at-risk {at.sum()} (train {(ca.partition == 'train').sum()}, val {(ca.partition == 'val').sum()}, test {(ca.partition == 'test').sum()})")
        # ---- missingness: share of at-risk stays with no observation of the variable in the 24 h window
        try: V = _load_variables_module()
        except Exception as e:                       # fall back to the variable names in the feature file
            say(f"P2 WARNING: src/grud/variables.py not loaded ({e}); variable list taken from the feature file")
            cols = pd.read_parquet(J / "feat" / f"{db}_{W}h_agg.parquet").columns
            V = type("V", (), dict(VARIABLES=[c[:-5] for c in cols if c.endswith("_mean")], CHART_ITEMS={}))
        mf = J / "feat" / f"{db}_{W}h_miss.parquet"; how = "miss.parquet"
        if mf.exists():
            M = pd.read_parquet(mf)
            if len(M) != len(co): raise ValueError(f"{mf.name}: {len(M)} rows vs cohort {len(co)}")
            M = M.reset_index(drop=True)[at]
            meas = {v: M[f"{v}_measured"].values.astype(bool) for v in V.VARIABLES}
        else:
            how = "agg NaN"; X = pd.read_parquet(J / "feat" / f"{db}_{W}h_agg.parquet").reset_index(drop=True)[at]
            meas = {v: X[f"{v}_mean"].notna().values for v in V.VARIABLES}
        n = int(at.sum()); chart_vars = {x[0] for x in V.CHART_ITEMS.values()}
        src_of = {v: ("chart" if v in chart_vars else "lab") if chart_vars else "" for v in V.VARIABLES}
        trp = (ca.partition == "train").values
        for v in V.VARIABLES:
            nm = int((~meas[v]).sum()); nm_tr = int((~meas[v][trp]).sum())
            miss.append(dict(release=rel, variable=v, source=src_of[v], n_at_risk=n, n_missing=nm if not 0 < nm < SMALL else np.nan,
                             pct_missing=100 * nm / n if not 0 < nm < SMALL else np.nan,
                             n_missing_display=_fmt_n(nm), pct_missing_train=100 * nm_tr / trp.sum() if not 0 < nm_tr < SMALL else np.nan,
                             selector_drops_if_missing_share_above=60.0, derived_from=how))
    L = pd.DataFrame(out_long)
    L["column"] = L.release + " | " + L.partition
    wide = L.pivot_table(index=["characteristic", "level"], columns="column", values="display", aggfunc="first", sort=False)
    order = [f"{r} | {p}" for r in ("MIMIC-III", "MIMIC-IV") for p in ("all", "train", "val", "test")]
    wide = wide.reindex(columns=[c for c in order if c in wide.columns]).reset_index()
    try: dic = predictor_dictionary(_load_variables_module())
    except Exception as e: say(f"P2 WARNING: predictor dictionary not written ({type(e).__name__}: {e})"); dic = None
    return {"P2": wide, "P2_long": L, "P2_missingness": pd.DataFrame(miss), "P2_dictionary": dic}

def run_P2S(log):
    rows = []
    for src in ("mimiciii", "mimiciv"):
        Xs, cos = load_xy(src)
        tr = (cos.partition == "train").values; s7 = cos.state7.values
        sets = {"D1": (tr & (cos.hosp_survivor.values == 1), (cos.icu_los_days.values > 7).astype(int)),
                "D2_D3_D4": (tr, (s7 == 2).astype(int)),
                "D1p2": (tr & (s7 != 1), (s7 == 2).astype(int))}
        for name, (r_, y) in sets.items():
            t = time.time()
            if name == "D1p2" and src in LOG.get("P1_selected_coef", {}):
                coef = pd.Series(LOG["P1_selected_coef"][src]); sel = LOG["P1_selected"][src]; how = "from P1 fit"
            else:
                s = _selector().fit(Xs[r_].reset_index(drop=True), y[r_]); coef = s.elasticnet_coef_; sel = list(s.selected_cols_); how = "refit"
            rank = {c: i + 1 for i, c in enumerate(sel)}
            for c in Xs.columns:
                rows.append(dict(source=src, selector_set=name, predictor=c, selected=int(c in rank), rank=rank.get(c, np.nan),
                                 abs_std_coef=float(coef.get(c, np.nan)) if c in coef.index else np.nan, n_train=int(r_.sum())))
            say(f"P2S {src} {name}: {len(sel)} of {Xs.shape[1]} predictors selected ({how}, {time.time() - t:.0f}s)")
    S = pd.DataFrame(rows)
    dic = predictor_dictionary(_load_variables_module())
    wide = S.pivot_table(index="predictor", columns=["source", "selector_set"], values="selected", aggfunc="first")
    wide.columns = [f"selected_{a}_{b}" for a, b in wide.columns]
    return {"P2S": S, "P2S_dictionary": dic.merge(wide.reset_index(), on="predictor", how="left")}

# ================================================================ P3 recalibrated paired tests
def run_P3(log):
    comps = [d.strip() for d in ARGS.p3_designs.split(",") if d.strip()]
    rows, mets = [], []
    for src in ("mimiciii", "mimiciv"):
        of = overlap_free(OTHER[src])
        for m in MODELS:
            P = {d: load_pred(src, d, m) for d in ["D1"] + comps}
            P = {d: v for d, v in P.items() if v is not None}
            if "D1" not in P: continue
            rc = {}
            for d, df in P.items():                     # 09 A4: logistic recalibration on the SOURCE validation partition
                va = df[df.partition == "val"]
                rc[d] = _lr_unpen().fit(lp(va.p.values).reshape(-1, 1), (va.state7.values == 2).astype(int))
            for cohort_name, part in (("internal", "test"), ("external", "external"), ("external_overlap_free", "external")):
                ids, y, _, _ = subset(P["D1"], part)
                s = np.ones(len(ids), bool)
                if cohort_name == "external_overlap_free":
                    if of is None: continue
                    s = of.reindex(ids).fillna(False).values.astype(bool)
                if s.sum() < 50 or not 0 < y[s].sum() < s.sum(): continue
                arms = {}
                for d, df in P.items():
                    p = df[df.partition == part].set_index("stay_id").p.reindex(ids).values[s]
                    if np.isnan(p).any(): say(f"P3 {src} {d}-{m}: stays missing, skipped"); continue
                    arms[f"{d}|raw"] = p; arms[f"{d}|recal"] = rc[d].predict_proba(lp(p).reshape(-1, 1))[:, 1]
                t = time.time(); yy = y[s]
                point, R = boot_multi(yy, arms, ("P3", src, m, cohort_name), B)
                for a, pv in arms.items():
                    d, ver = a.split("|")
                    r = dict(source=src, cohort=cohort_name, model=m, design=d, version=ver, n=int(s.sum()), prevalence=yy.mean(), mean_pred=pv.mean(),
                             citl=citl(yy, pv), slope=slope(yy, pv))
                    for k in ("auroc", "brier", "oe"):
                        r[k] = float(_val(point[a], k)); r[k + "_lo"], r[k + "_hi"] = np.percentile(_val(R[a], k), [2.5, 97.5])
                    mets.append(r)
                plan = [("recalD1_vs_recalDk", "D1|recal", f"{d}|recal", ("auroc", "brier", "abs_log_oe")) for d in comps if f"{d}|recal" in arms]
                plan += [("recalD1_vs_rawDk", "D1|recal", f"{d}|raw", ("auroc", "brier", "abs_log_oe")) for d in comps if f"{d}|raw" in arms]
                plan += [("recalD1_vs_rawD1", "D1|recal", "D1|raw", ("brier", "abs_log_oe"))]   # AUROC unchanged by a monotone map
                for fam, a, b, mt in plan:
                    for r in pair_rows(point, R, a, b, mt):
                        rows.append(dict(family=fam, source=src, cohort=cohort_name, model=m, arm=a, comparator=b, n=int(s.sum()), **r))
                say(f"P3 {src} {m:4s} {cohort_name:22s} arms {len(arms)}  recal Brier D1 {_val(point['D1|recal'], 'brier'):.4f} "
                    + " ".join(f"{d} {_val(point[d + '|recal'], 'brier'):.4f}" for d in comps if d + '|recal' in point) + f" ({time.time() - t:.0f}s)")
    pr = bh(pd.DataFrame(rows), by="family")
    if len(pr): pr = bh(pr, out="p_bh_all_P3")
    return {"P3": pr, "P3_metrics": pd.DataFrame(mets)}

# ================================================================ P4 LLM comparison by overlap period (R5 of step 12)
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
def trim_examples(examples, k):
    ex = list(examples)
    while len(ex) > k:
        for flag in (1, 0):
            idx = [i for i, e in enumerate(ex) if e["prolonged"] == flag]
            if idx and len(ex) > k: ex.pop(idx[-1])
    return ex

def llm_arms():
    """LLM, kNN and trained-model arms on the 1,000 LLM patients, exactly as R5 of step 12 (+ D1p2_XGB)"""
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import NearestNeighbors
    cases = [json.loads(l) for l in open(LLM / "llm_cases_24h.jsonl", encoding="utf-8")]
    llm, kused = {}, {}
    for f in sorted(glob.glob(str(LLM / "preds" / "*.json"))):
        name = Path(f).stem
        if name.endswith(".before_fix"): continue
        d = json.load(open(f))
        llm[name] = pd.Series({cid: (float(v["p"]) if v.get("p") is not None and "probability" in str(v.get("raw", "")) else np.nan)
                               for cid, v in d.items()})
        kused[name] = {cid: v.get("k") for cid, v in d.items()}
    trimmed_any = {n: sum(1 for c in cases if (kused[n].get(c["case_id"]) or 99) < len(c["examples"])) for n in llm if n.endswith("fewshot")}
    meta = pd.DataFrame([dict(case_id=c["case_id"], tag=c["case_id"].split("_")[0], stay_id=int(c["case_id"].split("_")[1]),
                              direction=DIR[c["case_id"].split("_")[0]][2],
                              identical=any(e["text"].strip() == c["case_text"].strip() for e in c["examples"])) for c in cases]).set_index("case_id")
    arms = {f"LLM:{k}": v for k, v in llm.items()}; knn = {}
    for tag, (src, tgt, lab) in DIR.items():
        cs = [c for c in cases if c["case_id"].startswith(tag)]
        if not cs: continue
        co_s = cohort(src); Xs = pd.read_parquet(J / "feat" / f"{src}_{W}h_agg.parquet"); Xs.index = co_s.stay_id.values
        cols = ["age", "male"] + [f"{v}_{s}" for v in LABELS.values() if v != "age" for s in ("mean", "min", "max")]
        cols = [c for c in cols if c in Xs.columns]
        trm = ((co_s.icu_los_days * 24 > W) & (co_s.partition == "train") & (co_s.hosp_survivor == 1)).values
        Xtr = Xs.loc[co_s.stay_id.values[trm], cols].astype(float); ytr = (co_s.icu_los_days.values[trm] > 7).astype(int)
        imp = SimpleImputer(strategy="median").fit(Xtr); sc = StandardScaler().fit(imp.transform(Xtr))
        Z = lambda D: sc.transform(imp.transform(pd.DataFrame(D).reindex(columns=cols).astype(float)))
        for c in cs:
            zc = Z([parse_text(c["case_text"])[0]])[0]
            arm_lists = {"all": c["examples"]}
            for name in llm:
                if name.endswith("fewshot") and trimmed_any.get(name):
                    k = kused[name].get(c["case_id"])
                    arm_lists[name] = trim_examples(c["examples"], k) if k is not None and 0 < k < len(c["examples"]) else c["examples"]
            for an, exs in arm_lists.items():
                pe = [parse_text(e["text"])[0] for e in exs]; ye = np.array([e["prolonged"] for e in exs], float)
                dist = np.sqrt(((Z(pe) - zc) ** 2).sum(1)); w = 1.0 / (dist + 1e-3)
                knn.setdefault("kNN:fewshot_w" + ("" if an == "all" else f"[{an}]"), {})[c["case_id"]] = float((w * ye).sum() / w.sum())
        co_t = cohort(tgt); Xt = pd.read_parquet(J / "feat" / f"{tgt}_{W}h_agg.parquet"); Xt.index = co_t.stay_id.values
        ids = [int(c["case_id"].split("_")[1]) for c in cs]
        Zc = Z(Xt.reindex(ids)[cols]); Ztr = Z(Xtr)
        dist, ind = NearestNeighbors(n_neighbors=25).fit(Ztr).kneighbors(Zc)
        for k in (8, 25):
            d_, i_ = dist[:, :k], ind[:, :k]; w = 1.0 / (d_ + 1e-3)
            for c, pw, pu in zip(cs, (w * ytr[i_]).sum(1) / w.sum(1), ytr[i_].mean(1)):
                knn.setdefault(f"kNN:train_k{k}_w", {})[c["case_id"]] = float(pw)
                knn.setdefault(f"kNN:train_k{k}_unw", {})[c["case_id"]] = float(pu)
        say(f"P4 {lab}: {len(cs)} cases, kNN space {len(cols)} columns")
    arms.update({k: pd.Series(v) for k, v in knn.items()})
    for dm in ("D1_XGB", "D1_LR", "D1p_XGB", "D1p2_XGB", "D3_XGB", "D2_XGB"):
        d, m = dm.split("_"); parts = []
        for tag, (src, tgt, lab) in DIR.items():
            df = load_pred(src, d, m)
            if df is None: continue
            df = df[df.partition == "external"].set_index("stay_id").p
            mt = meta[meta.tag == tag]; parts.append(pd.Series(df.reindex(mt.stay_id.values).values, index=mt.index))
        if len(parts) == 2: arms[f"trained:{dm}"] = pd.concat(parts)
    y_all = pd.concat([pd.Series((cohort(DIR[t][1]).set_index("stay_id").state7.reindex(meta[meta.tag == t].stay_id.values).values == 2).astype(float),
                                 index=meta[meta.tag == t].index) for t in DIR if (meta.tag == t).any()])
    return arms, meta, y_all

def run_P4(log):
    arms, meta, y_all = llm_arms()
    ofl = []
    for t in meta.tag.unique():
        of = overlap_free(DIR[t][1])                    # the cases are stays of the TARGET release
        if of is None: raise RuntimeError(f"overlap-free flag unavailable for {DIR[t][1]}")
        ofl.append(pd.Series(of.reindex(meta[meta.tag == t].stay_id.values).fillna(False).values.astype(bool), index=meta[meta.tag == t].index))
    meta["overlap_free"] = pd.concat(ofl).reindex(meta.index).values
    counts = {f"{d}|{'overlap_free' if f else 'overlap_period'}": _fmt_n(int(((meta.direction == d) & (meta.overlap_free == f)).sum()))
              for d in meta.direction.unique() for f in (True, False)}
    log["P4_counts"] = counts; say("P4 sample by period:", counts)
    subsets = {}
    for per, mask in (("overlap_free", meta.overlap_free.values), ("overlap_period", ~meta.overlap_free.values), ("all", np.ones(len(meta), bool))):
        subsets[f"both|{per}"] = meta.index[mask]
        for d in ("III->IV", "IV->III"): subsets[f"{d}|{per}"] = meta.index[mask & (meta.direction == d).values]
        if per != "all": subsets[f"both_excl_identical_text|{per}"] = meta.index[mask & ~meta.identical.values]
    llm_names = [a for a in arms if a.startswith("LLM:")]
    rows, pairs = [], []
    for sn, idx in subsets.items():
        y = y_all.reindex(idx).values
        for an, s in arms.items():
            p = s.reindex(idx).values.astype(float); ok = ~np.isnan(p) & ~np.isnan(y)
            npos = int(y[ok].sum()) if ok.any() else 0; nneg = int(ok.sum()) - npos
            if ok.sum() < 20 or npos < 5 or nneg < 5: continue
            r = metric_block(y[ok], p[ok], ("P4", sn, an), which=("auroc", "brier", "oe"))
            sm = npos < SMALL or nneg < SMALL
            rows.append(dict(subset=sn.split("|")[0], period=sn.split("|")[1], arm=an, n=int(ok.sum()), missing=int((~ok).sum()),
                             n_events=_fmt_n(npos), prevalence=np.nan if sm else y[ok].mean(), small_cell=sm, mean_pred=p[ok].mean(),
                             distinct_values=int(len(np.unique(p[ok]))), auprc=average_precision_score(y[ok], p[ok]), **r))
        comps = [a for a in arms if a.startswith("kNN:") and "[" not in a] + [a for a in ("trained:D1_XGB", "trained:D3_XGB") if a in arms]
        plan = [(la, c) for la in llm_names for c in comps]
        for la in llm_names:
            if f"kNN:fewshot_w[{la[4:]}]" in arms: plan.append((la, f"kNN:fewshot_w[{la[4:]}]"))
        if "trained:D1_XGB" in arms: plan += [(c, "trained:D1_XGB") for c in comps if c.startswith("kNN:")]
        for a1, a2 in plan:
            p1 = arms[a1].reindex(idx).values.astype(float); p2 = arms[a2].reindex(idx).values.astype(float)
            ok = ~np.isnan(p1) & ~np.isnan(p2) & ~np.isnan(y)
            if ok.sum() < 20 or not 5 <= y[ok].sum() <= ok.sum() - 5: continue
            for r in paired(y[ok], p1[ok], p2[ok], ("P4pair", sn, a1, a2), metrics=("auroc", "brier")):
                pairs.append(dict(subset=sn.split("|")[0], period=sn.split("|")[1], arm=a1, comparator=a2, n=int(ok.sum()), **r))
        say(f"P4 {sn}: n {len(idx)}")
    R = pd.DataFrame(rows); PR = pd.DataFrame(pairs)
    if len(PR): PR = bh(PR, by="period")            # BH within each period family
    if len(R):
        pd.set_option("display.width", 220)
        print(R[R.subset == "both"][["period", "arm", "n", "auroc", "auroc_lo", "auroc_hi", "brier", "oe"]].round(3).to_string(index=False), flush=True)
    return {"P4": R, "P4_pairs": PR}

# ================================================================ P5 seed variability
def run_P5(log):
    seeds = [int(s) for s in ARGS.seed_list.split(",")]
    rows = []
    for src in ("mimiciii", "mimiciv"):
        mf = RES / f"meta_{src}_{W}h.json"
        if not mf.exists(): say("P5: missing", mf); log.setdefault("P5_errors", []).append(f"missing {mf.name}"); continue
        meta = json.load(open(mf)); of = overlap_free(OTHER[src])
        Xs, cos = load_xy(src); Xt, cot = load_xy(OTHER[src])
        tr = (cos.partition == "train").values; te = (cos.partition == "test").values
        y_prol_s = (cos.state7 == 2).astype(int).values; y_prol_t = (cot.state7 == 2).astype(int).values
        f_of = of.reindex(cot.stay_id.values).fillna(False).values.astype(bool) if of is not None else None
        for design in ("D1", "D2"):
            key = f"{design}_XGB"
            if key not in meta: say("P5: no", key, "in", mf.name); continue
            params = meta[key]["params"]
            rows_ = tr & (cos.hosp_survivor.values == 1) if design == "D1" else tr
            ytr = ((cos.icu_los_days.values > 7).astype(int) if design == "D1" else y_prol_s)[rows_]
            t = time.time(); Xtr = Xs[rows_].reset_index(drop=True)
            prep = Prep().fit(Xtr, ytr); Ztr, Zs, Zt = prep(Xtr), prep(Xs), prep(Xt)
            say(f"P5 {src} {design}: Prep fitted ({time.time() - t:.0f}s), params {params}")
            orig = load_pred(src, design, "XGB")
            for seed in seeds:
                t = time.time()
                clf = make("XGB", params, seed=seed).fit(Ztr, ytr)
                ps, pt = clf.predict_proba(Zs)[:, 1], clf.predict_proba(Zt)[:, 1]
                extra = {}
                if seed == 42 and orig is not None:            # reproduction check of the saved model
                    o = orig[orig.partition == "external"].set_index("stay_id").p.reindex(cot.stay_id.values).values
                    extra["max_abs_diff_vs_saved_predictions"] = float(np.nanmax(np.abs(o - pt)))
                for cname, yy, pp in (("internal", y_prol_s[te], ps[te]), ("external", y_prol_t, pt),
                                      ("external_overlap_free", y_prol_t[f_of] if f_of is not None else None, pt[f_of] if f_of is not None else None)):
                    if yy is None or len(yy) < 50: continue
                    rows.append(dict(source=src, design=design, model="XGB", seed=seed, cohort=cname, n=len(yy), auroc=auroc(yy, pp),
                                     brier=brier(yy, pp), oe=oe(yy, pp), citl=citl(yy, pp), slope=slope(yy, pp), mean_pred=pp.mean(), **extra))
                r = [x for x in rows if x["source"] == src and x["design"] == design and x["seed"] == seed and x["cohort"] == "external"][0]
                say(f"P5 {src} {design} seed {seed:3d}: external AUROC {r['auroc']:.4f} Brier {r['brier']:.4f} O/E {r['oe']:.3f} "
                    f"{extra if extra else ''} ({time.time() - t:.0f}s)")
    R = pd.DataFrame(rows)
    if len(R):
        g = R.groupby(["source", "design", "model", "cohort"])
        S = []
        for k, d in g:
            for mt in ("auroc", "brier", "oe", "citl", "slope"):
                S.append(dict(zip(["source", "design", "model", "cohort"], k), seed="summary", metric=mt, n_seeds=len(d),
                              mean=d[mt].mean(), sd=d[mt].std(ddof=1), min=d[mt].min(), max=d[mt].max()))
        R = pd.concat([R, pd.DataFrame(S)], ignore_index=True)
    return {"P5": R}

# ================================================================ driver
OUTFILES = {"ENV": ["round4_software_versions.json"], "PT": ["round4_llm_prompt_templates.txt"],
            "P1": ["round4_24h_P1_D1p2.csv"], "P2": ["round4_table1.csv"], "P2S": ["round4_selected_predictors.csv"],
            "P3": ["round4_P3_recal_pairs.csv"], "P4": ["round4_P4_llm_overlapfree.csv"], "P5": ["round4_P5_seeds.csv"]}
TABFILE = {"P1": "round4_24h_P1_D1p2.csv", "P1_pairs": "round4_24h_P1_D1p2_pairs.csv", "P1_training": "round4_24h_P1_D1p2_training.csv",
           "P1_R3": "round4_24h_P1_D1p2_R3.csv", "P1_R4": "round4_24h_P1_D1p2_R4.csv",
           "P2": "round4_table1.csv", "P2_long": "round4_table1_long.csv", "P2_missingness": "round4_missingness.csv",
           "P2_dictionary": "round4_predictor_dictionary.csv",
           "P2S": "round4_selected_predictors.csv", "P2S_dictionary": "round4_predictor_dictionary_with_selection.csv",
           "P3": "round4_P3_recal_pairs.csv", "P3_metrics": "round4_P3_recal_metrics.csv",
           "P4": "round4_P4_llm_overlapfree.csv", "P4_pairs": "round4_P4_llm_overlapfree_pairs.csv", "P5": "round4_P5_seeds.csv"}

def main():
    global ARGS, ROOT, J, PRED, RES, LLM, M3, M4, B, B_SLOPE, LOG
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default="ENV,PT,P1,P2,P2S,P3,P4,P5", help="comma-separated subset of ENV,PT,P1,P2,P2S,P3,P4,P5")
    ap.add_argument("--force", action="store_true", help="recompute parts whose main output exists")
    ap.add_argument("--retrain", action="store_true", help="P1: retrain D1p2 even if its predictions exist")
    ap.add_argument("--seeds", action="store_true", help="make sure P5 runs (it is in the default list anyway)")
    ap.add_argument("--skip-seeds", action="store_true", help="leave P5 out")
    ap.add_argument("--seed-list", default="42,1,2,3,4", help="P5 XGBoost seeds (42 = the original models)")
    ap.add_argument("--p3-designs", default="D2,D3,D4,D4raw", help="P3 comparators of D1")
    ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--boot-slope", type=int, default=300)
    ap.add_argument("--root", default=None, help="Code folder (default: parent of this script's folder)")
    ARGS = ap.parse_args()
    ROOT = Path(ARGS.root).resolve() if ARGS.root else Path(__file__).resolve().parents[1]
    J = ROOT / "jbi"; PRED = J / "res" / "pred"; RES = J / "res"; LLM = ROOT / "llm_v2"
    M3 = ROOT / "mimic-iii-clinical-database-1.4" / "mimic-iii-clinical-database-1.4"; M4 = ROOT / "mimic-iv-2.2"
    RES.mkdir(parents=True, exist_ok=True); PRED.mkdir(parents=True, exist_ok=True)
    B, B_SLOPE = ARGS.boot, min(ARGS.boot_slope, ARGS.boot)
    lf = RES / f"round4_{W}h_log.json"
    LOG = json.load(open(lf)) if lf.exists() else {}
    parts = [r.strip().upper() for r in ARGS.only.split(",") if r.strip()]
    if ARGS.seeds and "P5" not in parts: parts.append("P5")
    if ARGS.skip_seeds: parts = [p for p in parts if p != "P5"]
    say(f"root {ROOT}; bootstrap {B} (CITL/slope {B_SLOPE}); parts {parts}")
    funcs = {"ENV": run_ENV, "PT": run_PT, "P1": run_P1, "P2": run_P2, "P2S": run_P2S, "P3": run_P3, "P4": run_P4, "P5": run_P5}
    for R in parts:
        if R not in funcs: say("unknown part", R); continue
        main_out = RES / OUTFILES[R][0]
        if main_out.exists() and not ARGS.force:
            say(f"{R}: {main_out.name} exists -> skipped (use --force)"); continue
        t = time.time(); say(f"===== {R} start")
        try:
            res = funcs[R](LOG)
        except Exception as e:
            traceback.print_exc()
            LOG[R] = dict(status="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:],
                          finished=time.strftime("%Y-%m-%d %H:%M:%S"))
            json.dump(LOG, open(lf, "w"), indent=1, default=str); say(f"===== {R} FAILED after {time.time() - t:.0f}s (logged)"); continue
        files = [OUTFILES[R][0]] if R in ("ENV", "PT") else []
        for tab, df in res.items():
            if df is None or not len(df): say(f"{R}: table {tab} empty, not written"); continue
            df.to_csv(RES / TABFILE[tab], index=False); files.append(TABFILE[tab])
        LOG[R] = dict(status="ok" if files else "empty", files=files, rows={k: int(len(v)) for k, v in res.items() if v is not None},
                      seconds=round(time.time() - t), bootstrap=B, bootstrap_slope=B_SLOPE, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        json.dump(LOG, open(lf, "w"), indent=1, default=str)
        say(f"===== {R} done in {time.time() - t:.0f}s -> {files}")
    say("ALL DONE; log:", lf)

if __name__ == "__main__":
    main()
