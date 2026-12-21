"""JBI revision, step 15: empirical audit of how the 1,000 LLM cases and their few-shot examples were selected.

The program that built llm_v2/llm_cases_24h.jsonl is lost. This step reconstructs, from the file itself and the
study cohorts, what can be established about the selection. No LLM is run. Aggregate output only (no patient-level
rows; counts 1-10 shown as "<11", with complementary suppression of shares).

 A  CASES     per direction: n, prevalence (state7 == 2 in the target release), membership of the new cohort's
              partitions (train/val/test), hospital survivors, at risk at 24 h, overlap period (definition A1 of step 9),
              in_old_cohort, stratification check (observed prolonged count vs a stratified draw / simple random sample
              from several candidate populations), and the `source_prevalence` field vs source-release prevalences.
 B  CALIB     does the text format reproduce this pipeline's feature file? Each case text is compared with its own
              stay's row of jbi/feat/{target}_24h_agg.parquet (numeric agreement with the printed precision, and exact
              string re-rendering). This tells whether exact matching of the examples is possible at all.
 C  MATCH     every distinct example text (and every case text) is matched against ALL stays of the SOURCE release and
              of the TARGET release (all partitions, all outcomes): a stay matches when sex agrees, age agrees within
              1 year and every printed value (mean, min, max) agrees within half a unit of its last printed digit
              ('loose'); 'strict' additionally requires that every variable absent from the text is missing in the
              feature file. Reported: share matched uniquely, partition / survivor / at-risk / overlap-period status of
              the matched stays, agreement of the example label with the matched stay's outcome, examples that match
              the case stay itself or the same subject (same release only; across releases only identical texts can
              be detected), reuse of examples across cases.
 D  RANKS     hypothesis H1 "the 10 examples are the 5 nearest prolonged and the 5 nearest non-prolonged source
              survivors" vs H0 "random same-class sampling". For every example: rank of its distance to the case among
              all same-class source survivors at risk at 24 h (pool = train partition, and all partitions), standardized
              Euclidean distance after median imputation (fitted on source train survivors at risk), in three spaces:
              full (age, sex, mean/min/max of every text variable), mean-only, mean + age + sex. Case vector = parsed case
              text and (sensitivity) the case's feature-file row; example vector = matched stay's feature row (matched
              examples) and parsed example text (all examples). Under H0 the rank is uniform on 1..N (median (N+1)/2,
              P(rank <= 5) = 5/N); under H1 (with the builder's metric) the ranks are exactly 1..5 per class.
 E  ORDER     class pattern of the 10 listed examples, whether distances increase with list position within class and
              overall, and the median rank by position.

Outputs: jbi/res/llm_sample_audit.json, jbi/res/llm_sample_audit_summary.txt, jbi/res/llm_sample_audit_log.json
Intermediate cache (stay-level, stays on this PC, deleted after a successful run unless --keep-cache):
         jbi/res/llm_sample_audit_cache/
Run (from Code):  python jbi\\15_llm_sample_audit.py            (resumable: cached match results are re-used)
                  python jbi\\15_llm_sample_audit.py --force    (recompute everything)
Expected runtime on the study PC: about 2-10 min (matching ~11,000 texts against ~40-70k stays per release with
age/sex blocking; ranks are vectorized numpy distances against <= ~36k pool stays per direction).
Requires: Python 3.11, numpy, pandas, scipy (no scikit-learn model fitting; no LLM; no network).
"""
import argparse, hashlib, json, platform, re, shutil, sys, time, traceback, warnings
from pathlib import Path
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
W = 24
DIR = {"IIItoIV": ("mimiciii", "mimiciv", "III->IV"), "IVtoIII": ("mimiciv", "mimiciii", "IV->III")}  # source, target, label
SMALL = 11
T0 = time.time()
def say(*a): print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)

# ---------------------------------------------------------------- text format (inferred from llm_cases_24h.jsonl)
# variable order = src/grud/variables.VARIABLES (chart variables, then lab variables, each sorted by name)
VARS = ["diastolic_bp", "fio2", "gcs_eye", "gcs_motor", "gcs_verbal", "heart_rate", "mean_bp", "peep", "respiratory_rate",
        "spo2", "systolic_bp", "temperature", "tidal_volume", "alp", "alt", "ast", "base_excess", "bicarbonate", "bilirubin",
        "blood_urea_nitrogen", "calcium", "chloride", "creatinine", "glucose", "hematocrit", "hemoglobin", "inr", "lactate",
        "magnesium", "pco2", "ph", "phosphate", "platelets", "po2", "potassium", "pt", "ptt", "sodium", "wbc"]
LAB = {"diastolic_bp": ("diastolic bp", "mmHg"), "fio2": ("FiO2", "%"), "gcs_eye": ("GCS eye", None), "gcs_motor": ("GCS motor", None),
       "gcs_verbal": ("GCS verbal", None), "heart_rate": ("heart rate", "bpm"), "mean_bp": ("mean bp", "mmHg"), "peep": ("PEEP", "cmH2O"),
       "respiratory_rate": ("respiratory rate", "insp/min"), "spo2": ("SpO2", "%"), "systolic_bp": ("systolic bp", "mmHg"),
       "temperature": ("temperature", "C"), "tidal_volume": ("tidal volume", "mL"), "alp": ("ALP", "IU/L"), "alt": ("ALT", "IU/L"),
       "ast": ("AST", "IU/L"), "base_excess": ("base excess", "mEq/L"), "bicarbonate": ("bicarbonate", "mEq/L"),
       "bilirubin": ("bilirubin", "mg/dL"), "blood_urea_nitrogen": ("BUN", "mg/dL"), "calcium": ("calcium", "mg/dL"),
       "chloride": ("chloride", "mEq/L"), "creatinine": ("creatinine", "mg/dL"), "glucose": ("glucose", "mg/dL"),
       "hematocrit": ("hematocrit", "%"), "hemoglobin": ("hemoglobin", "g/dL"), "inr": ("INR", None), "lactate": ("lactate", "mmol/L"),
       "magnesium": ("magnesium", "mg/dL"), "pco2": ("PaCO2", "mmHg"), "ph": ("pH", None), "phosphate": ("phosphate", "mg/dL"),
       "platelets": ("platelets", "K/uL"), "po2": ("PaO2", "mmHg"), "potassium": ("potassium", "mEq/L"), "pt": ("PT", "sec"),
       "ptt": ("PTT", "sec"), "sodium": ("sodium", "mEq/L"), "wbc": ("WBC", "K/uL")}
BYLAB = {l: v for v, (l, u) in LAB.items()}
FIELDS = ["age", "male"] + [f"{v}_{s}" for v in VARS for s in ("mean", "min", "max")]
FI = {f: i for i, f in enumerate(FIELDS)}
MEAN_IDX = np.array([FI[f"{v}_mean"] for v in VARS])
NUM = r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?"
PART = re.compile(rf"^(?P<lab>[A-Za-z][A-Za-z0-9 /]*?) (?P<v>{NUM})(?: \((?P<lo>{NUM})-(?P<hi>{NUM})\))?(?: (?P<u>\S.*))?$")
AGE = re.compile(rf"^age (?P<v>{NUM}) y$")

def fmt(x):
    """3 significant digits as printed in the texts: |x| < 10 -> 2 decimals, < 100 -> 1 decimal, else 0"""
    a = abs(x); d = 2 if a < 10 else 1 if a < 100 else 0
    return f"{x:.{d}f}"
def ndec(s): return len(s.split(".")[1]) if "." in s else 0
def half_unit(s): return 0.5 * 10.0 ** (-ndec(s))

def parse(t):
    """text -> (values[F], tolerances[F], present[F] bool, absent_vars[39] bool, n_parts, n_parsed)"""
    val = np.full(len(FIELDS), np.nan); tol = np.full(len(FIELDS), np.nan); pres = np.zeros(len(FIELDS), bool)
    seen = np.zeros(len(VARS), bool); n_part = n_ok = 0
    for part in t.split("; "):
        part = part.strip(); n_part += 1
        if part in ("male", "female"):
            val[1] = 1.0 if part == "male" else 0.0; tol[1] = 0.0; pres[1] = True; n_ok += 1; continue
        m = AGE.match(part)
        if m:
            val[0] = float(m.group("v")); tol[0] = 1.0; pres[0] = True; n_ok += 1; continue
        m = PART.match(part)
        if not m or m.group("lab") not in BYLAB: continue
        v = BYLAB[m.group("lab")]; k = VARS.index(v); seen[k] = True; n_ok += 1
        s_m = m.group("v"); s_lo = m.group("lo") or s_m; s_hi = m.group("hi") or s_m
        for st, s in (("mean", s_m), ("min", s_lo), ("max", s_hi)):
            i = FI[f"{v}_{st}"]; val[i] = float(s); tol[i] = half_unit(s); pres[i] = True
    return val, tol, pres, ~seen, n_part, n_ok

def render(row):
    """feature row (Series/dict with FIELDS) -> text in the format of llm_cases_24h.jsonl"""
    parts = [f"age {row['age']:.0f} y", "male" if row["male"] == 1 else "female"]
    for v in VARS:
        mu = row.get(f"{v}_mean", np.nan)
        if mu is None or not np.isfinite(mu): continue
        lab, unit = LAB[v]; lo, hi = fmt(row[f"{v}_min"]), fmt(row[f"{v}_max"])
        s = f"{lab} {fmt(mu)}" + (f" ({lo}-{hi})" if lo != hi else "") + (f" {unit}" if unit else "")
        parts.append(s)
    return "; ".join(parts)

def h(t): return hashlib.sha1(t.strip().encode("utf-8")).hexdigest()

# ---------------------------------------------------------------- suppression helpers
def S(k):
    k = int(k); return "<11" if 1 <= k < SMALL else k
def CS(k, n):
    """count and share with small-cell and complementary suppression"""
    k, n = int(k), int(n)
    if n == 0: return dict(n=0, of=0, share=None)
    if 1 <= k < SMALL: return dict(n="<11", of=n, share=f"<{SMALL / n:.4f}")
    if 1 <= n - k < SMALL: return dict(n=f">{n - SMALL}", of=n, share=f">{(n - SMALL) / n:.4f}")
    return dict(n=k, of=n, share=round(k / n, 4))
def VC(s, n=None):
    """value counts of a categorical Series, suppressed"""
    n = len(s) if n is None else n
    return {str(k): CS(v, n) for k, v in s.value_counts(dropna=False).items()}
def qd(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if not len(x): return None
    return dict(n=S(len(x)), median=float(np.median(x)), q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75)))

# ---------------------------------------------------------------- data
_CO, _X, _OF = {}, {}, {}
def cohort(db):
    if db not in _CO: _CO[db] = pd.read_parquet(J / "data" / f"cohort_cr_{db}.parquet")
    return _CO[db]
def feat(db):
    """feature matrix (FIELDS) aligned to cohort(db).stay_id"""
    if db in _X: return _X[db]
    co = cohort(db); X = pd.read_parquet(J / "feat" / f"{db}_{W}h_agg.parquet")
    if "stay_id" in X.columns: X = X.set_index("stay_id")
    if X.index.isin(co.stay_id.values).mean() > 0.99: X = X.reindex(co.stay_id.values)
    else:
        say(f"WARNING: {db} feature index is not stay_id -> aligned by row position (as step 12)"); X.index = co.stay_id.values
    for c in ("age", "male"):
        if c not in X.columns: X[c] = co.set_index("stay_id")[c].reindex(X.index).values
    M = X.reindex(columns=FIELDS).astype(float)
    _X[db] = M; return M
def overlap_free(db):
    """A1 of step 9: MIMIC-III CareVue stays (2001-2008); MIMIC-IV stays with estimated real admission year >= 2013"""
    if db in _OF: return _OF[db]
    co = cohort(db).copy()
    if db == "mimiciii":
        s = co.dbsource.astype(str).str.lower().eq("carevue")
    else:
        f = M4 / "hosp" / "patients.csv.gz"
        if not f.exists():
            say("WARNING: missing", f, "-> overlap period of MIMIC-IV not available"); _OF[db] = None; return None
        pa = pd.read_csv(f, usecols=["subject_id", "anchor_year"])
        co = co.merge(pa, on="subject_id", how="left")
        start = pd.to_numeric(co.anchor_year_group.astype(str).str[:4], errors="coerce")
        s = (start + (pd.to_datetime(co.intime).dt.year - co.anchor_year)) >= 2013
    _OF[db] = pd.Series(np.asarray(s, dtype=bool), index=co.stay_id.values); return _OF[db]
def attrs(db):
    co = cohort(db).set_index("stay_id")
    a = pd.DataFrame(index=co.index)
    a["partition"] = co.partition.astype(str); a["survivor"] = co.hosp_survivor.astype(int)
    a["at_risk"] = (co.icu_los_days * 24 > W).astype(int); a["prolonged"] = (co.icu_los_days > 7).astype(int)
    a["state7"] = co.state7.astype(int); a["subject_id"] = co.subject_id.values
    of = overlap_free(db); a["overlap_period"] = (~of.reindex(a.index).fillna(False).astype(bool)).astype(int) if of is not None else np.nan
    a["in_old_cohort"] = co["in_old_cohort"].astype(int) if "in_old_cohort" in co.columns else np.nan
    return a

# ---------------------------------------------------------------- matching
class Pool:
    """all stays of one release with age/sex blocks and a heart-rate index for the fallback search"""
    def __init__(self, db):
        self.db = db; X = feat(db); self.ids = X.index.values; self.P = X.values
        age = self.P[:, 0]; male = self.P[:, 1]
        key = np.where(np.isfinite(age), np.floor(age), -999).astype(int) * 2 + np.nan_to_num(male, nan=0).astype(int)
        o = np.argsort(key, kind="mergesort"); ks = key[o]; u, st = np.unique(ks, return_index=True)
        en = np.r_[st[1:], len(ks)]; self.blocks = {int(k): o[a:b] for k, a, b in zip(u, st, en)}
        hr = self.P[:, FI["heart_rate_mean"]]; self.hr_o = np.argsort(np.where(np.isfinite(hr), hr, np.inf)); self.hr_s = hr[self.hr_o]
    def cand_age(self, age, male):
        out = [self.blocks.get((a) * 2 + int(male)) for a in range(int(np.floor(age)) - 2, int(np.floor(age)) + 2)]
        c = np.concatenate([x for x in out if x is not None]) if any(x is not None for x in out) else np.array([], int)
        return c[np.abs(self.P[c, 0] - age) <= 1.0 + 1e-9]
    def cand_hr(self, v, tol):
        a, b = np.searchsorted(self.hr_s, [v - tol - 1e-9, v + tol + 1e-9]); return self.hr_o[a:b]
    def match(self, val, tol, pres, absent):
        """returns n_loose, n_strict, best_frac, matched stay (unique strict, else unique loose), via ('age'|'hr'|'-')"""
        teff = tol * 1.0001 + 1e-9 * np.abs(val)
        def test(c, fields):
            if not len(c): return np.zeros(0, bool), np.zeros(0, bool), np.nan
            D = self.P[np.ix_(c, fields)]
            ok = np.abs(D - val[fields]) <= teff[fields]          # NaN -> False
            frac = ok.mean(1); loose = ok.all(1)
            am = MEAN_IDX[absent]
            strict = loose & (np.isnan(self.P[np.ix_(c, am)]).all(1) if len(am) else True)
            return loose, strict, float(frac.max())
        fields = np.where(pres)[0]
        c = self.cand_age(val[0], val[1]) if pres[0] and pres[1] else np.array([], int)
        loose, strict, best = test(c, fields); via = "age"
        if not loose.any() and pres[FI["heart_rate_mean"]]:
            c2 = self.cand_hr(val[FI["heart_rate_mean"]], teff[FI["heart_rate_mean"]])
            f2 = fields[fields != 0]                              # drop the age criterion (age coding may differ)
            l2, s2, b2 = test(c2, f2)
            if l2.any(): c, loose, strict, via = c2, l2, s2, "hr_no_age"
            best = np.nanmax([best, b2]) if np.isfinite(b2) else best
        nl, ns = int(loose.sum()), int(strict.sum())
        m = c[strict][0] if ns == 1 else (c[loose][0] if nl == 1 else -1)
        return nl, ns, best, (int(self.ids[m]) if m >= 0 else -1), (via if nl else "-")

def match_texts(texts, db, tag):
    """match unique texts against all stays of release db; cached (stay-level cache on this PC only)"""
    f = CACHE / f"match_{tag}_{db}.parquet"
    if f.exists() and not ARGS.force:
        df = pd.read_parquet(f)
        if set(df.index) >= set(texts): say(f"  match {tag} vs {db}: cached ({len(df)})"); return df.loc[list(texts)]
    pool = Pool(db); rows = []; t = time.time(); n = len(texts)
    for i, (hk, txt) in enumerate(texts.items()):
        val, tol, pres, absent, _, _ = parse(txt)
        nl, ns, best, sid, via = pool.match(val, tol, pres, absent)
        rows.append(dict(key=hk, n_loose=nl, n_strict=ns, best_frac=best, stay=sid, via=via))
        if (i + 1) % 1000 == 0 or i + 1 == n:
            el = time.time() - t; say(f"  match {tag} vs {db}: {i + 1}/{n}  ({el:.0f}s, ETA {el / (i + 1) * (n - i - 1):.0f}s)")
    df = pd.DataFrame(rows).set_index("key"); df.to_parquet(f); return df

# ---------------------------------------------------------------- distances
SPACES = {"full": FIELDS, "mean_only": [f"{v}_mean" for v in VARS], "mean_age_sex": ["age", "male"] + [f"{v}_mean" for v in VARS]}
class Space:
    """median imputation + standardisation fitted on source train survivors at risk (as R5 of step 12)"""
    def __init__(self, Mfit, cols):
        idx = [FI[c] for c in cols]; A = Mfit[:, idx]
        ok = np.isfinite(A).any(0); self.idx = np.array(idx)[ok]; A = A[:, ok]
        self.med = np.nanmedian(A, 0); A = np.where(np.isnan(A), self.med, A)
        self.mu = A.mean(0); sd = A.std(0); self.sd = np.where(sd > 0, sd, 1.0)
    def __call__(self, M):
        A = np.atleast_2d(M)[:, self.idx]; A = np.where(np.isnan(A), self.med, A); return (A - self.mu) / self.sd
def dist(zc, Z): return np.sqrt(((Z - zc) ** 2).sum(-1))

# ================================================================ parts
def part_cases(cases, res):
    out = {}
    for tag, (src, tgt, lab) in DIR.items():
        cs = [c for c in cases if c["case_id"].startswith(tag)]
        if not cs: continue
        ids = np.array([int(c["case_id"].split("_")[1]) for c in cs]); n = len(ids)
        A = attrs(tgt); found = np.isin(ids, A.index.values); a = A.reindex(ids)
        pop_all = A[(A.at_risk == 1) & (A.survivor == 1)]
        d = dict(n=n, found_in_new_cohort=CS(found.sum(), n), hospital_survivors=CS((a.survivor == 1).sum(), n),
                 at_risk_24h=CS((a.at_risk == 1).sum(), n), prolonged=CS((a.prolonged == 1).sum(), n),
                 prolonged_state7=CS((a.state7 == 2).sum(), n), partition_new_cohort=VC(a.partition.fillna("not_found")),
                 overlap_period=CS(np.nansum(a.overlap_period == 1), n) if a.overlap_period.notna().any() else "not available",
                 in_old_cohort=CS(np.nansum(a.in_old_cohort == 1), n) if a.in_old_cohort.notna().any() else "column absent",
                 duplicate_case_ids=S(n - len(set(ids))))
        # stratification check: observed prolonged count vs candidate populations of the target release
        from scipy.stats import binomtest
        k = int((a.prolonged == 1).sum()); strat = {}
        for pn, sel in {"survivors_at_risk_all_partitions": (A.at_risk == 1) & (A.survivor == 1),
                        "survivors_at_risk_test": (A.at_risk == 1) & (A.survivor == 1) & (A.partition == "test"),
                        "survivors_at_risk_train": (A.at_risk == 1) & (A.survivor == 1) & (A.partition == "train"),
                        "survivors_at_risk_old_cohort": (A.at_risk == 1) & (A.survivor == 1) & (A.in_old_cohort == 1),
                        "all_at_risk": (A.at_risk == 1)}.items():
            P = A[sel]
            if not len(P): continue
            p = float(P.prolonged.mean())
            strat[pn] = dict(population_n=len(P), prevalence=round(p, 4), expected_count_stratified=round(n * p, 1),
                             observed_count=S(k), abs_diff_from_stratified=round(abs(k - n * p), 1),
                             consistent_with_stratified_draw=bool(abs(k - n * p) <= 1.0),
                             binomial_p_simple_random=float(binomtest(k, n, p).pvalue),
                             sample_share_of_population=round(np.isin(ids, P.index.values).mean(), 4))
        d["stratification"] = strat
        d["age_mean_sample"] = float(cohort(tgt).set_index("stay_id").age.reindex(ids).mean())
        d["age_mean_survivors_at_risk"] = float(cohort(tgt).set_index("stay_id").age.reindex(pop_all.index).mean())
        d["male_share_sample"] = float(cohort(tgt).set_index("stay_id").male.reindex(ids).mean())
        d["male_share_survivors_at_risk"] = float(cohort(tgt).set_index("stay_id").male.reindex(pop_all.index).mean())
        # source_prevalence field vs prevalences of candidate SOURCE populations
        As = attrs(src); spf = sorted({c["source_prevalence"] for c in cs})
        cand = {"survivors_at_risk_train": (As.at_risk == 1) & (As.survivor == 1) & (As.partition == "train"),
                "survivors_at_risk_all": (As.at_risk == 1) & (As.survivor == 1),
                "survivors_at_risk_train_old_cohort": (As.at_risk == 1) & (As.survivor == 1) & (As.partition == "train") & (As.in_old_cohort == 1),
                "survivors_at_risk_old_cohort": (As.at_risk == 1) & (As.survivor == 1) & (As.in_old_cohort == 1),
                "all_at_risk_train_state7": None}
        sp = {}
        for cn, sel in cand.items():
            if sel is None:
                P = As[(As.at_risk == 1) & (As.partition == "train")]; p = float((P.state7 == 2).mean())
            else:
                P = As[sel]; p = float(P.prolonged.mean()) if len(P) else np.nan
            if len(P): sp[cn] = dict(n=len(P), prevalence=round(p, 4), equals_field_to_3dp=bool(len(spf) == 1 and round(p, 3) == spf[0]))
        d["source_prevalence_field"] = spf; d["source_prevalence_candidates"] = sp
        out[lab] = d
        say(f"A {lab}: n={n} found {found.sum()} survivors {(a.survivor == 1).mean():.3f} prolonged {k} "
            f"partitions {a.partition.value_counts().to_dict()}")
    res["A_cases"] = out

def part_calib(cases, res):
    out = {}
    for tag, (src, tgt, lab) in DIR.items():
        cs = [c for c in cases if c["case_id"].startswith(tag)]
        if not cs: continue
        X = feat(tgt); ids = [int(c["case_id"].split("_")[1]) for c in cs]
        n_fields_ok, n_fields, all_ok, str_eq, str_eq_noage, age_d = [], [], 0, 0, 0, []
        miss_agree = 0
        for c, sid in zip(cs, ids):
            if sid not in X.index: continue
            row = X.loc[sid].values; val, tol, pres, absent, _, _ = parse(c["case_text"])
            f = np.where(pres)[0]; f = f[f != 0]
            ok = np.abs(row[f] - val[f]) <= tol[f] * 1.0001 + 1e-9 * np.abs(val[f])
            n_fields_ok.append(ok.sum()); n_fields.append(len(f)); all_ok += bool(ok.all())
            age_d.append(val[0] - row[0])
            miss_agree += bool(np.isnan(row[MEAN_IDX[absent]]).all()) if absent.any() else 1
            r = render(pd.Series(row, index=FIELDS)); str_eq += r == c["case_text"].strip()
            str_eq_noage += r.split("; ", 1)[1] == c["case_text"].strip().split("; ", 1)[1]
        n = len(n_fields)
        ad = np.array(age_d, float)
        out[lab] = dict(n=n, field_agreement_share=round(float(np.sum(n_fields_ok) / max(np.sum(n_fields), 1)), 4),
                        cases_all_printed_values_agree=CS(all_ok, n), cases_missingness_pattern_agrees=CS(miss_agree, n),
                        text_rerendered_identically=CS(str_eq, n), text_rerendered_identically_except_age=CS(str_eq_noage, n),
                        age_text_minus_feature=dict(median=float(np.nanmedian(ad)) if n else None,
                                                    share_abs_le_0_5=round(float(np.nanmean(np.abs(ad) <= 0.5)), 4) if n else None,
                                                    share_abs_le_1=round(float(np.nanmean(np.abs(ad) <= 1)), 4) if n else None))
        say(f"B {lab}: field agreement {out[lab]['field_agreement_share']}, all values agree {all_ok}/{n}, re-rendered identically {str_eq}/{n}")
    res["B_calibration"] = out

def part_match(cases, res, M):
    """M is filled with per-text match tables (kept in memory for parts D/E; cached on disk)"""
    out = {}
    for tag, (src, tgt, lab) in DIR.items():
        cs = [c for c in cases if c["case_id"].startswith(tag)]
        if not cs: continue
        ex_txt = {h(e["text"]): e["text"] for c in cs for e in c["examples"]}
        case_txt = {h(c["case_text"]): c["case_text"] for c in cs}
        say(f"C {lab}: {len(ex_txt)} distinct example texts, {len(case_txt)} distinct case texts")
        ms = match_texts(ex_txt, src, f"{tag}_ex"); mt = match_texts(ex_txt, tgt, f"{tag}_ex")
        cms = match_texts(case_txt, src, f"{tag}_case"); cmt = match_texts(case_txt, tgt, f"{tag}_case")
        M[tag] = dict(ex_src=ms, ex_tgt=mt, case_src=cms, case_tgt=cmt)
        As, At = attrs(src), attrs(tgt)
        # example slots
        slots = pd.DataFrame([dict(case=c["case_id"], case_stay=int(c["case_id"].split("_")[1]), pos=i, key=h(e["text"]),
                                   label=int(e["prolonged"]), ident=e["text"].strip() == c["case_text"].strip())
                              for c in cs for i, e in enumerate(c["examples"])])
        ns = len(slots); nu = len(ex_txt)
        def summ(m, A, n_units):
            u = m.stay >= 0; d = dict(unique_match=CS(u.sum(), n_units), any_loose_match=CS((m.n_loose >= 1).sum(), n_units),
                                     multiple_loose_matches=CS((m.n_loose > 1).sum(), n_units), no_match=CS((m.n_loose == 0).sum(), n_units),
                                     unique_strict_match=CS(((m.n_strict == 1)).sum(), n_units),
                                     matched_without_age_criterion=CS((m.via == "hr_no_age").sum(), n_units),
                                     best_candidate_field_agreement_if_unmatched=qd(m.best_frac[m.n_loose == 0]))
            return d
        d = dict(n_cases=len(cs), n_example_slots=ns, n_distinct_example_texts=nu)
        bal = slots.groupby("case").label.sum()
        d["class_balance_prolonged_per_case"] = {str(k): S(v) for k, v in bal.value_counts().sort_index().items()}
        d["examples_per_case"] = {str(k): S(v) for k, v in slots.groupby("case").size().value_counts().items()}
        reuse = slots.groupby("key").case.nunique()
        d["reuse"] = dict(distinct_texts=nu, texts_used_in_more_than_one_case=CS((reuse > 1).sum(), nu),
                          slots_with_text_reused=CS(slots.key.map(reuse).gt(1).sum(), ns), max_cases_per_text=S(reuse.max()),
                          within_case_duplicate_texts=S(ns - slots.groupby("case").key.nunique().sum()))
        d["match_vs_source_release_distinct_texts"] = summ(ms, As, nu)
        d["match_vs_target_release_distinct_texts"] = summ(mt, At, nu)
        # provenance of uniquely matched examples (per slot)
        sl = slots.join(ms[["stay"]].rename(columns={"stay": "src_stay"}), on="key").join(mt[["stay"]].rename(columns={"stay": "tgt_stay"}), on="key")
        m1 = sl[sl.src_stay >= 0]; a = As.reindex(m1.src_stay.values)
        nm = len(m1)
        d["source_matched_slots"] = dict(n=CS(nm, ns), partition=VC(a.partition.fillna("?"), nm),
                                         hospital_survivors=CS((a.survivor == 1).sum(), nm), at_risk_24h=CS((a.at_risk == 1).sum(), nm),
                                         label_agrees_with_cohort_los_gt_7d=CS((a.prolonged.values == m1.label.values).sum(), nm),
                                         overlap_period=CS(np.nansum(a.overlap_period == 1), nm) if a.overlap_period.notna().any() else "not available",
                                         in_old_cohort=CS(np.nansum(a.in_old_cohort == 1), nm) if a.in_old_cohort.notna().any() else "column absent",
                                         train_survivor_at_risk=CS(((a.partition == "train") & (a.survivor == 1) & (a.at_risk == 1)).sum(), nm))
        m2 = sl[sl.tgt_stay >= 0]; at = At.reindex(m2.tgt_stay.values); cst = At.reindex(m2.case_stay.values)
        d["target_matched_slots"] = dict(n=CS(len(m2), ns), example_is_the_case_stay=CS((m2.tgt_stay.values == m2.case_stay.values).sum(), max(len(m2), 1)),
                                         same_subject_as_case=CS((at.subject_id.values == cst.subject_id.values).sum(), max(len(m2), 1)),
                                         also_matched_in_source=CS((m2.src_stay >= 0).sum(), max(len(m2), 1)))
        d["identical_text_case_and_example"] = dict(slots=CS(slots.ident.sum(), ns), cases=CS(slots.groupby("case").ident.any().sum(), len(cs)))
        # case texts: own stay recovered in the target release? case text also present in the source release?
        cid = {h(c["case_text"]): int(c["case_id"].split("_")[1]) for c in cs}
        own = sum(cmt.loc[k, "stay"] == v for k, v in cid.items())
        d["case_text_matches"] = dict(target_unique_match_is_own_stay=CS(own, len(cs)), target_any_match=CS((cmt.n_loose >= 1).sum(), len(cmt)),
                                      source_release_match=CS((cms.n_loose >= 1).sum(), len(cms)),
                                      note="a case text matching a SOURCE-release stay indicates the same patient/stay present in both releases (overlap period)")
        out[lab] = d
        say(f"C {lab}: source unique match {d['match_vs_source_release_distinct_texts']['unique_match']}, "
            f"target unique match {d['match_vs_target_release_distinct_texts']['unique_match']}")
        res.setdefault("_slots", {})[tag] = sl
    res["C_matching"] = out

def part_ranks(cases, res):
    out, order = {}, {}
    for tag, (src, tgt, lab) in DIR.items():
        cs = [c for c in cases if c["case_id"].startswith(tag)]
        if not cs or tag not in res.get("_slots", {}): continue
        sl = res["_slots"][tag]; As = attrs(src); Xs = feat(src); Xt = feat(tgt)
        fit = ((As.partition == "train") & (As.survivor == 1) & (As.at_risk == 1)).values
        poolm = ((As.survivor == 1) & (As.at_risk == 1)).values
        pools = {"train": fit[poolm], "all_partitions": np.ones(poolm.sum(), bool)}
        P = Xs.values[poolm]; ycls = As.prolonged.values[poolm]; pid = Xs.index.values[poolm]
        rowpos = pd.Series(np.arange(len(Xs)), index=Xs.index)
        parsed_case = {c["case_id"]: parse(c["case_text"])[0] for c in cases if c["case_id"].startswith(tag)}
        parsed_ex = {k: parse(t)[0] for k, t in {h(e["text"]): e["text"] for c in cs for e in c["examples"]}.items()}
        CM = {(pn, l_): pm & (ycls == l_) for pn, pm in pools.items() for l_ in (0, 1)}
        CN = {k: int(v.sum()) for k, v in CM.items()}
        rows = []; t = time.time()
        for sp_name, cols in SPACES.items():
            Z = Space(Xs.values[fit], cols); Zp = Z(P)
            Zex_text = {k: Z(v)[0] for k, v in parsed_ex.items()}
            for cv in ("text", "featurefile"):
                rk = {(pn, ev): [] for pn in pools for ev in ("matched", "text")}; setq = {pn: [0, 0] for pn in pools}
                mono = dict(within_class=0, overall=0, n=0); pos_rank = {i: [] for i in range(10)}; rho = []
                for cid_, g in sl.groupby("case", sort=False):
                    sid = int(cid_.split("_")[1])
                    if cv == "text": zc = Z(parsed_case[cid_])[0]
                    else:
                        if sid not in Xt.index: continue
                        zc = Z(Xt.loc[sid].values)[0]
                    dp = dist(zc, Zp)
                    g = g.sort_values("pos")
                    dtext = np.array([dist(zc, Zex_text[k]) for k in g.key])
                    dmat = np.array([dist(zc, Z(Xs.values[rowpos[s]])[0]) if s >= 0 else np.nan for s in g.src_stay])
                    for pn in pools:
                        allr = {}
                        for ev, dv in (("matched", dmat), ("text", dtext)):
                            r = []
                            for lab_, dd in zip(g.label.values, dv):
                                if not np.isfinite(dd): r.append(np.nan); continue
                                m = CM[(pn, int(lab_))]; N = CN[(pn, int(lab_))]
                                rank = 1 + int((dp[m] < dd - 1e-9).sum()); r.append(rank)
                                rk[(pn, ev)].append((rank, N, int(lab_)))
                            allr[ev] = np.array(r, float)
                        # exact 5-nearest-per-class set test (matched examples, all 10 matched)
                        rm = allr["matched"]
                        if np.isfinite(rm).all():
                            setq[pn][1] += 1
                            okset = all(sorted(rm[g.label.values == l_]) == list(range(1, int((g.label.values == l_).sum()) + 1)) for l_ in (0, 1))
                            setq[pn][0] += okset
                    # order (examples' text-based distances; pool-independent)
                    mono["n"] += 1
                    wc = all(np.all(np.diff(dtext[g.label.values == l_]) >= -1e-9) for l_ in (0, 1))
                    mono["within_class"] += wc; mono["overall"] += bool(np.all(np.diff(dtext) >= -1e-9))
                    if len(dtext) > 2:
                        from scipy.stats import spearmanr
                        rho.append(spearmanr(np.arange(len(dtext)), dtext).correlation)
                    for i, (lab_, dd) in enumerate(zip(g.label.values, dtext)):
                        if i < 10:
                            m = CM[("all_partitions", int(lab_))]; pos_rank[i].append(1 + int((dp[m] < dd - 1e-9).sum()))
                for (pn, ev), v in rk.items():
                    if not v: continue
                    V = np.array(v, float)
                    for cl_name, sel in (("both", np.ones(len(V), bool)), ("prolonged", V[:, 2] == 1), ("not_prolonged", V[:, 2] == 0)):
                        if not sel.any(): continue
                        r, N = V[sel, 0], V[sel, 1]; pr = r / N
                        sim = np.random.default_rng(15).integers(1, N.astype(int) + 1, size=(200, len(N)))   # H0: uniform rank 1..N
                        rows.append(dict(direction=lab, space=sp_name, case_vector=cv, pool=pn, example_vector=ev, example_class=cl_name,
                                         n_examples=S(len(r)), pool_class_size_median=float(np.median(N)),
                                         rank_median=float(np.median(r)), rank_q1=float(np.percentile(r, 25)), rank_q3=float(np.percentile(r, 75)),
                                         share_rank_le5=round(float((r <= 5).mean()), 4), share_rank_le10=round(float((r <= 10).mean()), 4),
                                         share_rank_le50=round(float((r <= 50).mean()), 4),
                                         percentile_rank_median=round(float(np.median(pr)), 5), share_top1pct=round(float((pr <= 0.01).mean()), 4),
                                         random_sampling_expected_rank_median=float(np.median(sim, 1).mean()),
                                         random_sampling_expected_percentile_rank_median=0.5,
                                         random_sampling_expected_share_rank_le5=round(float(np.mean(np.minimum(5 / N, 1))), 5),
                                         cases_exact_5_nearest_per_class=(CS(*setq[pn]) if ev == "matched" and cl_name == "both" else None)))
                if cv == "text":
                    order.setdefault(lab, {})[sp_name] = dict(
                        cases=mono["n"], distances_nondecreasing_within_each_class=CS(mono["within_class"], mono["n"]),
                        chance_within_class_if_random_order="(1/5!)^2 = 0.00007 for 5+5 examples",
                        distances_nondecreasing_overall=CS(mono["overall"], mono["n"]),
                        spearman_position_vs_distance=qd(rho),
                        median_rank_by_position={str(i + 1): (float(np.median(v)) if v else None) for i, v in pos_rank.items()})
                say(f"D {lab} space={sp_name} case={cv}: done ({time.time() - t:.0f}s)")
        out[lab] = rows
        pat = sl.sort_values("pos").groupby("case").label.apply(lambda s: "".join(map(str, s)))
        order.setdefault(lab, {})["class_pattern_of_listed_examples(1=prolonged)"] = {k: S(v) for k, v in pat.value_counts().head(10).items()}
        order[lab]["n_distinct_class_patterns"] = int(pat.nunique())
    res["D_ranks"] = [r for v in out.values() for r in v]
    res["E_order"] = order

def part_old(res):
    """what exists of the old (v1 / published v2) pipeline on this PC; names only, nothing is imported"""
    d = {}
    for f in ("academic_full_evaluation.py", "src/academic_full_evaluation.py", "run_ollama_llm_benchmark.py", "src/run_ollama_llm_benchmark.py"):
        d[f] = (ROOT / f).exists()
    ob = ROOT / "_claude_bundle" / "v2"; d["_claude_bundle/v2_exists"] = ob.exists()
    if ob.exists():
        d["_claude_bundle/v2_top_level"] = sorted(p.name for p in ob.iterdir())[:50]
        for db in ("mimiciii", "mimiciv"):
            f = ob / f"cohort_{db}.parquet"
            if f.exists():
                try:
                    import pyarrow.parquet as pq
                    d[f"old_cohort_{db}_columns"] = pq.ParquetFile(f).schema.names
                except Exception as e: d[f"old_cohort_{db}_columns"] = f"unreadable: {e}"
    d["note"] = ("The v1 builder (run_ollama_llm_benchmark.build_sample: train_test_split(test_size=ev.TEST_SIZE, random_state="
                 "ev.RANDOM_STATE, stratify=y) then StratifiedShuffleSplit(test_size=500, random_state=42) on the old survivor "
                 "dataset) needs academic_full_evaluation.load_dataset; it is not re-run here.")
    res["F_old_pipeline_files"] = d

# ---------------------------------------------------------------- summary text
def fv(x):
    """numeric value of a (possibly suppressed) share: '>0.97' -> 0.97, '<0.02' -> 0.0 (conservative for '>=' tests)"""
    if x is None: return 0.0
    if isinstance(x, str):
        try: return float(x[1:]) if x[0] == ">" else 0.0
        except ValueError: return 0.0
    return float(x)
def g(d, *ks, default=None):
    for k in ks:
        if not isinstance(d, dict) or k not in d: return default
        d = d[k]
    return d
def summary(res):
    L = ["LLM SAMPLE AUDIT (step 15) - plain-language summary", "=" * 60,
         "Aggregate results only; counts of 1-10 are shown as <11. No LLM was run. The program that built",
         "llm_v2/llm_cases_24h.jsonl is lost; everything below is inferred from the file and the study cohorts.", ""]
    est, notest = [], []
    for lab in ("III->IV", "IV->III"):
        a = g(res, "A_cases", lab); b = g(res, "B_calibration", lab); c = g(res, "C_matching", lab)
        if not a: continue
        L += [f"--- {lab} ---", f"Cases: n={a['n']}; found in new cohort {a['found_in_new_cohort']}; hospital survivors {a['hospital_survivors']};",
              f"  at risk at 24 h {a['at_risk_24h']}; prolonged (>7 d) {a['prolonged']}; overlap period {a['overlap_period']};",
              f"  partitions of the new cohort: " + ", ".join(f"{k} {v['share']}" for k, v in a["partition_new_cohort"].items()),
              f"  source_prevalence field {a['source_prevalence_field']}; matching source populations: " +
              (", ".join(k for k, v in a["source_prevalence_candidates"].items() if v["equals_field_to_3dp"]) or "none to 3 decimals")]
        st = a.get("stratification", {})
        for pn, v in st.items():
            L.append(f"  vs {pn}: prevalence {v['prevalence']}, expected (stratified) {v['expected_count_stratified']}, |diff| "
                     f"{v['abs_diff_from_stratified']}, consistent with stratified draw: {v['consistent_with_stratified_draw']}")
        if fv(a["hospital_survivors"]["share"]) == 1.0:
            est.append(f"{lab}: all {a['n']} cases are hospital survivors at risk at 24 h in the target release" if fv(a["at_risk_24h"]["share"]) == 1.0
                       else f"{lab}: all cases are hospital survivors in the target release (not all at risk at 24 h)")
        else: notest.append(f"{lab}: not all cases are hospital survivors in the new cohort (share {a['hospital_survivors']['share']})")
        if fv(a["found_in_new_cohort"]["share"]) < 1.0: notest.append(f"{lab}: some case stays are not in the new cohort ({a['found_in_new_cohort']})")
        sv = st.get("survivors_at_risk_all_partitions")
        if sv: (est if sv["consistent_with_stratified_draw"] else notest).append(
            f"{lab}: prolonged count {'IS' if sv['consistent_with_stratified_draw'] else 'is NOT'} within +/-1 of a draw stratified on the outcome "
            f"from all survivors at risk (expected {sv['expected_count_stratified']})")
        if b:
            L.append(f"Text vs feature file (target, case's own stay): printed-value agreement {b['field_agreement_share']}; "
                     f"all values agree {b['cases_all_printed_values_agree']['share']}; identical re-rendering {b['text_rerendered_identically']['share']} "
                     f"(ignoring age {b['text_rerendered_identically_except_age']['share']})")
            fa = b["field_agreement_share"]
            if fa >= 0.99 and fv(b["cases_all_printed_values_agree"]["share"]) >= 0.95: est.append(f"{lab}: the case texts were rendered from values that agree with jbi/feat/*_24h_agg.parquet to the printed precision (share {fa})")
            else: notest.append(f"{lab}: the case texts do NOT fully agree with this pipeline's feature file (share of printed values agreeing {fa}); "
                                f"they were probably rendered from an earlier feature extraction, so exact matching is limited")
        if c:
            ms = c["match_vs_source_release_distinct_texts"]; mt = c["match_vs_target_release_distinct_texts"]; sm = c["source_matched_slots"]
            L += [f"Examples: {c['n_example_slots']} slots, {c['n_distinct_example_texts']} distinct texts; prolonged per case {c['class_balance_prolonged_per_case']};",
                  f"  unique match in SOURCE release {ms['unique_match']['share']} (no match {ms['no_match']['share']}, ambiguous {ms['multiple_loose_matches']['share']});",
                  f"  unique match in TARGET release {mt['unique_match']['share']}; identical case/example text: slots {c['identical_text_case_and_example']['slots']['n']}, "
                  f"cases {c['identical_text_case_and_example']['cases']['n']};",
                  f"  matched source examples: partitions " + ", ".join(f"{k} {v['share']}" for k, v in sm["partition"].items()) +
                  f"; survivors {sm['hospital_survivors']['share']}; at risk {sm['at_risk_24h']['share']}; label agrees with LoS>7 d {sm['label_agrees_with_cohort_los_gt_7d']['share']};",
                  f"  overlap period {sm['overlap_period'] if isinstance(sm['overlap_period'], str) else sm['overlap_period']['share']}; "
                  f"reuse: texts used in >1 case {c['reuse']['texts_used_in_more_than_one_case']['share']}, max cases per text {c['reuse']['max_cases_per_text']}",
                  f"  target-release matches that are the case stay itself: {c['target_matched_slots']['example_is_the_case_stay']['n']}; same subject: "
                  f"{c['target_matched_slots']['same_subject_as_case']['n']}; case texts also found in the source release: {c['case_text_matches']['source_release_match']['n']}"]
            us = fv(ms["unique_match"]["share"])
            if us >= 0.95:
                est.append(f"{lab}: share {ms['unique_match']['share']} of distinct example texts identify exactly one stay of the SOURCE release")
                pt = sm["partition"].get("train", {}).get("share")
                if fv(pt) >= 0.99: est.append(f"{lab}: matched examples come from the source TRAIN partition (share {pt})")
                else: L.append(f"  NOTE: matched examples are not all from the source train partition (train share {pt})")
            else:
                notest.append(f"{lab}: only share {ms['unique_match']['share']} of distinct example texts identify a unique source stay; provenance of the rest is not established")
            tu = fv(mt["unique_match"]["share"])
            if tu > 0.01: notest.append(f"{lab}: share {mt['unique_match']['share']} of distinct example texts ALSO/ONLY match a TARGET-release stay - examine (possible leakage or overlap patients)")
        rows = [r for r in res.get("D_ranks", []) if r["direction"] == lab]
        if rows:
            L.append("Similarity ranks of examples among same-class source survivors at risk (rank 1 = nearest):")
            for r in rows:
                if r["example_vector"] == "matched" and r["pool"] == "train" and r["example_class"] == "both":
                    L.append(f"  space={r['space']:12s} case={r['case_vector']:11s}: median rank {r['rank_median']:.0f} (IQR {r['rank_q1']:.0f}-{r['rank_q3']:.0f}) "
                             f"of ~{r['pool_class_size_median']:.0f}; share rank<=5 {r['share_rank_le5']}; exact 5-NN sets {r['cases_exact_5_nearest_per_class']}; "
                             f"median percentile rank {r['percentile_rank_median']} (random sampling: median rank {r['random_sampling_expected_rank_median']:.0f}, "
                             f"percentile 0.5, P(rank<=5) {r['random_sampling_expected_share_rank_le5']})")
            best = max((r for r in rows if r["example_class"] == "both"), key=lambda r: (r["share_rank_le5"], -r["percentile_rank_median"]))
            rnd = best["random_sampling_expected_share_rank_le5"]
            if best["share_rank_le5"] >= 0.9:
                est.append(f"{lab}: examples are (nearly) the 5 nearest same-class source survivors under the '{best['space']}' metric "
                           f"(share rank<=5 {best['share_rank_le5']}, pool={best['pool']}, case={best['case_vector']}, example={best['example_vector']})")
            elif best["percentile_rank_median"] < 0.01:
                est.append(f"{lab}: examples are far closer to the case than random same-class draws (median percentile rank {best['percentile_rank_median']}); "
                           f"this supports similarity-based selection, but none of the tested metrics reproduces the exact 5-nearest sets "
                           f"(best share rank<=5 {best['share_rank_le5']})")
                notest.append(f"{lab}: the exact distance metric / feature set / imputation used by the lost builder is not reproduced")
            else:
                notest.append(f"{lab}: ranks are not concentrated at the top (best share rank<=5 {best['share_rank_le5']} vs {rnd} under random sampling; "
                              f"median percentile rank {best['percentile_rank_median']} vs 0.5); similarity-based selection is not supported by the tested metrics")
            if b and b["field_agreement_share"] < 0.99:
                notest.append(f"{lab}: because the texts do not reproduce the feature file, ranks of text vectors against the feature-file pool mix two "
                              f"extractions and can be biased in either direction; interpret ranks as indicative only")
        o = g(res, "E_order", lab)
        if o:
            L.append(f"Order: class patterns {o.get('class_pattern_of_listed_examples(1=prolonged)')}")
            for sp in SPACES:
                if sp in o: L.append(f"  {sp}: distances non-decreasing within class {o[sp]['distances_nondecreasing_within_each_class']['share']}, "
                                     f"overall {o[sp]['distances_nondecreasing_overall']['share']}")
        L.append("")
    L += ["ESTABLISHED (by these data):"] + [f"  + {x}" for x in est] + ["", "NOT ESTABLISHED / OPEN:"] + [f"  - {x}" for x in notest] + [
        "  - The random seed, the exact sampling call and the exact distance definition of the lost builder cannot be recovered;",
        "    the statements above describe properties of the resulting file, not the code that produced it.",
        "  - Identity of the same patient ACROSS releases (MIMIC-III vs MIMIC-IV) can be detected only through identical texts;",
        "    the counts above are lower bounds for cross-release patient overlap.",
        "  - The old v1 sampling (academic_full_evaluation-based) was not re-run (see F_old_pipeline_files)."]
    return "\n".join(L) + "\n"

# ================================================================ driver
def main():
    global ARGS, ROOT, J, RES, LLM, M4, CACHE
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=None, help="Code folder (default: parent of this script's folder)")
    ap.add_argument("--force", action="store_true", help="recompute cached match results")
    ap.add_argument("--keep-cache", action="store_true", help="keep the stay-level cache after a successful run")
    ARGS = ap.parse_args()
    ROOT = Path(ARGS.root).resolve() if ARGS.root else Path(__file__).resolve().parents[1]
    J = ROOT / "jbi"; RES = J / "res"; LLM = ROOT / "llm_v2"; M4 = ROOT / "mimic-iv-2.2"; CACHE = RES / "llm_sample_audit_cache"
    RES.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    lf = RES / "llm_sample_audit_log.json"; log = json.load(open(lf)) if lf.exists() else {}
    cf = LLM / "llm_cases_24h.jsonl"
    raw = cf.read_bytes(); cases = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
    import scipy
    res = {"meta": dict(script="15_llm_sample_audit.py", started=time.strftime("%Y-%m-%d %H:%M:%S"), cases_file_sha256=hashlib.sha256(raw).hexdigest(),
                        n_cases=len(cases), python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                        landmark_h=W, small_cell_rule="counts 1-10 shown as <11 (complementary suppression for shares)")}
    # parse coverage
    allt = [c["case_text"] for c in cases] + [e["text"] for c in cases for e in c["examples"]]
    pc = [parse(t)[4:] for t in allt]
    res["meta"]["parse_coverage"] = dict(texts=len(allt), parts=int(sum(a for a, b in pc)), parsed=int(sum(b for a, b in pc)),
                                         share=round(sum(b for a, b in pc) / max(sum(a for a, b in pc), 1), 6),
                                         texts_fully_parsed=CS(sum(a == b for a, b in pc), len(allt)))
    rr = [render(pd.Series(parse(t)[0], index=FIELDS)) == t.strip() for t in allt]
    res["meta"]["parse_render_roundtrip_identical"] = CS(sum(rr), len(allt))
    say(f"{len(cases)} cases; parse coverage {res['meta']['parse_coverage']['share']}; round trip {res['meta']['parse_render_roundtrip_identical']}")
    M = {}
    steps = [("A_cases", lambda: part_cases(cases, res)), ("B_calibration", lambda: part_calib(cases, res)),
             ("C_matching", lambda: part_match(cases, res, M)), ("D_ranks", lambda: part_ranks(cases, res)), ("F_old", lambda: part_old(res))]
    ok_all = True
    for name, fn in steps:
        t = time.time(); say(f"===== {name}")
        try:
            fn(); log[name] = dict(status="ok", seconds=round(time.time() - t), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        except Exception as e:
            traceback.print_exc(); ok_all = False
            log[name] = dict(status="error", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:],
                             finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        json.dump(log, open(lf, "w"), indent=1, default=str)
    res.pop("_slots", None)
    res["meta"]["seconds"] = round(time.time() - T0); res["meta"]["parts_status"] = {k: v["status"] for k, v in log.items()}
    json.dump(res, open(RES / "llm_sample_audit.json", "w"), indent=1, default=str)
    try:
        txt = summary(res)
    except Exception as e:
        traceback.print_exc(); txt = f"summary failed: {type(e).__name__}: {e}\n"
    (RES / "llm_sample_audit_summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    if ok_all and not ARGS.keep_cache: shutil.rmtree(CACHE, ignore_errors=True); say("stay-level cache deleted")
    say("ALL DONE ->", RES / "llm_sample_audit.json", RES / "llm_sample_audit_summary.txt", "; log:", lf)

if __name__ == "__main__":
    main()
