"""JBI revision, step 11 (audit A5): documents the 1,000-patient LLM sample (no LLM is run). Aggregate output only.
 - prevalence and age/sex of the sample vs the survivor population at risk at 24 h in each target release
 - share of sample patients from the 2008-2012 overlap period
 - few-shot examples whose text is identical to the case text, and examples from the same patient
Run (from Code):  python jbi\\11_llm_sample_check.py
"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; J = ROOT / "jbi"
M4 = ROOT / "mimic-iv-2.2"
cases = [json.loads(l) for l in open(ROOT / "llm_v2" / "llm_cases_24h.jsonl", encoding="utf-8")]
out = {}
co = {db: pd.read_parquet(J / "data" / f"cohort_cr_{db}.parquet").set_index("stay_id") for db in ("mimiciii", "mimiciv")}
pa = pd.read_csv(M4 / "hosp" / "patients.csv.gz", usecols=["subject_id", "anchor_year"]).set_index("subject_id").anchor_year
for tag, db in (("IIItoIV", "mimiciv"), ("IVtoIII", "mimiciii")):
    cs = [c for c in cases if c["case_id"].startswith(tag)]
    ids = [int(c["case_id"].split("_")[1]) for c in cs]
    c = co[db].loc[ids]
    pop = co[db][(co[db].icu_los_days * 24 > 24) & (co[db].hosp_survivor == 1)]
    if db == "mimiciii":
        overlap = (c.dbsource.astype(str).str.lower() != "carevue").mean()
    else:
        start = pd.to_numeric(c.anchor_year_group.astype(str).str[:4], errors="coerce")
        overlap = ((start + (pd.to_datetime(c.intime).dt.year - c.subject_id.map(pa))) < 2013).mean()
    ident = sum(any(e["text"].strip() == x["case_text"].strip() for e in x["examples"]) for x in cs)
    out[tag] = dict(n=len(cs), prevalence_sample=float((c.state7 == 2).mean()), prevalence_survivor_population=float((pop.state7 == 2).mean()),
                    age_mean_sample=float(c.age.mean()), age_mean_population=float(pop.age.mean()),
                    male_sample=float(c.male.mean()), male_population=float(pop.male.mean()),
                    share_overlap_period=float(overlap), cases_with_identical_example_text=int(ident),
                    population_n=len(pop))
    print(tag, out[tag], flush=True)
json.dump(out, open(J / "res" / "llm_sample_check.json", "w"), indent=1)
print("wrote jbi/res/llm_sample_check.json")
