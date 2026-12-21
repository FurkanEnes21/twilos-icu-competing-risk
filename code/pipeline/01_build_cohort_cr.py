"""JBI revision, step 1: competing-risk landmark cohort (deaths are NOT excluded).

For every adult's first ICU stay we record how the ICU stay ended:
  end_state = 'discharged'  (left the ICU alive)   or   'icu_death' (died in the ICU)
  end_time  = ICU outtime (for ICU deaths: the earlier of outtime and the recorded death time)
An ICU death is a hospital death whose recorded death time is no later than ICU outtime + DEATH_GRACE_H
(MIMIC often closes the ICU stay shortly before or after the recorded death time).

Outcome at landmark w for the 7-day horizon (three states, all defined at prediction time + horizon):
  state7 = 0: left the ICU alive within 7 days
           1: died in the ICU within 7 days
           2: still in the ICU at 7 days            <- 'prolonged stay' (event of interest)
The old analysis kept only patients alive at HOSPITAL discharge (flag `hosp_survivor`); that flag is kept
so the survivor-only design can be reproduced and compared.

Writes: jbi/data/cohort_cr_{db}.parquet, jbi/data/attrition_cr.json
Run on the machine that holds MIMIC (Windows):  python jbi\\01_build_cohort_cr.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]          # ...\Code
OUT = ROOT / "jbi" / "data"; OUT.mkdir(parents=True, exist_ok=True)
M3 = ROOT / "mimic-iii-clinical-database-1.4" / "mimic-iii-clinical-database-1.4"
M4 = ROOT / "mimic-iv-2.2"
OLD = ROOT / "_claude_bundle" / "v2"                 # previous (survivor-only) cohort, to know which stays need new event extraction
DEATH_GRACE_H = 6.0
HORIZON_D = 7

def finish(df, db, att):
    df = df[df.outtime.notna() & df.intime.notna()].copy()
    df["deathtime"] = pd.to_datetime(df["deathtime"])
    raw_los = (df.outtime - df.intime).dt.total_seconds() / 86400
    df = df[raw_los > 0].copy()
    att.append(("Valid ICU in/out times", len(df)))
    hosp_death = df.deathtime.notna()
    icu_death = hosp_death & (df.deathtime <= df.outtime + pd.Timedelta(hours=DEATH_GRACE_H))
    df["end_state"] = np.where(icu_death, "icu_death", "discharged")
    end = df.outtime.where(~icu_death, df[["outtime", "deathtime"]].min(axis=1))
    df["end_time"] = end.where(end > df.intime, df.outtime)
    df["icu_los_days"] = (df.end_time - df.intime).dt.total_seconds() / 86400
    df["hosp_death"] = hosp_death.astype(int)
    df["hosp_survivor"] = (~hosp_death & ~df["_dead_flag"]).astype(int)
    df["state7"] = np.where(df.icu_los_days > HORIZON_D, 2, np.where(df.end_state == "icu_death", 1, 0))
    att.append(("  of which ICU deaths", int(icu_death.sum())))
    att.append(("  of which died in hospital after ICU discharge", int((hosp_death & ~icu_death).sum())))
    att.append(("  of which alive at hospital discharge (old cohort definition)", int(df.hosp_survivor.sum())))
    att.append(("  hospital death flagged but no death time recorded (treated as discharged)", int((df["_dead_flag"] & ~hosp_death).sum())))
    # sensitivity of the ICU-death definition to the grace window
    for g in (0, 2, 24):
        att.append((f"  ICU deaths with grace {g} h (sensitivity)", int((hosp_death & (df.deathtime <= df.outtime + pd.Timedelta(hours=g))).sum())))
    df = df.sort_values("stay_id").reset_index(drop=True)
    # new partitions (80/10/10), stratified by the three-state 7-day outcome
    y = df.state7.values; idx = np.arange(len(df))
    tr, ho = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
    va, te = train_test_split(ho, test_size=0.5, random_state=20260701, stratify=y[ho])
    part = np.empty(len(df), dtype=object); part[tr] = "train"; part[va] = "val"; part[te] = "test"
    df["partition"] = part
    old = pd.read_parquet(OLD / f"cohort_{db}.parquet", columns=["stay_id"]) if (OLD / f"cohort_{db}.parquet").exists() else pd.DataFrame(columns=["stay_id"])
    df["in_old_cohort"] = df.stay_id.isin(old.stay_id).astype(int)
    df = df.drop(columns=["_dead_flag"])
    df.to_parquet(OUT / f"cohort_cr_{db}.parquet", index=False)
    summ = {f"w{w}h": {"at_risk": int((df.icu_los_days * 24 > w).sum()),
                       "state7": df[df.icu_los_days * 24 > w].state7.value_counts().sort_index().to_dict()} for w in (6, 12, 24, 48)}
    print(db, len(df), "state7:", df.state7.value_counts().sort_index().to_dict(), "new stays needing extraction:", int((df.in_old_cohort == 0).sum()))
    print("  landmark at-risk sets:", json.dumps(summ))
    return att, summ

out = {}
# ---------------- MIMIC-III
ic = pd.read_csv(M3 / "ICUSTAYS.csv.gz", parse_dates=["INTIME", "OUTTIME"])
pa = pd.read_csv(M3 / "PATIENTS.csv.gz")
ad = pd.read_csv(M3 / "ADMISSIONS.csv.gz")
att = [("ICU stays", len(ic))]
df = ic.merge(pa[["SUBJECT_ID", "GENDER", "DOB"]], on="SUBJECT_ID").merge(
    ad[["SUBJECT_ID", "HADM_ID", "ADMITTIME", "DEATHTIME", "HOSPITAL_EXPIRE_FLAG", "DISCHARGE_LOCATION"]], on=["SUBJECT_ID", "HADM_ID"])
df["age"] = df.ADMITTIME.str[:4].astype(int) - df.DOB.str[:4].astype(int); df.loc[df.age > 100, "age"] = 90
df = df[df.age >= 18]; att.append(("Age >= 18", len(df)))
df = df.sort_values(["SUBJECT_ID", "INTIME"]).drop_duplicates("SUBJECT_ID"); att.append(("First ICU stay per patient", len(df)))
df["_dead_flag"] = (df.HOSPITAL_EXPIRE_FLAG.fillna(0) == 1) | df.DISCHARGE_LOCATION.astype(str).str.upper().str.contains("DEAD|EXPIRED")
df = df.rename(columns={"ICUSTAY_ID": "stay_id", "SUBJECT_ID": "subject_id", "HADM_ID": "hadm_id", "INTIME": "intime", "OUTTIME": "outtime",
                        "DBSOURCE": "dbsource", "FIRST_CAREUNIT": "first_careunit", "DEATHTIME": "deathtime"})
# hospital deaths without a recorded death time: use hospital discharge time is not available here -> keep flag only
df["male"] = (df.GENDER == "M").astype(int)
out["mimiciii"] = finish(df[["stay_id", "subject_id", "hadm_id", "intime", "outtime", "age", "male", "dbsource", "first_careunit", "deathtime", "_dead_flag"]].copy(), "mimiciii", att)
# ---------------- MIMIC-IV
ic = pd.read_csv(M4 / "icu" / "icustays.csv.gz", parse_dates=["intime", "outtime"])
pa = pd.read_csv(M4 / "hosp" / "patients.csv.gz")
ad = pd.read_csv(M4 / "hosp" / "admissions.csv.gz", parse_dates=["admittime"])
att = [("ICU stays", len(ic))]
df = ic.merge(pa[["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group"]], on="subject_id").merge(
    ad[["subject_id", "hadm_id", "admittime", "deathtime", "hospital_expire_flag", "discharge_location"]], on=["subject_id", "hadm_id"])
df["age"] = df.anchor_age + (df.admittime.dt.year - df.anchor_year)
df = df[df.age >= 18]; att.append(("Age >= 18", len(df)))
df = df.sort_values(["subject_id", "intime"]).drop_duplicates("subject_id"); att.append(("First ICU stay per patient", len(df)))
df["_dead_flag"] = (df.hospital_expire_flag.fillna(0) == 1) | df.discharge_location.astype(str).str.upper().str.contains("DEAD|EXPIRED|DIED")
df["male"] = (df.gender == "M").astype(int)
out["mimiciv"] = finish(df[["stay_id", "subject_id", "hadm_id", "intime", "outtime", "age", "male", "anchor_year_group", "first_careunit", "deathtime", "_dead_flag"]].copy(), "mimiciv", att)

json.dump({db: {"attrition": a, "landmarks": s} for db, (a, s) in out.items()}, open(OUT / "attrition_cr.json", "w"), indent=1)
print("wrote", OUT)
