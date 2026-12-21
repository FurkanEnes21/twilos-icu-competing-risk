"""JBI revision, step 10 (audit A2): are the events of the old (v2, survivors) extraction identical to what the
current extractor produces? Re-extracts 0-48 h events for a random sample of 1,000 old-cohort stays per database
into jbi/check_extract/ and compares them, per stay and item, with the old files. Aggregate output only.
Run (from Code):  python jbi\\10_extraction_check.py        (~15-30 min: one pass over each events file)
"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.grud.extract import extract_source, source_specs
specs = source_specs(ROOT / "mimic-iii-clinical-database-1.4" / "mimic-iii-clinical-database-1.4", ROOT / "mimic-iv-2.2")
OLD = ROOT / "_claude_bundle" / "v2" / "raw_events"; NEW = ROOT / "jbi" / "check_extract"
COLS = ["stay_id", "itemid", "t_hours", "store_hours", "valuenum"]
res = {}
for db in ["mimiciii", "mimiciv"]:
    co = pd.read_parquet(ROOT / "jbi" / "data" / f"cohort_cr_{db}.parquet")
    sample = co[co.in_old_cohort == 1].sample(1000, random_state=11)
    for src in ["lab", "chart"]:
        extract_source(specs[(db, src)], sample, NEW / f"{db}_{src}", max_hours=48, block_mb=128, log=lambda *a: None)
        def read(d):
            fs = sorted(glob.glob(str(d / "*.parquet")))
            x = pd.concat([pd.read_parquet(f, columns=COLS) for f in fs], ignore_index=True)
            return x[x.stay_id.isin(sample.stay_id)]
        a, b = read(OLD / f"{db}_{src}"), read(NEW / f"{db}_{src}")
        key = ["stay_id", "itemid"]
        ga = a.groupby(key).agg(n=("valuenum", "size"), s=("valuenum", "sum"), t=("t_hours", "sum"))
        gb = b.groupby(key).agg(n=("valuenum", "size"), s=("valuenum", "sum"), t=("t_hours", "sum"))
        j = ga.join(gb, how="outer", lsuffix="_old", rsuffix="_new")
        same = (j.n_old == j.n_new) & np.isclose(j.s_old, j.s_new, equal_nan=True) & np.isclose(j.t_old, j.t_new)
        res[f"{db}_{src}"] = dict(rows_old=len(a), rows_new=len(b), stay_item_pairs=len(j), identical_pairs=int(same.sum()),
                                  only_in_old=int(j.n_new.isna().sum()), only_in_new=int(j.n_old.isna().sum()))
        print(db, src, res[f"{db}_{src}"], flush=True)
json.dump(res, open(ROOT / "jbi" / "res" / "extraction_check.json", "w"), indent=1)
print("wrote jbi/res/extraction_check.json")
