"""JBI revision, step 2: extract chart and lab events (0-48 h) for the stays that were NOT in the old
survivor-only cohort (mainly patients who died). Re-uses the project's resumable extractor.
Output: jbi/raw_events_new/{db}_{lab|chart}/*.parquet   (same format as _claude_bundle/v2/raw_events)
Run:  python jbi\\02_extract_new_events.py
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.grud.extract import extract_source, source_specs

specs = source_specs(ROOT / "mimic-iii-clinical-database-1.4" / "mimic-iii-clinical-database-1.4", ROOT / "mimic-iv-2.2")
OUT = ROOT / "jbi" / "raw_events_new"
for db in ["mimiciii", "mimiciv"]:
    co = pd.read_parquet(ROOT / "jbi" / "data" / f"cohort_cr_{db}.parquet")
    new = co[co.in_old_cohort == 0].copy()
    print(db, "new stays:", len(new), flush=True)
    for src in ["lab", "chart"]:
        st = extract_source(specs[(db, src)], new, OUT / f"{db}_{src}", max_hours=48, block_mb=128)
        print(db, src, st, flush=True)
print("ALL DONE", flush=True)
