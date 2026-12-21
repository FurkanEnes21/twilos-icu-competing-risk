"""JBI revision, step 3: aggregate + hourly features for the competing-risk cohort.
Same rules as the published v2 pipeline: events with 0 <= t < w, t before the end of the ICU stay
(ICU discharge or ICU death), and storetime <= w where recorded.
Events come from the old extraction (survivors) plus jbi/raw_events_new (newly added stays).
Output: jbi/feat/{db}_{w}h_agg.parquet, _miss.parquet, _seq.npz, event_filter_report.csv
Run:  python jbi\\03_build_features_cr.py
"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.grud.variables import VARIABLES
from src.grud.hourly import prepare_events, hourly_tensor, mask_and_delta

RAW_DIRS = [ROOT / "_claude_bundle" / "v2" / "raw_events", ROOT / "jbi" / "raw_events_new"]
OUT = ROOT / "jbi" / "feat"; OUT.mkdir(parents=True, exist_ok=True)
STATS = ["mean", "min", "max", "std", "range"]
rep = []
for db in ["mimiciii", "mimiciv"]:
    co = pd.read_parquet(ROOT / "jbi" / "data" / f"cohort_cr_{db}.parquet")
    co["los_h"] = co.icu_los_days * 24
    parts = []
    for rd in RAW_DIRS:
        for src in ["chart", "lab"]:
            for f in sorted(glob.glob(str(rd / f"{db}_{src}" / "*.parquet"))):
                parts.append(pd.read_parquet(f, columns=["stay_id", "itemid", "t_hours", "store_hours", "valuenum"]))
    raw = pd.concat(parts, ignore_index=True); del parts
    raw = raw[raw.stay_id.isin(co.stay_id)].drop_duplicates()
    ev = prepare_events(raw); del raw
    ev = ev.merge(co[["stay_id", "los_h"]], on="stay_id")
    for w in [6, 12, 24, 48]:
        e = ev[(ev.t_hours >= 0) & (ev.t_hours < w)]
        n_t = len(e)
        e = e[e.t_hours < e.los_h]; n_icu = len(e)
        late = e.store_hours.notna() & (e.store_hours > w); e = e[~late.values]
        rep.append(dict(db=db, window_h=w, charted_in_window=n_t, after_icu_end=n_t - n_icu, stored_after_prediction=int(late.sum()), used=len(e)))
        g = e.groupby(["stay_id", "var"])["value"]
        a = g.agg(["mean", "min", "max", "std"]); a["range"] = a["max"] - a["min"]
        a = a.unstack("var")
        a.columns = [f"{VARIABLES[v]}_{s}" for s, v in a.columns]
        cols = [f"{v}_{s}" for v in VARIABLES for s in STATS]
        X = co[["stay_id", "age", "male"]].set_index("stay_id").join(a.reindex(columns=cols))
        X = X.reindex(co.stay_id.values)
        obs = e.groupby(["stay_id", "var"]).size().unstack("var").reindex(index=co.stay_id.values, columns=range(len(VARIABLES)))
        M = obs.notna().astype("int8"); M.columns = [f"{v}_measured" for v in VARIABLES]
        X.to_parquet(OUT / f"{db}_{w}h_agg.parquet"); M.to_parquet(OUT / f"{db}_{w}h_miss.parquet")
        Xh = hourly_tensor(e[["stay_id", "var", "t_hours", "value"]], co.stay_id.values.astype("int64"), w)
        Mh, Dh = mask_and_delta(Xh)
        np.savez_compressed(OUT / f"{db}_{w}h_seq.npz", X=Xh, M=Mh.astype("uint8"), D=Dh)
        print(db, w, X.shape, "obs frac", round(float(Mh.mean()), 3), flush=True)
pd.DataFrame(rep).to_csv(OUT / "event_filter_report.csv", index=False); print(pd.DataFrame(rep))
