"""JBI revision, step 6: GRU-D (hourly sequences) under designs D1 (survivor-only) and D2 (all patients at risk).
Uses the project's GRU-D implementation (src/grud). Trained on the source train partition, early stopping and
hyperparameter selection on the source validation partition; no class weighting (calibration matters).
For D1, non-survivors are removed from train/validation but predictions are made for everyone.
Output: jbi/res/pred/{src}_{w}h_{D1|D2}_GRUD.parquet (same format as step 4)
Run (GPU used if available):  python jbi\\06_run_grud.py mimiciii 24
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.grud.train import fit_grud, to_torch, predict_logits, sigmoid

J = ROOT / "jbi"; FEAT = J / "feat"; RES = J / "res" / "pred"; RES.mkdir(parents=True, exist_ok=True)
SRC, W = sys.argv[1], int(sys.argv[2]); TGT = "mimiciv" if SRC == "mimiciii" else "mimiciii"
DESIGNS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["D1", "D2"]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", DEV, flush=True)
CFG = dict(seed=2026, batch_size=256, max_epochs=30, patience=5, weight_decay=1e-4, dropout=0.2, class_weight=None,
           grid=dict(hidden_size=[32, 64], lr=[0.001, 0.003]))

def load(db):
    co = pd.read_parquet(J / "data" / f"cohort_cr_{db}.parquet"); z = np.load(FEAT / f"{db}_{W}h_seq.npz")
    at = (co.icu_los_days * 24 > W).values
    X = z["X"][at]
    return dict(X=X, M=z["M"][at], D=z["D"][at], pad=np.ones(X.shape[:2], dtype="uint8"),
                partition=co.partition.values[at].astype("U8"), y=np.zeros(len(X), dtype="int8")), co[at].reset_index(drop=True)

S, cs = load(SRC); T, ct = load(TGT)
for design in DESIGNS:
    t0 = time.time(); S2 = dict(S)
    if design == "D1":
        S2["y"] = (cs.icu_los_days > 7).astype("int8").values
        part = S["partition"].copy(); part[(cs.hosp_survivor.values == 0)] = "excluded"; S2["partition"] = part
    else:
        S2["y"] = (cs.state7 == 2).astype("int8").values
    model, scaler, meta = fit_grud(S2, CFG, DEV, log=lambda *a: None)
    ps = sigmoid(predict_logits(model, to_torch(S, scaler, DEV), 512))
    pt = sigmoid(predict_logits(model, to_torch(T, scaler, DEV), 512))
    a = pd.DataFrame({"stay_id": cs.stay_id, "partition": cs.partition, "state7": cs.state7, "hosp_survivor": cs.hosp_survivor, "p": ps})
    b = pd.DataFrame({"stay_id": ct.stay_id, "partition": "external", "state7": ct.state7, "hosp_survivor": ct.hosp_survivor, "p": pt})
    pd.concat([a, b]).to_parquet(RES / f"{SRC}_{W}h_{design}_GRUD.parquet", index=False)
    meta = {k: v for k, v in meta.items() if not k.startswith("scaler")}; meta["seconds"] = round(time.time() - t0)
    json.dump(meta, open(J / "res" / f"grud_meta_{SRC}_{W}h_{design}.json", "w"), default=float, indent=1)
    print(SRC, W, design, meta.get("selected"), meta["seconds"], "s", flush=True)
print("DONE", flush=True)
