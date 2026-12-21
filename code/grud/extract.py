"""Resumable extraction of raw, time-stamped chart and lab events for the cohort.

The large MIMIC event files are gzip CSVs (CHARTEVENTS is ~33 GB uncompressed).
They are read in byte blocks; after each block the uncompressed offset and,
when `indexed_gzip` is installed, a seek index are saved. A run can therefore
stop at a time budget (``max_seconds``) and continue where it left off, which
is needed on machines that limit command duration. Without a budget the file
is read in one pass.

Kept per event (nothing else is read):
    stay_id, itemid, t_hours  = (charttime - ICU intime) in hours,
    store_hours = (storetime - ICU intime) in hours (NaN if not recorded),
    valuenum, valueuom
Only events with 0 <= t_hours < max_hours (the longest window) are kept.
Chart events are matched on the ICU stay id; laboratory events on subject_id
(each subject contributes exactly one first ICU stay to the cohort), so labs
drawn during the ICU stay are captured even when hadm_id is missing.
"""
from __future__ import annotations

import gzip
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .variables import CHART_ITEMIDS, LAB_ITEMIDS

try:  # optional: fast seeking into gzip files
    import indexed_gzip as igz
    HAS_IGZ = True
except Exception:  # pragma: no cover
    HAS_IGZ = False


@dataclass
class SourceSpec:
    db: str            # mimiciii | mimiciv
    source: str        # chart | lab
    path: Path
    key_col: str       # column matched against the cohort
    key_kind: str      # stay | subject
    itemid_col: str
    charttime_col: str
    storetime_col: str | None
    value_col: str
    uom_col: str
    error_col: str | None = None


def source_specs(mimic3_dir: Path, mimic4_dir: Path) -> dict[tuple[str, str], SourceSpec]:
    return {
        ("mimiciii", "chart"): SourceSpec("mimiciii", "chart", mimic3_dir / "CHARTEVENTS.csv.gz",
                                          "ICUSTAY_ID", "stay", "ITEMID", "CHARTTIME", "STORETIME",
                                          "VALUENUM", "VALUEUOM", error_col="ERROR"),
        ("mimiciii", "lab"): SourceSpec("mimiciii", "lab", mimic3_dir / "LABEVENTS.csv.gz",
                                        "SUBJECT_ID", "subject", "ITEMID", "CHARTTIME", None,
                                        "VALUENUM", "VALUEUOM"),
        ("mimiciv", "chart"): SourceSpec("mimiciv", "chart", mimic4_dir / "icu" / "chartevents.csv.gz",
                                         "stay_id", "stay", "itemid", "charttime", "storetime",
                                         "valuenum", "valueuom"),
        ("mimiciv", "lab"): SourceSpec("mimiciv", "lab", mimic4_dir / "hosp" / "labevents.csv.gz",
                                       "subject_id", "subject", "itemid", "charttime", "storetime",
                                       "valuenum", "valueuom"),
    }


def _open(path: Path, index_path: Path):
    if HAS_IGZ:
        f = igz.IndexedGzipFile(str(path), spacing=256 * 1024 * 1024, readbuf_size=16 * 1024 * 1024)
        if index_path.exists():
            f.import_index(str(index_path))
        return f
    return gzip.open(path, "rb")


def _read_header(path: Path) -> bytes:
    with gzip.open(path, "rb") as g:
        return g.readline()


def _parse_block(header: bytes, block: bytes, spec: SourceSpec) -> pa.Table:
    cols = [spec.key_col, spec.itemid_col, spec.charttime_col, spec.value_col, spec.uom_col]
    if spec.storetime_col:
        cols.append(spec.storetime_col)
    if spec.error_col:
        cols.append(spec.error_col)
    types = {spec.key_col: pa.float64(), spec.itemid_col: pa.int64(), spec.value_col: pa.float64(),
             spec.charttime_col: pa.string(), spec.uom_col: pa.string()}
    if spec.storetime_col:
        types[spec.storetime_col] = pa.string()
    if spec.error_col:
        types[spec.error_col] = pa.float64()
    return pacsv.read_csv(
        io.BytesIO(header + block),
        read_options=pacsv.ReadOptions(block_size=1 << 26, use_threads=True),
        parse_options=pacsv.ParseOptions(newlines_in_values=True),
        convert_options=pacsv.ConvertOptions(include_columns=cols, column_types=types,
                                             strings_can_be_null=True),
    )


def _filter(tbl: pa.Table, spec: SourceSpec, key_to_stay: dict, stay_intime: pd.Series,
            max_hours: float) -> pd.DataFrame:
    itemids = CHART_ITEMIDS if spec.source == "chart" else LAB_ITEMIDS
    mask = pc.is_in(tbl[spec.itemid_col], value_set=pa.array(itemids, pa.int64()))
    mask = pc.and_(mask, pc.is_valid(tbl[spec.value_col]))
    mask = pc.and_(mask, pc.is_in(tbl[spec.key_col],
                                  value_set=pa.array(list(key_to_stay), pa.float64())))
    if spec.error_col:
        mask = pc.and_(mask, pc.not_equal(pc.fill_null(tbl[spec.error_col], 0.0), 1.0))
    tbl = tbl.filter(mask)
    if tbl.num_rows == 0:
        return pd.DataFrame()
    df = tbl.to_pandas()
    stay = df[spec.key_col].astype("int64").map(key_to_stay)
    intime = stay.map(stay_intime)
    ct = pd.to_datetime(df[spec.charttime_col], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    t = (ct - intime).dt.total_seconds() / 3600.0
    if spec.storetime_col:
        st = pd.to_datetime(df[spec.storetime_col], format="%Y-%m-%d %H:%M:%S", errors="coerce")
        s = (st - intime).dt.total_seconds() / 3600.0
    else:
        s = pd.Series(np.nan, index=df.index)
    out = pd.DataFrame({
        "stay_id": stay.astype("int64"),
        "itemid": df[spec.itemid_col].astype("int32"),
        "t_hours": t.astype("float32"),
        "store_hours": s.astype("float32"),
        "valuenum": df[spec.value_col].astype("float64"),
        "valueuom": df[spec.uom_col].astype("string"),
    })
    keep = (out["t_hours"] >= 0) & (out["t_hours"] < max_hours)
    return out[keep.values].reset_index(drop=True)


def extract_source(spec: SourceSpec, cohort: pd.DataFrame, out_dir: Path, max_hours: float,
                   block_mb: int = 256, max_seconds: float | None = None, log=print) -> dict:
    """Extract one event file. Returns the state dict (done=True when finished)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    index_path = out_dir / "gzip.index"
    state = json.loads(state_path.read_text()) if state_path.exists() else \
        {"offset": 0, "part": 0, "rows_kept": 0, "bytes_total": None, "done": False}
    if state["done"]:
        log(f"[{spec.db}/{spec.source}] already complete ({state['rows_kept']:,} rows)")
        return state

    key_col = "stay_id" if spec.key_kind == "stay" else "subject_id"
    key_to_stay = dict(zip(cohort[key_col].astype("int64"), cohort["stay_id"].astype("int64")))
    stay_intime = pd.Series(pd.to_datetime(cohort["intime"]).values, index=cohort["stay_id"].astype("int64"))

    header = _read_header(spec.path)
    t0 = time.time()
    f = _open(spec.path, index_path)
    if state["offset"] == 0:
        f.seek(len(header))
        state["offset"] = len(header)
    else:
        f.seek(state["offset"])
    block_bytes = block_mb * 1024 * 1024
    carry = b""
    try:
        while True:
            if max_seconds is not None and time.time() - t0 > max_seconds:
                break
            chunk = f.read(block_bytes)
            if not chunk:
                if carry.strip():
                    tbl = _parse_block(header, carry, spec)
                    df = _filter(tbl, spec, key_to_stay, stay_intime, max_hours)
                    _write_part(df, out_dir, state, state["offset"])
                    state["offset"] += len(carry)
                state["done"] = True
                break
            data = carry + chunk
            cut = data.rfind(b"\n") + 1
            tbl = None
            for _ in range(200):  # back off if the cut falls inside a quoted field
                try:
                    tbl = _parse_block(header, data[:cut], spec)
                    break
                except pa.ArrowInvalid:
                    cut = data.rfind(b"\n", 0, cut - 1) + 1
                    if cut <= 0:
                        raise
            df = _filter(tbl, spec, key_to_stay, stay_intime, max_hours)
            _write_part(df, out_dir, state, state["offset"])
            # `data` starts at the first unconsumed byte (state["offset"]);
            # after consuming `cut` bytes the next unconsumed byte is offset+cut.
            state["offset"] += cut
            carry = data[cut:]
            state_path.write_text(json.dumps(state))
            log(f"[{spec.db}/{spec.source}] offset={state['offset']/1e9:.2f} GB "
                f"kept={state['rows_kept']:,} elapsed={time.time()-t0:.0f}s")
    finally:
        if HAS_IGZ:
            try:
                f.export_index(str(index_path))
            except Exception as e:  # pragma: no cover
                log(f"index export failed: {e}")
        f.close()
    state_path.write_text(json.dumps(state))
    return state


def _write_part(df: pd.DataFrame, out_dir: Path, state: dict, start_offset: int) -> None:
    """Part files are named by the byte offset they start at, so a block that
    is re-processed after an interrupted run overwrites its earlier part."""
    if df is None or len(df) == 0:
        return
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False),
                   out_dir / f"part_{start_offset:015d}.parquet")
    state["part"] += 1
    state["rows_kept"] += int(len(df))


def load_events(out_root: Path, db: str) -> pd.DataFrame:
    parts = []
    for src in ("chart", "lab"):
        d = out_root / f"{db}_{src}"
        st = json.loads((d / "state.json").read_text()) if (d / "state.json").exists() else {}
        if not st.get("done"):
            raise RuntimeError(f"Extraction for {db}/{src} is not complete: run scripts/15_extract_events.py")
        for p in sorted(d.glob("part_*.parquet")):
            parts.append(pd.read_parquet(p))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
