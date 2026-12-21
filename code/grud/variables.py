"""Variable map, unit harmonisation and plausibility limits for the GRU-D inputs.

Starting point is src/feature_extractor.CLINICAL_MAPS (the variables behind the
existing RF / XGBoost features). Item IDs are kept unless they measure a
different quantity or a non-convertible unit; every exclusion is listed in
EXCLUDED_ITEMIDS with its reason and written to the mapping table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Item-level definition: itemid -> (variable, source unit, conversion)
# conversion is one of: None, "f_to_c", "fio2_to_pct"
# ---------------------------------------------------------------------------
CHART_ITEMS = {
    # heart rate (bpm)
    211: ("heart_rate", "bpm", None), 220045: ("heart_rate", "bpm", None),
    # respiratory rate (breaths/min)
    618: ("respiratory_rate", "insp/min", None), 615: ("respiratory_rate", "insp/min", None),
    220210: ("respiratory_rate", "insp/min", None),
    # oxygen saturation (%)
    646: ("spo2", "%", None), 834: ("spo2", "%", None), 220277: ("spo2", "%", None),
    # blood pressure (mmHg)
    51: ("systolic_bp", "mmHg", None), 442: ("systolic_bp", "mmHg", None),
    455: ("systolic_bp", "mmHg", None), 6701: ("systolic_bp", "mmHg", None),
    220179: ("systolic_bp", "mmHg", None), 220050: ("systolic_bp", "mmHg", None),
    8368: ("diastolic_bp", "mmHg", None), 8440: ("diastolic_bp", "mmHg", None),
    8441: ("diastolic_bp", "mmHg", None), 8555: ("diastolic_bp", "mmHg", None),
    220180: ("diastolic_bp", "mmHg", None), 220051: ("diastolic_bp", "mmHg", None),
    52: ("mean_bp", "mmHg", None), 443: ("mean_bp", "mmHg", None), 456: ("mean_bp", "mmHg", None),
    220052: ("mean_bp", "mmHg", None), 220181: ("mean_bp", "mmHg", None),
    # temperature -> degrees Celsius
    676: ("temperature", "C", None), 677: ("temperature", "C", None),
    223762: ("temperature", "C", None),
    678: ("temperature", "F", "f_to_c"), 679: ("temperature", "F", "f_to_c"),
    223761: ("temperature", "F", "f_to_c"),
    # Glasgow Coma Scale components (points)
    184: ("gcs_eye", "points", None), 220739: ("gcs_eye", "points", None),
    723: ("gcs_verbal", "points", None), 223900: ("gcs_verbal", "points", None),
    454: ("gcs_motor", "points", None), 223901: ("gcs_motor", "points", None),
    # inspired oxygen fraction -> percent
    190: ("fio2", "fraction or %", "fio2_to_pct"), 3420: ("fio2", "%", "fio2_to_pct"),
    223835: ("fio2", "%", "fio2_to_pct"),
    # PEEP (cmH2O)
    505: ("peep", "cmH2O", None), 506: ("peep", "cmH2O", None),
    220339: ("peep", "cmH2O", None), 224700: ("peep", "cmH2O", None),
    # tidal volume (mL)
    681: ("tidal_volume", "mL", None), 682: ("tidal_volume", "mL", None),
    683: ("tidal_volume", "mL", None), 684: ("tidal_volume", "mL", None),
    224685: ("tidal_volume", "mL", None), 224684: ("tidal_volume", "mL", None),
}

LAB_ITEMS = {
    50813: ("lactate", "mmol/L", None),
    50912: ("creatinine", "mg/dL", None),
    51006: ("blood_urea_nitrogen", "mg/dL", None),
    50983: ("sodium", "mEq/L", None), 50824: ("sodium", "mEq/L", None),
    50971: ("potassium", "mEq/L", None), 50822: ("potassium", "mEq/L", None),
    50902: ("chloride", "mEq/L", None), 50806: ("chloride", "mEq/L", None),
    50882: ("bicarbonate", "mEq/L", None), 50803: ("bicarbonate", "mEq/L", None),
    50931: ("glucose", "mg/dL", None), 50809: ("glucose", "mg/dL", None),
    51301: ("wbc", "K/uL", None), 51300: ("wbc", "K/uL", None),
    51222: ("hemoglobin", "g/dL", None), 50811: ("hemoglobin", "g/dL", None),
    51221: ("hematocrit", "%", None), 50810: ("hematocrit", "%", None),
    51265: ("platelets", "K/uL", None),
    51237: ("inr", "ratio", None),
    51274: ("pt", "sec", None),
    51275: ("ptt", "sec", None),
    50885: ("bilirubin", "mg/dL", None),
    50861: ("alt", "IU/L", None),
    50878: ("ast", "IU/L", None),
    50863: ("alp", "IU/L", None),
    50820: ("ph", "units", None),
    50821: ("po2", "mmHg", None),
    50818: ("pco2", "mmHg", None),
    50802: ("base_excess", "mEq/L", None),
    50893: ("calcium", "mg/dL", None),
    50970: ("phosphate", "mg/dL", None),
    50960: ("magnesium", "mg/dL", None),
}

# Item IDs present in src/feature_extractor.CLINICAL_MAPS but NOT used here.
EXCLUDED_ITEMIDS = {
    229862: ("spo2", "Forehead SpO2 Sensor in Place: a device flag, not a saturation value"),
    50808: ("calcium", "Free (ionised) calcium in mmol/L; not convertible to total calcium mg/dL"),
    50831: ("ph", "pH of 'Other Body Fluid', not blood pH"),
    53138: ("lactate", "Labelled '(Albumin)' in MIMIC-IV d_labitems; not lactate"),
    51529: ("glucose", "Estimated actual glucose (MIMIC-III only); kept out to keep definitions identical across releases"),
}

# Plausibility limits in the harmonised unit; values outside are set to missing.
PLAUSIBLE = {
    "heart_rate": (0, 300), "respiratory_rate": (0, 80), "spo2": (0, 100),
    "systolic_bp": (0, 300), "diastolic_bp": (0, 250), "mean_bp": (0, 300),
    "temperature": (25, 45), "gcs_eye": (1, 4), "gcs_verbal": (0, 5), "gcs_motor": (1, 6),
    "fio2": (21, 100), "peep": (0, 50), "tidal_volume": (0, 3000),
    "lactate": (0, 40), "creatinine": (0, 30), "blood_urea_nitrogen": (0, 300),
    "sodium": (90, 200), "potassium": (1, 15), "chloride": (50, 160), "bicarbonate": (0, 70),
    "glucose": (5, 3000), "wbc": (0, 1000), "hemoglobin": (1, 25), "hematocrit": (5, 80),
    "platelets": (0, 3000), "inr": (0.2, 25), "pt": (5, 200), "ptt": (10, 300),
    "bilirubin": (0, 100), "alt": (0, 20000), "ast": (0, 30000), "alp": (0, 10000),
    "ph": (6.5, 8.0), "po2": (5, 800), "pco2": (5, 250), "base_excess": (-50, 50),
    "calcium": (2, 25), "phosphate": (0, 30), "magnesium": (0, 15),
}

UNIT_OUT = {
    "temperature": "C", "fio2": "%",
}

ALL_ITEMS = {**{k: ("chart",) + v for k, v in CHART_ITEMS.items()},
             **{k: ("lab",) + v for k, v in LAB_ITEMS.items()}}

VARIABLES = sorted({v[0] for v in CHART_ITEMS.values()}) + sorted({v[0] for v in LAB_ITEMS.values()})
VAR_INDEX = {v: i for i, v in enumerate(VARIABLES)}

CHART_ITEMIDS = sorted(CHART_ITEMS)
LAB_ITEMIDS = sorted(LAB_ITEMS)


def harmonise(itemid: np.ndarray, value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map raw (itemid, valuenum) to (variable index, value in harmonised unit).

    Unknown item IDs get index -1. Implausible values become NaN.
    Temperature: F items converted to C; any remaining value > 50 is treated as
    a mislabelled F entry and converted as well. FiO2: values <= 1 are fractions
    and are multiplied by 100.
    """
    itemid = np.asarray(itemid)
    value = np.asarray(value, dtype="float64").copy()
    var_idx = np.full(itemid.shape, -1, dtype="int16")
    conv = np.empty(itemid.shape, dtype=object)
    conv[:] = None
    for iid, (_, var, _, c) in ALL_ITEMS.items():
        sel = itemid == iid
        if sel.any():
            var_idx[sel] = VAR_INDEX[var]
            conv[sel] = c

    f2c = conv == "f_to_c"
    value[f2c] = (value[f2c] - 32.0) * 5.0 / 9.0
    temp = var_idx == VAR_INDEX["temperature"]
    mislabelled = temp & (value > 50)
    value[mislabelled] = (value[mislabelled] - 32.0) * 5.0 / 9.0

    fio2 = var_idx == VAR_INDEX["fio2"]
    frac = fio2 & (value <= 1.0) & (value > 0)
    value[frac] = value[frac] * 100.0

    for var, (lo, hi) in PLAUSIBLE.items():
        sel = var_idx == VAR_INDEX[var]
        bad = sel & ((value < lo) | (value > hi))
        value[bad] = np.nan
    return var_idx, value


def mapping_table() -> pd.DataFrame:
    """Static mapping table (item -> variable, unit, conversion, status)."""
    rows = []
    for iid, (src, var, unit, conv) in sorted(ALL_ITEMS.items()):
        rows.append(dict(itemid=iid, source=src, variable=var, raw_unit=unit,
                         harmonised_unit=UNIT_OUT.get(var, unit), conversion=conv or "none",
                         release="MIMIC-III (CareVue)" if iid < 220000 and src == "chart"
                         else ("MIMIC-IV / MIMIC-III MetaVision" if src == "chart" else "both"),
                         plausible_low=PLAUSIBLE[var][0], plausible_high=PLAUSIBLE[var][1],
                         status="included", note=""))
    for iid, (var, why) in sorted(EXCLUDED_ITEMIDS.items()):
        rows.append(dict(itemid=iid, source="lab" if iid < 200000 else "chart", variable=var,
                         raw_unit="", harmonised_unit="", conversion="", release="",
                         plausible_low=np.nan, plausible_high=np.nan,
                         status="excluded", note=why))
    return pd.DataFrame(rows)
