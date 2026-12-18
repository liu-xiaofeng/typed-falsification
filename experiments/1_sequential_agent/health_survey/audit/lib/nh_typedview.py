"""Typed view of NHANES columns for the typer and the executor (fixed before freeze, 2026-11-19).
Rules (from the CDC codebooks, source/codebook.json):
  * continuous variable ('Range of Values' rows): numeric; codes whose description is a non-response (refused, don't
    know, missing, not applicable, could not obtain ...) -> NaN; other listed codes (top codes, e.g. 80 = '80 years of
    age and over') keep their numeric value.
  * coded variable: non-response codes -> NaN; remaining codes {Yes, No} -> binary 0/1 (1 = Yes); 2..20 remaining
    codes -> categorical text with the code descriptions as levels; > 20 codes -> numeric codes.
  * nh_derive outputs: numeric, unit '0/1' -> binary; education3 / smoking_status -> labelled categorical.
  * builder columns: marital (0/1), crp (mg/L), cycle (categorical label).
Only metadata is used to build the dictionary; values are converted only in memory (never printed).
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nh_derive as D  # noqa: E402
import nh_table as T  # noqa: E402

NONRESP = re.compile(r"(refus|don'?t know|do not know|dont know|^missing|not applicable|could not|cannot be|"
                     r"no response|not done|not ascertained|blank but applicable|unable to|not assessed)", re.I)
LABELLED = {"education3": {0: "less than high school", 1: "high school or GED", 2: "more than high school"},
            "smoking_status": {0: "never", 1: "former", 2: "current"}}
BUILDER = {"marital": ("binary", "1 = married or living with partner, 0 = other (DMDMARTL / DMDMARTZ)"),
           "crp": ("numeric", "C-reactive protein, mg/L (LBXCRP x 10 before 2011; LBXHSCRP from 2015)")}
_CB = None


def codebook():
    global _CB
    if _CB is None:
        _CB = json.load(open(os.path.join(T.AUDIT, "source", "codebook.json")))
    return _CB


def var_info(var, cycles):
    """merge the codebook entries of var over the given cycles (first label wins; codes united)."""
    out = None
    for c in cycles:
        for f, vars_ in codebook().get(str(c), {}).items():
            e = vars_.get(var)
            if not e:
                continue
            if out is None:
                out = {"label": e["label"], "text": e["text"], "kind": e["kind"], "codes": dict(e["codes"])}
            else:
                if e["kind"] == "continuous":
                    out["kind"] = "continuous"
                for k, v in e["codes"].items():
                    out["codes"].setdefault(k, v)
    return out


def _code_float(k):
    try:
        return float(k)
    except ValueError:
        return None


def column_type(var, cycles):
    """-> dict(type numeric|binary|text, levels, mapping {code: value|label|nan}, description)"""
    if var in D.DERIVED:
        _, req, ref, unit = D.DERIVED[var]
        if var in LABELLED:
            return {"type": "text", "levels": list(LABELLED[var].values()), "map": LABELLED[var],
                    "description": f"{var}: derived ({ref})"}
        typ = "binary" if unit == "0/1" else "numeric"
        return {"type": typ, "levels": ["0", "1"] if typ == "binary" else None, "map": None,
                "description": f"derived: {ref}; unit {unit}"}
    if var in BUILDER:
        typ, desc = BUILDER[var]
        return {"type": typ, "levels": ["0", "1"] if typ == "binary" else None, "map": None, "description": desc}
    if var == "cycle":
        return {"type": "text", "levels": [str(c) for c in cycles], "map": None, "description": "NHANES survey cycle"}
    info = var_info(var, cycles)
    if info is None:
        return {"type": "numeric", "levels": None, "map": None, "description": var}
    desc = info["label"] + (f" | {info['text'][:160]}" if info["text"] and info["text"] != info["label"] else "")
    nonresp = {k for k, v in info["codes"].items() if NONRESP.search(v) or k == "."}
    if info["kind"] == "continuous":
        m = {_code_float(k): np.nan for k in nonresp if _code_float(k) is not None}
        return {"type": "numeric", "levels": None, "map": m, "description": desc}
    valid = {k: v for k, v in info["codes"].items() if k not in nonresp}
    labs = {v.strip().lower() for v in valid.values()}
    if labs == {"yes", "no"}:
        m = {_code_float(k): (1.0 if v.strip().lower() == "yes" else 0.0) for k, v in valid.items()}
        m.update({_code_float(k): np.nan for k in nonresp if _code_float(k) is not None})
        return {"type": "binary", "levels": ["0", "1"], "map": m, "description": desc + " (1 = Yes, 0 = No)"}
    if 2 <= len(valid) <= 20:
        m, levels = {}, []
        for k, v in valid.items():
            lab = re.sub(r"\s+", " ", v).strip()[:60]
            m[_code_float(k)] = lab
            if lab not in levels:
                levels.append(lab)
        m.update({_code_float(k): np.nan for k in nonresp if _code_float(k) is not None})
        return {"type": "text", "levels": levels, "map": m, "description": desc}
    m = {_code_float(k): np.nan for k in nonresp if _code_float(k) is not None}
    return {"type": "numeric", "levels": None, "map": m, "description": desc}


def dictionary(columns, cycles, table_name, description):
    """typer dictionary in the XD-C / XG format (one table)."""
    cols = []
    for c in columns:
        t = column_type(c, cycles)
        e = {"name": c, "type": "text" if t["type"] == "text" else "numeric", "description": t["description"]}
        if t["levels"]:
            e["levels"] = t["levels"]
        cols.append(e)
    return {"name": table_name, "n_rows": None, "description": description, "columns": cols}


def convert(df, columns, cycles):
    """apply the typed view to a built table (in memory)."""
    out = pd.DataFrame(index=df.index)
    for c in columns:
        if c not in df.columns:
            continue
        t = column_type(c, cycles)
        s = df[c]
        if t["type"] == "text" and c in LABELLED:
            out[c] = pd.to_numeric(s, errors="coerce").map(LABELLED[c])
        elif t["type"] == "text" and c == "cycle":
            out[c] = s.astype(str)
        elif t["map"] is not None and t["type"] in ("text", "binary"):
            x = pd.to_numeric(s, errors="coerce")
            out[c] = x.map(lambda v: t["map"].get(v, np.nan) if pd.notna(v) else np.nan)
        else:
            x = pd.to_numeric(s, errors="coerce")
            if t["map"]:
                x = x.where(~x.isin([k for k in t["map"] if k is not None]))
            out[c] = x
    return out
