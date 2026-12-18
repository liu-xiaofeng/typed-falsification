"""NH-AUDIT per-paper analysis-table builder (prereg §5, §8).

build_table(spec) -> (DataFrame, meta). spec keys:
  paper_id   str
  cycles     list of cycle labels: ints 1999..2017 (2-year cycles) and/or "2017-2020" (pre-pandemic P_ files)
  raw_vars   raw NHANES columns needed (canonical names; cycle-specific alternatives resolved through ALT)
  derived    nh_derive.DERIVED names needed
  population {"age_min": int|None, "age_max": int|None, "sex": "both"|"female"|"male", "exclude_pregnant": bool}
Rules (fixed before freeze):
  * per cycle: DEMO + every downloaded file of that cycle that provides a needed column, left-joined on SEQN; a column
    provided by several files is taken from the first file in manifest order (recorded in meta).
  * rows are never dropped for the claim population: in_pop marks the domain (subpopulation estimation in R).
  * weight = family of the most restrictive subsample among the weight families present in the merged files (fewest
    positive weights among in_pop rows, summed over cycles); ties -> PRIORITY order. Families: WTINT, WTMEC, WTSAF,
    WTDRD1, and module-specific families (e.g. WTSA, WTSB, WTSC, WTSSKL...). A family must exist in every cycle;
    otherwise the next one is used and the gap recorded.
  * NCHS combination: each component gets factor years_component / total_years, with 2-year cycles = 2 years,
    1999-2002 4-year weights = 4 years (used when both 1999 and 2001 are included and a 4-year counterpart exists),
    2017-March 2020 = 3.2 years. One component -> factor 1.
  * design: SDMVSTRA, SDMVPSU from DEMO (stratum numbers are unique across cycles).
Only aggregates go into meta; the table itself is written to disk for the R engine, never printed.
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

AUDIT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RAW = os.path.join(AUDIT, "data", "raw")
INDEX = os.path.join(RAW, "column_index.json")

# canonical name -> cycle-specific alternatives (first present wins, renamed to canonical)
ALT = {"LBDHDD": ["LBDHDL", "LBXHDD"], "LBDHDDSI": ["LBDHDLSI", "LBXHDDSI"], "DMDMARTL": ["DMDMARTZ"],
       "LBXHSCRP": [], "LBXCRP": [], "SLD012": ["SLD010H"]}  # alternatives must share units (no SI <-> US swaps)
M0_RAW = ["RIDAGEYR", "RIAGENDR", "RIDRETH1", "INDFMPIR", "DMDEDUC2", "DMDHREDU", "DMDHREDZ", "SMQ020", "SMQ040",
          "RIDEXPRG"]
DESIGN = ["SDMVSTRA", "SDMVPSU"]
PRIORITY = ["MODULE", "WTSAF", "WTDRD1", "WTMEC", "WTINT"]  # tie-break order (most restrictive first)
SKIP_WT = re.compile(r"^(WTDR2D|WTDRD2)|REP\d+$|\d\d$", re.I)  # day-2 dietary and jackknife replicate weights
FAMILY_ALIAS = {"WTSBA": "WTSB", "WTSVOCPR": "WTSVOC"}
# Where questionnaire items were administered (CDC data documentation, "Interview Setting and Mode of Administration";
# checked 2026-11-19, sources in prereg §17): MEC_ALL modules are MEC interviews in every cycle; KIQ_U urinary
# incontinence / nocturia items are MEC items (kidney-stone and other KIQ_U items are household items); CFQ is a MEC
# component in 2011-2014 (household in 1999-2002); SMQ, SMQSHS, PAQ, DBQ are household items for adults but MEC items
# for youths (SMQ / SMQSHS 12-17, PAQ / DBQ 12-15). Everything else in the Questionnaire component is household.
MEC_ALL = {"DPQ", "CIQDEP", "CIQMDEP", "DUQ", "SXQ", "SMQRTU", "SMQMEC", "ALQ", "RHQ", "BHQ", "KIQ_P"}
KIQ_U_MEC_VARS = {"KIQ005", "KIQ010", "KIQ042", "KIQ430", "KIQ044", "KIQ450", "KIQ046", "KIQ470", "KIQ050", "KIQ052",
                  "KIQ480"}
YOUTH_MEC = {"SMQ": 17, "SMQSHS": 17, "PAQ": 15, "DBQ": 15}   # oldest age whose answers were collected in the MEC


def file_is_mec(stem, comp, cycle, vars_, youth_ages):
    """youth_ages: set of ages < 20 present in the claim domain"""
    if comp != "Questionnaire" or stem in MEC_ALL:
        return True
    if stem == "CFQ" and str(cycle) in ("2011", "2013"):
        return True
    if stem == "KIQ_U" and set(vars_) & KIQ_U_MEC_VARS:
        return True
    if stem in YOUTH_MEC and any(12 <= a <= YOUTH_MEC[stem] for a in youth_ages):
        return True
    return False
_CAT = None


def component_of(stem):
    global _CAT
    if _CAT is None:
        _CAT = json.load(open(os.path.join(AUDIT, "source", "cdc_catalog.json")))
    return _CAT.get(stem, {}).get("component", "Laboratory")


def cycle_begin(c):
    return 2017 if c == "2017-2020" else int(c)


def weight_family(col):
    """WTMEC2YR/WTMEC4YR/WTMECPRP -> WTMEC; WTSAF2YR -> WTSAF; WTDRD1/WTDRD1PP/WTDR4YR -> WTDRD1; other -> itself
    without 2YR/4YR/PRP/PP suffix (module-specific)."""
    c = col.upper()
    if c.startswith("WTDR4YR") or c.startswith("WTDRD1"):
        return "WTDRD1"
    if c in FAMILY_ALIAS:
        return FAMILY_ALIAS[c]
    f = re.sub(r"(2YR|4YR|2Y|4Y|PRP|PR|PP)$", "", c)
    return FAMILY_ALIAS.get(f, f)


def is_four_year(col):
    c = col.upper()
    return c == "WTDR4YR" or c.endswith("4YR") or c.endswith("4Y")


def build_column_index():
    """metadata only (names, labels, nobs) for every downloaded XPT -> data/raw/column_index.json"""
    man = [json.loads(x) for x in open(os.path.join(RAW, "manifest.jsonl"))]
    idx = {}
    for m in man:
        p = os.path.join(AUDIT, m["path"])
        r = pd.read_sas(p, format="xport", iterator=True)
        idx[m["path"]] = {"cycle": m["cycle"], "file": m["file"], "stem": m["stem"], "nobs": int(r.nobs),
                          "columns": [[f["name"].decode().strip(), f["label"].decode(errors="replace").strip()]
                                      for f in r.fields]}
        r.close()
    json.dump(idx, open(INDEX, "w"))
    return idx


_IDX = None


def index():
    global _IDX
    if _IDX is None:
        _IDX = json.load(open(INDEX))
    return _IDX


def files_for_cycle(c):
    return [(p, v) for p, v in index().items() if v["cycle"] == str(c)]


def needed_raw(spec):
    need = list(dict.fromkeys(list(spec.get("raw_vars", [])) + M0_RAW + DESIGN))
    for d in spec.get("derived", []):
        for req in D.DERIVED[d][1]:
            for alt in req.split("|"):
                if alt != "cycle_begin" and alt not in need:
                    need.append(alt)
    # BP derivations read every reading column present
    if any(d in spec.get("derived", []) for d in ("sbp_mean", "dbp_mean", "hypertension_jnc7", "epwv",
                                                   "metabolic_syndrome_atp3")):
        need += [f"BPXSY{i}" for i in range(1, 5)] + [f"BPXDI{i}" for i in range(1, 5)] + \
                [f"BPXOSY{i}" for i in range(1, 4)] + [f"BPXODI{i}" for i in range(1, 4)]
    if any(d in spec.get("derived", []) for d in ("phq9_total", "depression_phq9")):
        need += D.DPQ_ITEMS
    if "pa_met_min_week" in spec.get("derived", []):
        need += ["PAQ605", "PAQ610", "PAD615", "PAQ620", "PAQ625", "PAD630", "PAQ635", "PAQ640", "PAD645", "PAQ650",
                 "PAQ655", "PAD660", "PAQ665", "PAQ670", "PAD675"]
    if any(d in spec.get("derived", []) for d in ("pta_better_ear", "hearing_loss")):
        need += [f"AUXU{f}{s}" for f in ("500", "1K1", "2K", "4K") for s in "RL"]
    return list(dict.fromkeys(need))


def _read(path, cols):
    df = pd.read_sas(os.path.join(AUDIT, path), format="xport")
    keep = ["SEQN"] + [c for c in cols if c in df.columns and c != "SEQN"]
    return df[keep]


def build_cycle(c, need):
    files = files_for_cycle(c)
    demo = [(p, v) for p, v in files if v["stem"] == "DEMO"]
    assert len(demo) == 1, f"DEMO for cycle {c}: {len(demo)}"
    taken, src, wcols = set(), {}, {}
    canon = {}
    for n in need:
        for alt in [n] + ALT.get(n, []):
            canon.setdefault(alt, n)
    plan = []
    for p, v in demo + [x for x in files if x[1]["stem"] != "DEMO"]:
        names = [x[0] for x in v["columns"]]
        want, seen_c = [], set()
        for x in names:  # first column per canonical name within the file (exact name preferred)
            if x in canon and canon[x] not in taken and x != "SEQN" and canon[x] not in seen_c:
                if canon[x] != x and canon[x] in names:
                    continue
                want.append(x)
                seen_c.add(canon[x])
        wts = [x for x in names if x.upper().startswith("WT") and not SKIP_WT.search(x)]
        if want or (p, v) in demo:
            for x in want:
                taken.add(canon[x])
                src[canon[x]] = v["file"]
            plan.append((p, want, wts))
    stem_of_path = {p: v["stem"] for p, v in files}
    used = [(stem_of_path[q], component_of(stem_of_path[q]), sorted({weight_family(w) for w in qw}), list(qwant))
            for q, qwant, qw in plan if stem_of_path[q] != "DEMO"]
    df = None
    for p, want, wts in plan:
        part = _read(p, want + wts)
        part = part.rename(columns={x: canon[x] for x in want if canon[x] != x})
        for w in wts:
            if w in part.columns:
                wcols.setdefault(weight_family(w), []).append(w)
        dup = [x for x in part.columns if x != "SEQN" and df is not None and x in df.columns]
        part = part.drop(columns=dup)
        df = part if df is None else df.merge(part, on="SEQN", how="left")
    df["cycle"] = str(c)
    df["cycle_begin"] = cycle_begin(c)
    return df, src, wcols, used


def build_table(spec):
    cycles = list(spec["cycles"])
    need = needed_raw(spec)
    parts, meta_c = [], {}
    for c in cycles:
        df, src, wcols, used = build_cycle(c, need)
        parts.append(df)
        meta_c[str(c)] = {"sources": src, "weight_columns": {k: sorted(set(v)) for k, v in wcols.items()},
                          "used_files": used,
                          "missing_vars": [n for n in need if n not in df.columns]}
    df = pd.concat(parts, ignore_index=True, sort=False).copy()
    # builder-provided harmonised columns
    df["marital"] = pd.to_numeric(df.get("DMDMARTL"), errors="coerce").map(
        lambda v: 1.0 if v in (1, 6) else (0.0 if v in (2, 3, 4, 5) else np.nan)) if "DMDMARTL" in df else np.nan
    df["crp"] = np.where(df.get("LBXHSCRP", pd.Series(np.nan, index=df.index)).notna(),
                         df.get("LBXHSCRP", pd.Series(np.nan, index=df.index)),
                         df.get("LBXCRP", pd.Series(np.nan, index=df.index)) * 10)  # mg/L
    df = D.add_derived(df, spec.get("derived", []))
    # population domain
    pop = spec.get("population", {})
    age = pd.to_numeric(df["RIDAGEYR"], errors="coerce")
    in_pop = pd.Series(True, index=df.index)
    if pop.get("age_min") is not None:
        in_pop &= age >= pop["age_min"]
    if pop.get("age_max") is not None:
        in_pop &= age <= pop["age_max"]
    if pop.get("sex") in ("female", "male"):
        in_pop &= df["RIAGENDR"] == (D.FEMALE if pop["sex"] == "female" else D.MALE)
    if pop.get("exclude_pregnant") and "RIDEXPRG" in df:
        in_pop &= df["RIDEXPRG"] != 1
    df["in_pop"] = in_pop.astype(int)
    wt, wmeta = choose_weight(df, cycles, meta_c)
    df["wt_final"] = wt
    meta = {"paper_id": spec.get("paper_id"), "cycles": [str(c) for c in cycles], "weight": wmeta,
            "per_cycle": meta_c, "n_rows": int(len(df)), "n_in_pop": int(df["in_pop"].sum()),
            "n_in_pop_pos_weight": int(((df["in_pop"] == 1) & (df["wt_final"] > 0)).sum()),
            "missing_rate_in_pop": {v: round(float(df.loc[df.in_pop == 1, v].isna().mean()), 4)
                                    for v in list(spec.get("raw_vars", [])) + list(spec.get("derived", []))
                                    if v in df.columns}}
    return df, meta


def choose_weight(df, cycles, meta_c):
    fams_per_cycle = [set(meta_c[str(c)]["weight_columns"]) for c in cycles]
    common = set.intersection(*fams_per_cycle) if fams_per_cycle else set()
    ages = pd.to_numeric(df.loc[df["in_pop"] == 1, "RIDAGEYR"], errors="coerce")
    youth = set(int(a) for a in ages[ages < 20].dropna().unique())
    used = [(c, u) for c in cycles for u in meta_c[str(c)]["used_files"]]
    mec_files = [u for c, u in used if file_is_mec(u[0], u[1], c, u[3], youth)]
    cand = {"WTMEC"} if mec_files else {"WTINT"}
    for stem, comp, fams, _ in mec_files:
        cand.update(fams)
    common = (common & cand) or common

    def rank(f):
        cols = sum((meta_c[str(c)]["weight_columns"].get(f, []) for c in cycles), [])
        cols2 = [x for x in cols if not is_four_year(x)] or cols
        pos = 0
        for c in cycles:
            cc = [x for x in meta_c[str(c)]["weight_columns"].get(f, []) if not is_four_year(x)]
            if cc:
                m = (df["cycle"] == str(c)) & (df["in_pop"] == 1)
                pos += int((pd.to_numeric(df.loc[m, cc[0]], errors="coerce") > 0).sum())
        pr = PRIORITY.index(f) if f in PRIORITY else 0
        return (pos, pr, f, cols2)

    ranked = sorted(rank(f) for f in common)
    if not ranked:
        raise ValueError("no weight family common to all cycles")
    pos, _, fam, _ = ranked[0]
    four = {str(c): [x for x in meta_c[str(c)]["weight_columns"].get(fam, []) if is_four_year(x)]
            for c in cycles if cycle_begin(c) in (1999, 2001)}
    use4 = len(four) == 2 and all(four.values()) and four["1999"][0] == four["2001"][0]
    comps = []
    for c in cycles:
        cb = cycle_begin(c)
        if use4 and cb in (1999, 2001):
            if not any(x["label"] == "1999-2002" for x in comps):
                comps.append({"label": "1999-2002", "years": 4.0, "cycles": ["1999", "2001"], "col": four["1999"][0]})
            continue
        cols = [x for x in meta_c[str(c)]["weight_columns"][fam] if not is_four_year(x)]
        comps.append({"label": str(c), "years": 3.2 if c == "2017-2020" else 2.0, "cycles": [str(c)], "col": cols[0]})
    total = sum(x["years"] for x in comps)
    wt = pd.Series(np.nan, index=df.index)
    for x in comps:
        f = x["years"] / total if len(comps) > 1 else 1.0
        x["factor"] = round(f, 6)
        m = df["cycle"].isin(x["cycles"])
        wt[m] = pd.to_numeric(df.loc[m, x["col"]], errors="coerce") * f
    wt = wt.fillna(0.0)
    return wt, {"family": fam, "components": comps, "total_years": total,
                "families_ranked": [(r[2], r[0]) for r in ranked]}


def write_for_r(df, cols, path):
    """write only the analysis columns (+ design, weight, domain) as CSV for the R engine"""
    keep = list(dict.fromkeys(["SEQN", "cycle", "SDMVSTRA", "SDMVPSU", "wt_final", "in_pop"] + cols))
    df[[c for c in keep if c in df.columns]].to_csv(path, index=False)
