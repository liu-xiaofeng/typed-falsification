"""Per-paper spec + data dictionary (prereg §5): turns a corpus paper + its extraction record into a build_table spec
whose columns are the candidate columns the typer may use: every variable of the paper's modules (module_map, from the
Suchak labels) in the paper's cycles, the M0 variables, population-condition modules, and every derived variable whose
inputs are present. The typer - not this file - decides which columns form X, Y, S and Z.
Fixed before freeze (2026-11-19).
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import nh_derive as D  # noqa: E402
import nh_table as T  # noqa: E402

AUDIT = T.AUDIT
M0_MODULES = ["DEMO", "SMQ"]
ADMIN = re.compile(r"^(SEQN|SDDSRVYR|RIDSTATR|SDMV|WT|.*REP\d+$)", re.I)
# population condition (extraction field) -> extra modules
COND_MODULES = [(r"postmenopaus|menopaus|reproductive", ["RHQ"]), (r"diabet", ["DIQ", "GHB", "GLU"]),
                (r"hypertens", ["BPQ", "BPX", "BPXO"]), (r"kidney|ckd", ["BIOPRO", "ALB_CR"]),
                (r"obes|overweight", ["BMX"]), (r"cancer", ["MCQ"]), (r"rheumatoid|arthritis", ["MCQ"]),
                (r"copd|pulmonary", ["MCQ"]), (r"nafld|fatty liver", ["LUX", "BIOPRO"]), (r"opioid|opiod", ["RXQ_RX"]),
                (r"pregnan", ["DEMO"])]


def cycles_from_text(text):
    m = re.search(r"((?:19|20)\d{2})\s*(?:-|–|to|through)\s*((?:19|20)\d{2})", text or "")
    if not m:
        return None
    s, e = int(m.group(1)), int(m.group(2))
    return s, e


def cycles(s, e):  # identical rule to scripts/build_modules_needed.py
    if s is None or e is None or s < 1999:
        return []
    out = [y for y in range(1999, 2018, 2) if y + 1 >= s and y <= e]
    if e >= 2019:
        out = [y for y in out if y < 2017] + ["2017-2020"]
    return out


def module_files(stem, cyc):
    from module_map import ALIASES  # noqa: WPS433
    stems = {stem} | set(ALIASES.get(stem, []))
    return [(p, v) for p, v in T.index().items() if v["cycle"] == str(cyc) and v["stem"] in stems]


def paper_spec(paper, prescreen, extraction=None):
    pc = (extraction or {}).get("primary_claim", {})
    se = cycles_from_text(pc.get("cycles_stated")) if pc else None
    if se is None:
        s = re.match(r"\d{4}", paper["suchak"]["nh_start"] or "")
        e = re.match(r"\d{4}", paper["suchak"]["nh_end"] or "")
        se = (int(s.group(0)), int(e.group(0))) if s and e else (None, None)
    cyc = cycles(*se)
    mods = list(dict.fromkeys([m for m in prescreen["modules"] if m not in ("LMF", "TBS", "HPYLORI", "ECG_NH3")]
                              + M0_MODULES))
    popd = pc.get("population", {}) if pc else {}
    cond = (popd.get("condition") or "") + " " + (pc.get("subgroup_restriction") or "")
    for pat, ms in COND_MODULES:
        if re.search(pat, cond, re.I):
            mods += [m for m in ms if m not in mods]
    raw = []
    for c in cyc:
        for m in mods:
            for p, v in module_files(m, c):
                raw += [x[0] for x in v["columns"] if not ADMIN.match(x[0])]
    raw = list(dict.fromkeys(raw))
    have = set(raw) | {"cycle_begin"}
    derived = [n for n, (_, req, _, _) in D.DERIVED.items()
               if all(any(a in have for a in r.split("|")) for r in req)]
    sex = popd.get("sex") if popd.get("sex") in ("female", "male") else "both"
    population = {"age_min": popd.get("age_min"), "age_max": popd.get("age_max"), "sex": sex,
                  "exclude_pregnant": False}
    return {"paper_id": paper["paper_id"], "cycles": cyc, "modules": mods, "raw_vars": raw, "derived": derived,
            "population": population, "population_condition_text": cond.strip() or None}


def dictionary(spec, meta):
    """column -> label/source for the typer (labels from the XPT headers; derived from nh_derive references)."""
    labels = {}
    for p, v in T.index().items():
        if v["cycle"] in meta["cycles"]:
            for name, lab in v["columns"]:
                labels.setdefault(name, (lab, v["file"]))
    out = []
    for c in spec["raw_vars"]:
        lab, f = labels.get(c, ("", ""))
        out.append({"column": c, "label": lab, "source": f, "kind": "raw"})
    for n in spec["derived"]:
        out.append({"column": n, "label": D.DERIVED[n][2], "source": "nh_derive", "kind": "derived",
                    "unit": D.DERIVED[n][3]})
    return out
