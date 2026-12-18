"""Human round 2: the annotation-form encoding shared by the form builder, the converter and the mock check.

One form row per item. A typable row encodes exactly one A1c typed record (the grammar of prompts/system_A1c.txt);
an untypable row carries a U code (U1-U5 of the codebook) and a one-sentence reason. The encoding is lossless for
every record shape that occurs in the curated (gold) records; build_round2.py checks this by round trip.

GROUP cells:   subgroup:<name>   |   subgroup:<name>=<value>   |   level:<column>=<level>
COLUMN cells:  one dictionary column, or several alternative columns separated by ' | '
Public claim text and dictionary metadata only; no data are read.
"""
from __future__ import annotations

import re

FIELDS = ["item_id", "claim", "decision", "type", "exposure", "exposure_direction", "exposure_B",
          "exposure_B_direction", "stronger", "outcome", "outcome_direction", "outcome_level", "outcome_versus",
          "population", "adjust", "modifier", "stronger_in", "assumptions", "untypable_code", "untypable_reason",
          "minutes", "note"]
ANNOTATOR_FIELDS = FIELDS[2:]
DECISIONS = ["typable", "untypable"]
TYPES = ["association", "independent_association", "comparison", "modification"]
DIRECTIONS = ["higher", "lower", "worse", "better"]
STRONGER = ["A", "B"]
STRONGER_IN = ["inside", "outside"]
U_CODES = ["U1", "U2", "U3", "U4", "U5"]
ASSUMPTIONS = ["approx_event", "approx_cutoff", "approx_positivity", "approx_population", "approx_dichotomised",
               "approx_region", "unnamed_covariates"]
# codebook U code -> class of the curated records (guideline v1 section 5): fixed before any annotation exists
U_TO_CLASS = {"U1": "U-form", "U2": "U-dict", "U3": "U-form", "U4": "U-vague", "U5": "U-form"}

_SEP = re.compile(r"\s*[|;,]\s*")


class FormError(ValueError):
    pass


def _s(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


def _num(v: str):
    try:
        f = float(v)
    except ValueError:
        raise FormError(f"group value '{v}' is not a number")
    return int(f) if f.is_integer() else f


def split_list(cell) -> list:
    t = _s(cell)
    return [x for x in _SEP.split(t) if x] if t else []


def parse_group(cell) -> dict:
    t = _s(cell)
    m = re.fullmatch(r"subgroup\s*:\s*([A-Za-z0-9_]+)\s*(?:=\s*(.+))?", t)
    if m:
        g = {"subgroup": m.group(1)}
        if m.group(2) is not None:
            g["value"] = _num(m.group(2).strip())
        return g
    m = re.fullmatch(r"level\s*:\s*([A-Za-z0-9_]+)\s*=\s*(.+)", t)
    if m:
        return {"column": m.group(1), "level": m.group(2).strip()}
    raise FormError(f"group '{t}' must be 'subgroup:<name>', 'subgroup:<name>=<value>' or 'level:<column>=<level>'")


def is_group(cell) -> bool:
    return _s(cell).lower().startswith(("subgroup:", "level:"))


def _col(cell):
    cols = split_list(cell)
    if not cols:
        raise FormError("a column is missing")
    return cols[0] if len(cols) == 1 else cols


def _exposure(cell, direction) -> dict:
    if is_group(cell):
        if _s(direction):
            raise FormError("a group exposure takes no direction")
        return {"group": parse_group(cell)}
    d = _s(direction).lower()
    if d not in ("higher", "lower"):
        raise FormError("a numeric exposure needs direction 'higher' or 'lower'")
    return {"column": _col(cell), "direction": d}


def row_to_record(row: dict):
    """Return (status, record, u_code, error). status: ok | untypable | blank | invalid."""
    dec = _s(row.get("decision")).lower()
    if not dec:
        return "blank", None, None, "no decision"
    if dec == "untypable":
        code = _s(row.get("untypable_code")).upper()
        if code not in U_CODES:
            return "invalid", None, None, "untypable needs a code U1-U5"
        return "untypable", {"type": "untypable", "reason": _s(row.get("untypable_reason"))}, code, None
    if dec != "typable":
        return "invalid", None, None, "decision must be 'typable' or 'untypable'"
    try:
        typ = _s(row.get("type")).lower()
        if typ not in TYPES:
            raise FormError("type must be one of " + ", ".join(TYPES))
        rec = {"type": typ}
        if typ == "comparison":
            rec["exposures"] = [_exposure(row.get("exposure"), row.get("exposure_direction")),
                                _exposure(row.get("exposure_B"), row.get("exposure_B_direction"))]
            st = _s(row.get("stronger")).upper()
            if st not in STRONGER:
                raise FormError("comparison needs stronger = A or B")
            rec["stronger"] = 0 if st == "A" else 1
        else:
            if _s(row.get("exposure_B")) or _s(row.get("stronger")):
                raise FormError("exposure_B / stronger are only for type comparison")
            rec["exposure"] = _exposure(row.get("exposure"), row.get("exposure_direction"))
        lvl = _s(row.get("outcome_level"))
        if lvl:
            out = {"column": _col(row.get("outcome")), "level": lvl}
            vs = split_list(row.get("outcome_versus"))
            if vs:
                out["versus"] = vs
            if _s(row.get("outcome_direction")):
                raise FormError("an outcome level takes no outcome direction")
        else:
            d = _s(row.get("outcome_direction")).lower()
            if d not in DIRECTIONS:
                raise FormError("outcome needs a direction (higher / lower / worse / better) or a level")
            if _s(row.get("outcome_versus")):
                raise FormError("outcome_versus needs an outcome_level")
            out = {"column": _col(row.get("outcome")), "direction": d}
        rec["outcome"] = out
        if typ == "independent_association":
            adj = split_list(row.get("adjust"))
            if not adj:
                raise FormError("independent_association needs adjust columns")
            rec["adjust"] = adj
        elif _s(row.get("adjust")):
            raise FormError("adjust is only for type independent_association")
        if typ == "modification":
            if not _s(row.get("modifier")):
                raise FormError("modification needs a modifier group")
            rec["modifier"] = parse_group(row.get("modifier"))
            si = _s(row.get("stronger_in")).lower()
            if si not in STRONGER_IN:
                raise FormError("modification needs stronger_in = inside or outside")
            rec["stronger_in"] = si
        elif _s(row.get("modifier")) or _s(row.get("stronger_in")):
            raise FormError("modifier / stronger_in are only for type modification")
        if _s(row.get("population")):
            rec["population"] = parse_group(row.get("population"))   # the frozen compiler decides validity
        ass = split_list(row.get("assumptions"))
        bad = [a for a in ass if a not in ASSUMPTIONS]
        if bad:
            raise FormError("unknown assumption code(s): " + ", ".join(bad))
        rec["assumptions"] = ass
        return "ok", rec, None, None
    except FormError as e:
        return "invalid", None, None, str(e)


def _gcell(g: dict) -> str:
    if "subgroup" in g:
        return f"subgroup:{g['subgroup']}" + (f"={g['value']}" if "value" in g else "")
    return f"level:{g['column']}={g['level']}"


def _ccell(c) -> str:
    return " | ".join(c) if isinstance(c, list) else str(c)


def record_to_row(rec: dict, u_code=None) -> dict:
    """Inverse of row_to_record (used for the practice answer key, the round-trip check and the mock)."""
    row = {k: "" for k in ANNOTATOR_FIELDS}
    if rec.get("type") == "untypable":
        row.update(decision="untypable", untypable_code=u_code or "", untypable_reason=rec.get("reason", ""))
        return row
    row.update(decision="typable", type=rec["type"])

    def put(e, a, b):
        if "group" in e:
            row[a] = _gcell(e["group"])
        else:
            row[a], row[b] = _ccell(e["column"]), e["direction"]
    if rec["type"] == "comparison":
        put(rec["exposures"][0], "exposure", "exposure_direction")
        put(rec["exposures"][1], "exposure_B", "exposure_B_direction")
        row["stronger"] = "AB"[rec["stronger"]]
    else:
        put(rec["exposure"], "exposure", "exposure_direction")
    o = rec["outcome"]
    row["outcome"] = _ccell(o["column"])
    if "level" in o:
        row["outcome_level"] = o["level"]
        row["outcome_versus"] = " | ".join(o.get("versus", []))
    else:
        row["outcome_direction"] = o["direction"]
    if "adjust" in rec:
        row["adjust"] = " | ".join(rec["adjust"])
    if "modifier" in rec:
        row["modifier"] = _gcell(rec["modifier"])
        row["stronger_in"] = rec["stronger_in"]
    if "population" in rec:
        row["population"] = _gcell(rec["population"])
    row["assumptions"] = " | ".join(rec.get("assumptions") or [])
    return row
