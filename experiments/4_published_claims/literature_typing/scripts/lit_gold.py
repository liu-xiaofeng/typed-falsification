#!/usr/bin/env python3
"""Gold handling for Part L (guideline v1 §4): expand a gold record whose "column" fields may be lists ("any one of
these"), compile every expansion with the FROZEN Fig 2 compiler (typed_falsification/scripts/typed_core.py, imported read-only),
and decide whether a typed record matches the gold. Public text and dictionary metadata only; no data are read.
Import with python -B (no bytecode is written into typed_falsification/)."""
from __future__ import annotations

import copy
import itertools
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
FT = ROOT.parents[2] / "typed_falsification"
sys.path.insert(0, str(FT / "scripts"))
from typed_core import POLARITY, Invalid, compare_to_gold, compile_record, spec_key  # noqa: E402

DICT_DS = ROOT.parents[2] / "experiments/1_sequential_agent/imaging_test_beds" / "data/null_tables/perm_01"   # dictionary c1d1559108a5 (metadata only)
_M = json.load(open(DICT_DS / "metadata.json"))["datasets"][0]
COLUMNS = [c["name"] for c in _M["columns"]["raw"]]
UNNAMED_OK = {"age", "sex", "education_years", "apoe4_count"}
CLASSES = {"T", "U-dict", "U-form", "U-vague"}
REASONS = {
    "U-dict": {"csf", "plasma", "mri_other", "pet_longitudinal", "pet_region_absent", "pet_other_tracer_target",
               "cognition_domain", "genetic_other", "population_absent", "clinical_other", "time_frame", "other"},
    "U-form": {"null", "prediction", "mediation", "temporal_order", "trajectory_shape", "threshold",
               "within_person_pattern", "prevalence", "subtypes", "measurement", "compound_group",
               "multi_level_contrast", "modifier_no_subgroup", "other"},
    "U-vague": {"no_direction", "unidentifiable"},
}
FLAGS = {"approx_event", "approx_cutoff", "approx_positivity", "approx_population", "approx_dichotomised",
         "approx_region", "unnamed_covariates", "role_symmetric"}


def _paths(obj, path=()):
    """Paths of every "column" value that is a list."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "column" and isinstance(v, list):
                yield path + (k,)
            else:
                yield from _paths(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _paths(v, path + (i,))


def _get(o, p):
    for k in p:
        o = o[k]
    return o


def _set(o, p, v):
    for k in p[:-1]:
        o = o[k]
    o[p[-1]] = v


def expand(rec: dict) -> list:
    ps = list(_paths(rec))
    out = []
    for combo in itertools.product(*[_get(rec, p) for p in ps]) if ps else [()]:
        r = copy.deepcopy(rec)
        for p, v in zip(ps, combo):
            _set(r, p, v)
        out.append(r)
    return out


def _swap(r: dict):
    """Role-swapped association (guideline v1 §3.11): numeric exposure and numeric outcome, neither with polarity."""
    e, o = r.get("exposure", {}), r.get("outcome", {})
    if (r.get("type") == "association" and "column" in e and "column" in o and "level" not in o
            and o["column"] not in POLARITY and e["column"] not in POLARITY):
        s = dict(r)
        s["exposure"], s["outcome"] = dict(o), dict(e)
        return s
    return None


def gold_specs(claim: dict) -> list:
    """All acceptable compiled specs of a T claim (raises Invalid if any gold expansion does not compile)."""
    specs = []
    for g in claim.get("gold") or []:
        for r in expand(g):
            specs.append(compile_record(r, "A1", COLUMNS))
            if "role_symmetric" in (claim.get("flags") or []):
                s = _swap(r)
                if s is None:
                    raise Invalid("role_symmetric flag on a record that is not a numeric-numeric association without polarity")
                specs.append(compile_record(s, "A1", COLUMNS))
    return specs


def match(spec: dict, claim: dict) -> str:
    """'exact' | 'adjust_superset' | 'unnamed_ok' | 'wrong' for a compiled typed spec against a T claim's gold."""
    best = "wrong"
    for g in gold_specs(claim):
        m = compare_to_gold(spec, g)
        if m == "exact":
            return "exact"
        if m == "adjust_superset":
            best = "adjust_superset"
    if best == "wrong" and "unnamed_covariates" in (claim.get("flags") or []) and spec["kind"] == "slope" \
            and spec["adjust"] and set(spec["adjust"]) <= UNNAMED_OK:
        s2 = dict(spec)
        s2["adjust"] = []
        if spec_key(s2) in {spec_key(g) for g in gold_specs(claim)}:
            return "unnamed_ok"
    return best
