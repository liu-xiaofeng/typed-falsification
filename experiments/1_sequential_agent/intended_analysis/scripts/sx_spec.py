#!/usr/bin/env python3
"""SX: render the GOLD typed record of a run as a column-level analysis specification (no code), and parse it back.

The block is appended to the hypothesis text of the SX agent arms (prespecified_SX). Rendering uses the frozen domain
compiler (typed_falsification/scripts/typed_core.py for AD, experiments/1_sequential_agent/social_science_and_genetics/soc|gen typed cores for XD; imported read-only, no bytecode
written): the gold record is compiled to its canonical test spec and every line of the block is generated from that spec
(test kind, outcome column and model, exposure column(s) with direction resolved to higher / lower, adjustment columns,
population filter, effect modifier, one-sided alpha 0.10). The JSON record is NOT included (analysis-agent decision before
freeze: the seven text lines are complete, and the record's claim words worse / better would reintroduce interpretation).

parse_block() rebuilds the canonical spec from the text lines; the dry test requires
spec_key(parse_block(render(rec))) == spec_key(compile(rec)) for every unit, i.e. the readable lines carry the complete
test. No data are read: compilation needs only the column names of the data dictionary (metadata.json).
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
P3 = Path("")
CORE_FILES = {"ad": P3 / "typed_falsification/scripts/typed_core.py", "soc": P3 / "experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/typed_core.py",
              "gen": P3 / "experiments/1_sequential_agent/social_science_and_genetics/gen/scripts/typed_core_gen.py"}
GRAMMAR = {"ad": P3 / "typed_falsification/grammar", "soc": P3 / "experiments/1_sequential_agent/social_science_and_genetics/soc/grammar", "gen": P3 / "experiments/1_sequential_agent/social_science_and_genetics/gen/grammar"}
DATA_ROOT = {"ad": P3 / "experiments/1_sequential_agent/imaging_test_beds", "soc": P3 / "experiments/1_sequential_agent/social_science_and_genetics", "gen": P3 / "experiments/1_sequential_agent/social_science_and_genetics"}
HEADER = "Analysis specification (pre-registered; follow it exactly):"
_CORES = {}


def core(dom):
    if dom not in _CORES:
        spec = importlib.util.spec_from_file_location(f"sx_typed_core_{dom}", CORE_FILES[dom])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CORES[dom] = mod
    return _CORES[dom]


def _named_defs(dom):
    return json.load(open(GRAMMAR[dom] / "subgroups.json"))["subgroups"]


# ------------------------------------------------------------------------------------------------ group tokens
def group_token(base, value):
    """canonical token of a group indicator: [female], [age_at_least>=65], [diagnosis=MCI], [tracer_fbb]"""
    if value is not None:
        return f"[{base}>={value:g}]"
    return f"[{base}]"


def group_def(dom, base, value):
    if base == "tracer_fbb":
        return "amyloid_tracer == FBB"
    if "=" in base:
        c, lv = base.split("=", 1)
        return f"{c} == {lv}"
    d = _named_defs(dom).get(base, base)
    if value is not None:
        d = d.replace("value (give \"value\" in years)", f"{value:g}")
    return d


def parse_token(tok):
    m = re.fullmatch(r"\[([^\]>=]+)>=([0-9.eE+-]+)\]", tok)
    if m:
        return m.group(1), float(m.group(2))
    m = re.fullmatch(r"\[([^\]]+)\]", tok)
    if not m:
        raise ValueError(f"bad group token {tok!r}")
    return m.group(1), None


# ------------------------------------------------------------------------------------------------ rendering
def _word(s):
    return "higher" if s > 0 else "lower"


def _sign(s):
    return "positive" if s > 0 else "negative"


def _outcome_line(dom, spec):
    y, mode = spec["y"], spec["y_mode"]
    if mode == "numeric":
        return f"`{y}` (numeric; OLS)"
    if mode == "binary":
        return f"`{y}` (binary 0/1; logistic regression)"
    if mode == "ordered":
        lv = core(dom).POLARITY[y]["ordered_levels"]
        codes = ", ".join(f"{k}: {i}" for i, k in enumerate(lv))
        return f"`{y}` coded {{{codes}}} (ordered; OLS)"
    vs = ", ".join(f"'{v}'" for v in spec["versus"])
    return f"`{y}` == '{spec['level']}' (1) versus `{y}` in [{vs}] (0), other rows excluded (logistic regression)"


def _y_phrase(spec, s):
    y = spec["y"]
    if spec["y_mode"] == "level_vs":
        return f"{_word(s)} probability of `{y}` == '{spec['level']}'"
    if spec["y_mode"] == "ordered":
        return f"{_word(s)} `{y}` code"
    return f"{_word(s)} `{y}`"


def _exposure_text(dom, term, s, dx, spec):
    """term = ('col', name, None) | ('grp', base, value); s = expected coefficient sign; dx = claimed exposure direction"""
    if term[0] == "col":
        dy = s * dx
        return (f"`{term[1]}`; claimed direction: {_word(dx)} `{term[1]}` goes with {_y_phrase(spec, dy)} "
                f"(expected sign of the coefficient of z(`{term[1]}`): {_sign(s)})")
    tok = group_token(term[1], term[2])
    return (f"membership of group {tok} (indicator: 1 = in the group, 0 = not; defined as: {group_def(dom, term[1], term[2])}); "
            f"claimed direction: being in the group goes with {_y_phrase(spec, s)} (expected sign of the indicator's "
            f"coefficient: {_sign(s)})")


def _dx_from_record(rec, i, kind):
    """claimed exposure direction from the record (higher / lower), +1 when not given (groups)"""
    e = rec["exposures"][i] if kind == "contrast" else rec.get("exposure", {})
    return -1 if isinstance(e, dict) and e.get("direction") == "lower" else 1


def render(rec, dom, columns):
    """-> (block text, canonical spec)"""
    c = core(dom)
    spec = c.compile_record(rec, "A1", columns)
    kind = spec["kind"]
    L = [HEADER]
    if kind == "slope":
        L.append("1. Test: association - the coefficient of the exposure on the outcome, in the claimed direction")
    elif kind == "contrast":
        L.append("1. Test: comparison of two exposures in one model - the claimed-stronger exposure's coefficient, oriented by "
                 "its claimed direction, exceeds the other exposure's oriented coefficient (s_A * beta_A - s_B * beta_B > 0)")
    else:
        L.append("1. Test: effect modification - the coefficient of the exposure x modifier interaction, in the claimed direction")
    L.append(f"2. Outcome: {_outcome_line(dom, spec)}")
    if kind == "contrast":
        k = rec.get("stronger", 0)
        order = [k, 1 - k]          # compile puts the claimed-stronger exposure first
        a = _exposure_text(dom, spec["x"][0], spec["s"][0], _dx_from_record(rec, order[0], kind), spec)
        b = _exposure_text(dom, spec["x"][1], spec["s"][1], _dx_from_record(rec, order[1], kind), spec)
        L.append(f"3. Exposures: A (claimed stronger) = {a} || B = {b}")
    else:
        L.append(f"3. Exposure: {_exposure_text(dom, spec['x'][0], spec['s'][0], _dx_from_record(rec, 0, kind), spec)}")
    adj = spec["adjust"]
    L.append("4. Adjust for: " + (", ".join(f"`{a}`" for a in adj) + " (numeric adjusters z-scored; categorical adjusters as "
                                  "indicator dummies)" if adj else "none"))
    if spec["population"]:
        base, v, pos = spec["population"]
        L.append(f"5. Population: only rows {'in' if pos else 'NOT in'} group {group_token(base, v)} "
                 f"(defined as: {group_def(dom, base, v)})")
    else:
        L.append("5. Population: all rows")
    if kind == "interaction":
        base, v = spec["modifier"]
        L.append(f"6. Effect modifier: group {group_token(base, v)} (indicator: 1 = in the group, 0 = not; defined as: "
                 f"{group_def(dom, base, v)}); the model has z(exposure), the indicator and z(exposure) x indicator; claimed sign "
                 f"of the interaction coefficient: {_sign(spec['h1_interaction'])}")
    else:
        L.append("6. Effect modifier: none")
    model = "logistic regression" if spec["y_mode"] in ("binary", "level_vs") else "OLS"
    L.append(f"7. Decision: use complete cases of the variables above; z-score every numeric predictor on the analysis sample; "
             f"fit {model}; one-sided test in the claimed direction; the hypothesis is supported if the one-sided p < 0.10.")
    return "\n".join(L), spec


# ------------------------------------------------------------------------------------------------ parse back (text lines only)
_SIGN = {"positive": 1, "negative": -1}


def _parse_exposure(txt):
    m = re.match(r"\s*`([^`]+)`; claimed direction: .*expected sign of the coefficient of z\(`([^`]+)`\): (positive|negative)\)\s*$", txt)
    if m:
        assert m.group(1) == m.group(2), "column mismatch"
        return ("col", m.group(1), None), _SIGN[m.group(3)]
    m = re.match(r"\s*membership of group (\[[^\]]+\]) .*expected sign of the indicator's coefficient: (positive|negative)\)\s*$", txt)
    if m:
        base, v = parse_token(m.group(1))
        return ("grp", base, v), _SIGN[m.group(2)]
    raise ValueError(f"cannot parse exposure: {txt[:120]!r}")


def parse_block(block):
    lines = {}
    for ln in block.splitlines():
        m = re.match(r"^([1-7])\. ([^:]+): (.*)$", ln)
        if m:
            lines[int(m.group(1))] = m.group(3)
    t = lines[1]
    kind = "slope" if t.startswith("association") else "contrast" if t.startswith("comparison") else \
        "interaction" if t.startswith("effect modification") else None
    assert kind, "test kind"
    o = lines[2]
    sp = dict(kind=kind, level=None, versus=None, adjust=[], population=None, modifier=None, h1_interaction=None)
    m = re.match(r"`([^`]+)` == '([^']+)' \(1\) versus `[^`]+` in \[([^\]]*)\]", o)
    if m:
        sp.update(y=m.group(1), y_mode="level_vs", level=m.group(2), versus=sorted(re.findall(r"'([^']+)'", m.group(3))))
    else:
        y = re.match(r"`([^`]+)`", o).group(1)
        mode = "numeric" if "(numeric; OLS)" in o else "binary" if "(binary 0/1" in o else "ordered" if "(ordered; OLS)" in o else None
        assert mode, "outcome mode"
        sp.update(y=y, y_mode=mode)
    e = lines[3]
    if kind == "contrast":
        a_txt, b_txt = e.split(" || B = ")
        a_txt = a_txt.split("A (claimed stronger) = ", 1)[1]
        (ta, sa), (tb, sb) = _parse_exposure(a_txt), _parse_exposure(b_txt)
        sp.update(x=[ta, tb], s=[sa, sb])
    else:
        tx, sx = _parse_exposure(e)
        sp.update(x=[tx], s=[sx])
    if lines[4].strip() != "none":
        sp["adjust"] = sorted(re.findall(r"`([^`]+)`", lines[4]))
    p = lines[5]
    if p.strip() != "all rows":
        m = re.match(r"only rows (in|NOT in) group (\[[^\]]+\])", p)
        base, v = parse_token(m.group(2))
        sp["population"] = (base, v, m.group(1) == "in")
    if kind == "interaction":
        m = re.match(r"group (\[[^\]]+\]) .*claimed sign of the interaction coefficient: (positive|negative)\s*$", lines[6])
        base, v = parse_token(m.group(1))
        sp["modifier"] = (base, v)
        sp["h1_interaction"] = _SIGN[m.group(2)]
    return sp


def unit_columns(dom, dataset):
    return core(dom).dictionary_columns(DATA_ROOT[dom] / dataset)
