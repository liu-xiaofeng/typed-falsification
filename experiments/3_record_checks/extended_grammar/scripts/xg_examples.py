#!/usr/bin/env python3
"""XG worked examples for the extension block of prompts/system_XG.txt, written from DEV units only (experiments/3_record_checks/extended_grammar/split.json)
or invented. Each record example names its dev table; compiler_gate() compiles it against that table's dictionary and
checks the intended spec fields. dry_execute() runs the dev examples on the public dev tables (aggregate p only).
usage: xg_examples.py [--execute]"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
XG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(XG / "scripts"))
sys.path.insert(0, str(XG.parents[2] / "experiments/1_sequential_agent/social_science_and_genetics/coverage/scripts"))
import typed_core_xg as tc  # noqa: E402

DB = XG.parents[2] / "experiments/1_sequential_agent/imaging_test_beds/popper_bench_data/benchmark/discoverybench/discoverybench/real"
FISH = ("evolution_freshwater_fish", "body-size-evolution-in-south-american-freshwater-fishes.csv")
SES = ("nls_ses", "nls_ses_processed.csv")
INC = ("nls_incarceration", "nls_incarceration_processed.csv")
ARC = ("archaeology", "time_series_data.csv")

EXAMPLES = [
    dict(id="X1", src=FISH, excerpt="BEL_evol (rate of body elongation evolution); BAMM_speciation (speciation rate); ...",
         claim="The rate of body elongation evolution has no significant association with speciation rates.",
         record={"type": "equivalence", "exposure": {"column": "BEL_evol"}, "outcome": {"column": "BAMM_speciation"}},
         expect={"kind": "equivalence", "y": "BAMM_speciation", "x": [["col", "BEL_evol", None]], "y_mode": "numeric"}),
    dict(id="X2", src=SES, excerpt="SAMPLE_SEX (text; levels Female, Male); BA DEGREE COMPLETED (binary 0/1); ...",
         claim="There is no significant difference in degree completion rates based on sex.",
         record={"type": "equivalence", "exposure": {"group": {"column": "SAMPLE_SEX", "level": "Female"}},
                 "outcome": {"column": "BA DEGREE COMPLETED"}},
         expect={"kind": "equivalence", "y": "BA DEGREE COMPLETED", "y_mode": "binary", "x": [["grp", "SAMPLE_SEX=Female", None]]}),
    dict(id="X3", src=INC, excerpt="race (text; levels black, hipanic, white); sex (text; levels female, male); composite_wealth_1985, composite_wealth_1990 (numeric); ...",
         claim="Black women had the lowest average wealth in 1985 of all race and sex groups.",
         record={"type": "ranking", "over": "groups", "group_by": ["race", "sex"], "focal": ["black", "female"], "quantity": "mean",
                 "outcome": {"column": "composite_wealth_1985"}, "extreme": "lowest"},
         expect={"kind": "rank_groups", "by": ["race", "sex"], "focal": ["black", "female"], "quantity": "mean", "side": -1}),
    dict(id="X4", src=INC, excerpt="(as above)",
         claim="Between 1985 and 1990, average wealth rose most among black women.",
         record={"type": "ranking", "over": "groups",
                 "derive": [{"name": "wealth_change_85_90", "op": "difference", "args": ["composite_wealth_1990", "composite_wealth_1985"]}],
                 "group_by": ["race", "sex"], "focal": ["black", "female"], "quantity": "mean",
                 "outcome": {"column": "wealth_change_85_90"}, "extreme": "highest"},
         expect={"kind": "rank_groups", "y": "wealth_change_85_90", "side": 1}),
    dict(id="X5", src=SES, excerpt="ABILITY: COMPOSITE OF ASVAB SCORE (numeric); SES (numeric); FAMILY SIZE OF SAMPLE (numeric); BA DEGREE COMPLETED (binary); ...",
         claim="Academic ability is the strongest predictor of BA degree completion, ahead of SES and family size.",
         record={"type": "ranking", "over": "exposures", "focal": {"column": "ABILITY: COMPOSITE OF ASVAB SCORE", "direction": "higher"},
                 "competitors": [{"column": "SES"}, {"column": "FAMILY SIZE OF SAMPLE"}],
                 "outcome": {"column": "BA DEGREE COMPLETED", "direction": "higher"}},
         expect={"kind": "rank_exposures", "s": [1], "y": "BA DEGREE COMPLETED"}),
    dict(id="X6", src=ARC, excerpt="CE (year, Common Era; BCE years are negative); Depot (number of depots per period); ...",
         claim="Around 1100 BCE, the depots peaked.",
         record={"type": "trend", "time": {"column": "CE"}, "outcome": {"column": "Depot"}, "shape": "inverted_U",
                 "window": {"column": "CE", "from": -1300, "to": -900}},
         expect={"kind": "trend", "shape": "inverted_U", "window": ["CE", -1300.0, -900.0]}),
    dict(id="X7", src=ARC, excerpt="(as above) HatchetSword (number of hatchets and swords per period); ...",
         claim="From 1700 BCE onwards, hatchets and swords increase.",
         record={"type": "trend", "time": {"column": "CE"}, "outcome": {"column": "HatchetSword"}, "shape": "increasing",
                 "window": {"column": "CE", "from": -1700}},
         expect={"kind": "trend", "shape": "increasing", "window": ["CE", -1700.0, None]}),
    dict(id="X8", src=ARC, excerpt="(as above) AxesCelts, Dagger, HatchetSword, Sickle (numbers of each artefact type per period); ...",
         claim="Between 3200 and 3000 BCE, axes are the most frequent artefact type.",
         record={"type": "ranking", "over": "columns", "focal": ["AxesCelts"], "competitors": ["Dagger", "HatchetSword", "Sickle"],
                 "extreme": "highest", "window": {"column": "CE", "from": -3200, "to": -3000}},
         expect={"kind": "rank_columns", "focal": ["AxesCelts"], "side": 1}),
    dict(id="X9", src=SES, excerpt="BA DEGREE COMPLETED (binary 0/1); ...",
         claim="Most respondents did not complete a BA degree.",
         record={"type": "level", "quantity": "proportion", "condition": {"column": "BA DEGREE COMPLETED", "level": "0"},
                 "reference": 0.5, "direction": "above"},
         expect={"kind": "level", "quantity": "proportion", "reference": 0.5, "side": 1}),
]
# examples without a record (stay U), shown in the prompt only
U_EXAMPLES = [
    dict(claim="Between 3400 and 3000 BCE there is a high number of amber finds.", cls="U-vague", reason="no_direction",
         why="'high' has no reference value or convention"),
    dict(claim="Around 3400 BCE, the size of houses increases for the first time.", cls="U-form", reason="temporal_order",
         why="'for the first time' is a claim about timing"),
    dict(claim="Wealth inequality (Gini coefficient) decreases over time among black respondents.", cls="U-dict", reason="derived",
         why="a Gini coefficient over wide year columns is not a derive operation"),
    dict(claim="Academic ability mediates the effect of SES on degree completion.", cls="U-form", reason="mediation", why=""),
]
# generic invented examples (no table; compiled against a small invented dictionary in the gate)
GENERIC = [
    dict(id="G1", cols={"sbp": "numeric", "smoker": ["current", "never"], "year": "numeric", "visits": "numeric", "region": ["north", "south", "east", "west"]},
         claim="Average systolic blood pressure in the cohort exceeds 140 mmHg.",
         record={"type": "level", "quantity": "mean", "outcome": {"column": "sbp"}, "reference": 140, "direction": "above"},
         expect={"kind": "level", "quantity": "mean", "reference": 140.0}),
    dict(id="G2", cols=None, claim="Clinic visits per year rose over the study period.",
         record={"type": "trend", "derive": [{"name": "n_visits", "op": "group_count", "by": ["year"]}], "time": {"column": "year"},
                 "outcome": {"column": "n_visits"}, "shape": "increasing"},
         expect={"kind": "trend", "y": "n_visits"}),
]


def _dictionary(dataset, table):
    from xg_units import units  # noqa: E402
    for u in units():
        if u["dataset"] == dataset:
            for t in u["dictionary"]:
                if t["name"] == table:
                    return t
    raise KeyError((dataset, table))


def _norm(v):
    return json.loads(json.dumps(v, default=list))


def compiler_gate():
    split = json.load(open(XG / "split.json"))
    lines, ok_all = ["Compiler gate (worked examples compile on their table and give the intended spec):"], True
    for ex in EXAMPLES:
        assert ex["src"][0] in split["dev_datasets"], f"{ex['id']} is not from a dev dataset"
        cols = tc.configure(_dictionary(*ex["src"]))
        try:
            spec = _norm(tc.compile_record(ex["record"], "A1", cols))
            bad = {k: (spec.get(k), v) for k, v in ex["expect"].items() if spec.get(k) != v}
            ok = not bad
        except tc.Invalid as e:
            ok, bad = False, str(e)
        ok_all &= ok
        lines.append(f"  {'PASS' if ok else 'FAIL'}  {ex['id']} ({ex['src'][0]}){'' if ok else ' ' + str(bad)[:200]}")
    for ex in GENERIC:
        cols = tc.configure({"name": "g.csv", "columns": [
            {"name": c, "type": "text", "levels": t} if isinstance(t, list) else {"name": c, "type": "numeric"}
            for c, t in GENERIC[0]["cols"].items()]})
        try:
            spec = _norm(tc.compile_record(ex["record"], "A1", cols))
            ok = all(spec.get(k) == v for k, v in ex["expect"].items())
        except tc.Invalid:
            ok = False
        ok_all &= ok
        lines.append(f"  {'PASS' if ok else 'FAIL'}  {ex['id']} (invented)")
    return ok_all, lines


def render():
    """text of the worked examples for the prompt"""
    out = []
    for ex in EXAMPLES:
        out.append(f"Dictionary excerpt ({ex['src'][0]}, table {ex['src'][1]}): {ex['excerpt']}")
        out.append(f"Claim: \"{ex['claim']}\"")
        out.append("```json\n" + json.dumps(ex["record"]) + "\n```")
    for ex in GENERIC[:2]:
        out.append(f"Dictionary excerpt (an invented clinic table): sbp (systolic blood pressure, mmHg); year (calendar year of the visit; one row per visit); ...")
        out.append(f"Claim: \"{ex['claim']}\"")
        out.append("```json\n" + json.dumps(ex["record"]) + "\n```")
    out.append("Claims that stay outside the grammar:")
    for ex in U_EXAMPLES:
        out.append(f"- \"{ex['claim']}\" -> {ex['cls']} {ex['reason']}" + (f" ({ex['why']})" if ex["why"] else ""))
    return "\n".join(out)


def dry_execute():
    lines = ["Dry execution of the dev worked examples on the public dev tables (one-sided p of the compiled test):"]
    for ex in EXAMPLES:
        cols = tc.configure(_dictionary(*ex["src"]))
        spec = tc.compile_record(ex["record"], "A1", cols)
        split = "test" if (DB / "test" / ex["src"][0]).exists() else "train"
        df = tc.load_table(DB / split / ex["src"][0] / ex["src"][1])
        try:
            r = tc.execute(spec, df)
            lines.append(f"  {ex['id']} {spec['kind']:14s} n {r['n']:6d}  p {r['p']:.4f}")
        except tc.NotEstimable as e:
            lines.append(f"  {ex['id']} {spec['kind']:14s} NOT ESTIMABLE ({e})")
    return lines


if __name__ == "__main__":
    ok, L = compiler_gate()
    print("\n".join(L))
    if "--execute" in sys.argv:
        print("\n".join(dry_execute()))
