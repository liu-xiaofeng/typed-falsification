#!/usr/bin/env python3
"""XO arm (experiments/3_record_checks/exclusive_claims/provenance/prespecified_XO.txt): build COPIES of the four frozen typed cores with ONE added claim type,
"exclusive" ("the association exists only in a group"), and nothing else changed. The frozen cores are not modified.

Patch (identical for every core, applied as exact string replacements, each asserted to occur exactly once):
  * ROOT points to the field's original directory, so the copy reads the SAME grammar files as the frozen core;
  * TYPES gains "exclusive"; record {"type": "exclusive", "exposure": EXPOSURE, "outcome": OUTCOME, "group": GROUP,
    ["population": GROUP]} compiles to kind "exclusive" with s = [oriented sign of the exposure], modifier = the group's
    base indicator, h1_interaction = +1 if the association is claimed where the indicator is 1, -1 where it is 0;
  * execute(): the model is the one of kind "interaction" (y ~ 1 + z(x) + m + z(x) m [+ adjust], OLS or logit as before),
    i.e. group-specific slopes b_out = b_x and b_in = b_x + b_xm (indicator side by h1_interaction). Three one-sided tests,
    with s the claimed sign: t1: s b_in > 0; t2: s b_out < LAMBDA s b_in; t3: s b_out > -LAMBDA s b_in; stat = min(t1, t2, t3),
    P = max of the three one-sided P values (intersection-union test, level alpha). LAMBDA = 1/3, fixed by the system.
For every other kind the copy executes the same statements as the frozen core (checked by xo_core_tests.py).
A fifth copy, "dev", is the social-science core pointed at experiments/3_record_checks/exclusive_claims/dev/cardio (a made-up cardiovascular dictionary with no
data; used only to compile development sentences when the prompt is developed).
usage: xo_make_cores.py   -> experiments/3_record_checks/exclusive_claims/scripts/cores/typed_core_{ad,soc,gen,nh,dev}.py ; prints sha256 of sources and copies
"""
import hashlib
from pathlib import Path

P3 = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent / "cores"
SRC = {"ad": ("typed_falsification/scripts/typed_core.py", "typed_falsification"),
       "soc": ("experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/typed_core.py", "experiments/1_sequential_agent/social_science_and_genetics/soc"),
       "gen": ("experiments/1_sequential_agent/social_science_and_genetics/gen/scripts/typed_core_gen.py", "experiments/1_sequential_agent/social_science_and_genetics/gen"),
       "nh": ("experiments/1_sequential_agent/health_survey/scripts/typed_core_nh.py", "experiments/1_sequential_agent/health_survey"),
       "dev": ("experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/typed_core.py", "experiments/3_record_checks/exclusive_claims/dev/cardio")}
LAMBDA_LINE = "LAMBDA = 1.0 / 3.0   # XO: 'negligible outside the group' = less than a third of the slope inside it (system constant)\n"

COMPILE_OLD = '''    elif t == "modification":
        _need(spec["x"][0][0] == "col", "modification: the exposure must be a numeric column")'''
COMPILE_NEW = '''    elif t == "exclusive":      # XO: the association is claimed to exist in the group and not outside it
        _need(spec["x"][0][0] == "col", "exclusive: the exposure must be a numeric column")
        _need(y["y_mode"] != "level_vs", "exclusive: outcome must be a column with a direction")
        base, v, pos = _group(rec.get("group"), "group")
        spec.update(kind="exclusive", modifier=(base, v), h1_interaction=(1 if pos else -1))
    elif t == "modification":
        _need(spec["x"][0][0] == "col", "modification: the exposure must be a numeric column")'''
STAT_OLD = '''    else:
        stat = float(fit.tvalues["x0_m"]) * spec["h1_interaction"]
    p = sf(stat)
    if not math.isfinite(p):
        p = 1.0
    return dict(p=p, stat=stat, n=int(len(t)))'''
STAT_NEW = '''    elif spec["kind"] == "interaction":
        stat = float(fit.tvalues["x0_m"]) * spec["h1_interaction"]
    else:                       # XO exclusive: intersection-union of three one-sided tests on the group-specific slopes
        idx = list(fit.params.index)
        b_out, b_in = np.zeros(len(idx)), np.zeros(len(idx))
        b_out[idx.index("x0")] = 1.0
        b_in[idx.index("x0")] = 1.0
        (b_in if spec["h1_interaction"] > 0 else b_out)[idx.index("x0_m")] = 1.0     # the indicator-1 side adds the x0_m term
        s = float(spec["s"][0])
        tv = lambda L: float(np.squeeze(fit.t_test(L).tvalue))  # noqa: E731
        parts = [tv(s * b_in), tv(-s * (b_out - LAMBDA * b_in)), tv(s * (b_out + LAMBDA * b_in))]
        stat = min(parts)
        extra = dict(parts=[sf(x) for x in parts])
    p = sf(stat)
    if not math.isfinite(p):
        p = 1.0
    return dict(p=p, stat=stat, n=int(len(t)), **extra)'''
EDITS = [
    ('TYPES = ("association", "independent_association", "comparison", "modification")',
     'TYPES = ("association", "independent_association", "comparison", "modification", "exclusive")\n' + LAMBDA_LINE.rstrip("\n")),
    ('    if t in ("association", "independent_association", "modification"):',
     '    if t in ("association", "independent_association", "modification", "exclusive"):'),
    (COMPILE_OLD, COMPILE_NEW),
    ('    if spec["kind"] == "interaction":\n        t["m"] = indicator(d, *spec["modifier"])',
     '    if spec["kind"] in ("interaction", "exclusive"):\n        t["m"] = indicator(d, *spec["modifier"])'),
    ('    for c in names + (["m"] if spec["kind"] == "interaction" else []) + ["y"]:',
     '    for c in names + (["m"] if spec["kind"] in ("interaction", "exclusive") else []) + ["y"]:'),
    ('    if spec["kind"] == "interaction":\n        X["m"] = t["m"]',
     '    if spec["kind"] in ("interaction", "exclusive"):\n        X["m"] = t["m"]'),
    ('    if spec["kind"] == "slope":\n        stat = float(fit.tvalues["x0"]) * spec["s"][0]',
     '    extra = {}\n    if spec["kind"] == "slope":\n        stat = float(fit.tvalues["x0"]) * spec["s"][0]'),
    (STAT_OLD, STAT_NEW),
]
DEV_EDITS = [   # made-up cardiovascular dictionary of the prompt's worked examples: two more named subgroups (compile only)
    ('NAMED = {"female": ("female", True), "male": ("female", False),',
     'NAMED = {"diabetes": ("diabetes", True), "no_diabetes": ("diabetes", False), "female": ("female", True), "male": ("female", False),'),
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    for dom, (rel, root) in SRC.items():
        s = (P3 / rel).read_text()
        root_lines = [l for l in s.split("\n") if l.startswith("ROOT = Path(__file__).resolve().parents[1]")]
        assert len(root_lines) == 1, (dom, root_lines)
        s = s.replace(root_lines[0], f'ROOT = Path(__file__).resolve().parents[5] / "{root}"   # XO copy: the grammar of the frozen core')
        for old, new in EDITS + (DEV_EDITS if dom == "dev" else []):
            assert s.count(old) == 1, (dom, s.count(old), old[:70])
            s = s.replace(old, new)
        head = (f'# XO COPY of {rel} (sha256 {sha(P3 / rel)}), generated by experiments/3_record_checks/exclusive_claims/scripts/xo_make_cores.py: one added claim\n'
                f'# type "exclusive"; nothing else changed. Do not edit by hand.\n')
        lines = s.split("\n")
        s = "\n".join([lines[0], head.rstrip("\n")] + lines[1:])
        (OUT / f"typed_core_{dom}.py").write_text(s)
        print(f"{dom}: source {rel} {sha(P3 / rel)[:16]} -> cores/typed_core_{dom}.py {sha(OUT / f'typed_core_{dom}.py')[:16]}")


if __name__ == "__main__":
    main()
