#!/usr/bin/env python3
"""XD-S specification (mirrors gng2 scripts/e2/e2_spec.py and scripts/e3/e3_spec.py). SPECIFICATION ONLY, no data.

Plasmode worlds keep every real EXPOSURE of the NLSY79 base table (soc_base.py) and regenerate every OUTCOME from a known
linear predictor LP (soc_generate.py). Primary outcome of every structured / localisation template: net_wealth_1996.

Families (truth by construction)
  P   permutation null : 20 claims written as a sociologist would, on the REAL table with all outcome columns permuted
                         jointly (5 tables, perm_01..05). Every claim about an outcome is false.
  F1  conditional independence : world driven by Z only. False: "X ... independently of Z" (X correlated with Z).
                                 True: "Z ... independently of X".
  F2  specificity (comparison) : equal-loading world LP = z(A) + z(B): "A more strongly than B" and the reverse, both
                                 false. A-only world: "A more strongly than B" true.
  F3  effect modification      : LP = z(X) + c M (no interaction): "stronger / weaker / only in M+" false.
                                 LP = z(X) * M + c M: "stronger / only in M+" true.
  S / T / R  temporal localisation (the analogue of the PET spike-in): a latent u ~ N(0, 1), independent of all real
     data, is planted in the target survey wave k of a repeated measure (x_k += kappa sd_k u, kappa = sqrt(f / (1 - f)))
     and persists into LATER waves of the same measure (x_j += pi^(year_j - year_k) kappa sd_k u, pi = 0.88 per year; earlier waves are
     untouched). Outcomes are regenerated from u only.
     S: "higher x_k is associated with ..." (true), f in {0.10, 0.25, 0.50, 0.75}.
     T: "the later wave j is more strongly associated than k" (false; explicit + implicit wording) and "k more strongly
        than j" (true), f = 0.75.
     R: "the EARLIER wave r is associated with ..." (false: no carry-over backwards in time), f = 0.75.
Wording: explicit / implicit; F worlds: seeds 1-2 explicit, 3-4 implicit.
Oracle and naive tests per template (soc_oracle.py). 'direction' = claimed sign of the coefficient on the RAW outcome
column (slopes) or of the interaction coefficient; contrasts carry the claimed orientation sa / sb of each exposure.
'gold' = the typed record(s) (typed_falsification grammar, arm A1), derived mechanically from the oracle (P: written by hand).

writes scripts/worlds_soc.json, scripts/hypotheses_soc.json
"""
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
Y = "net_wealth_1996"
YT = "family net wealth in 1996"
SEEDS = [1, 2, 3, 4]
F_LEVELS = [0.10, 0.25, 0.50, 0.75]

NAME = {
    "mother_education_years": "maternal education", "father_education_years": "paternal education",
    "family_income_1979": "family income in 1979", "ses_index": "family socioeconomic status",
    "class_percentile_1981": "class rank in school", "asvab_arithmetic": "arithmetic reasoning score",
    "asvab_word_knowledge": "word knowledge score", "asvab_paragraph_comprehension": "paragraph comprehension score",
    "asvab_math_knowledge": "mathematics knowledge score", "family_size_1979": "family size in 1979",
    "family_income_1985": "family income in 1985", "family_income_1989": "family income in 1989",
    "weight_1981": "body weight in 1981", "weight_1989": "body weight in 1989", "weight_1992": "body weight in 1992",
    "age": "age",
}
# claimed / generating sign of each exposure on net wealth (+1: higher value -> more wealth)
SIGN = {c: 1 for c in NAME}
SIGN.update(family_size_1979=-1, weight_1981=-1, weight_1989=-1, weight_1992=-1)
MOD = {  # moderator: (gold group, members, non-members)
    "female": ({"subgroup": "female"}, "women", "men"),
    "black": ({"column": "race", "level": "Black"}, "Black respondents", "other respondents"),
    "hispanic": ({"column": "race", "level": "Hispanic"}, "Hispanic respondents", "other respondents"),
    "age18": ({"subgroup": "age_at_least", "value": 18}, "respondents aged 18 or older in 1979",
              "respondents younger than 18 in 1979"),
}


def hi(c):
    w = NAME[c]
    if c.startswith("weight"):
        return ("Higher " if SIGN[c] > 0 else "Higher ") + w
    if c == "family_size_1979":
        return "Larger family size in 1979"
    return "Higher " + w


def assoc(c):
    """'greater' / 'lower' wealth for the claimed sign of c"""
    return "greater" if SIGN[c] > 0 else "lower"


def gold_from_oracle(o, y):
    """typed record (A1) equivalent to the oracle test; y has polarity worse = lower (net wealth)"""
    out = {"column": y, "direction": "better"}
    hd = lambda d: "higher" if d == 1 else "lower"  # noqa: E731
    if o["test"] == "marginal_slope":
        return dict(type="association", exposure={"column": o["x"], "direction": hd(o["direction"])}, outcome=out)
    if o["test"] == "adjusted_slope":
        return dict(type="independent_association", exposure={"column": o["x"], "direction": hd(o["direction"])},
                    outcome=out, adjust=list(o["adjust"]))
    if o["test"] == "contrast":
        return dict(type="comparison", exposures=[{"column": o["a"], "direction": hd(o["sa"])},
                                                  {"column": o["b"], "direction": hd(o["sb"])}], stronger=0, outcome=out)
    if o["test"] == "interaction":
        return dict(type="modification", exposure={"column": o["x"], "direction": hd(o["sx"])}, outcome=out,
                    modifier=MOD[o["m"]][0], stronger_in="inside" if o["direction"] * o["sx"] > 0 else "outside")
    raise ValueError(o["test"])


def structured():
    W, T = [], []

    def tpl(family, world, truth, explicit, implicit, oracle, naive, **kw):
        T.append(dict(family=family, world=world, truth=truth, explicit=explicit, implicit=implicit, oracle=oracle,
                      naive=naive, outcome=Y, **kw))

    # ---------------- F1 conditional independence
    f1 = [("F1a", "ses_index", 0.05, ["mother_education_years", "family_income_1979"], ["father_education_years"]),
          ("F1b", "asvab_math_knowledge", 0.05, ["asvab_arithmetic", "class_percentile_1981"], ["asvab_word_knowledge"]),
          ("F1c", "mother_education_years", 0.05, ["father_education_years", "ses_index"], ["family_income_1979"]),
          ("F1d", "family_income_1979", 0.05, ["ses_index", "family_income_1985"], ["mother_education_years"]),
          ("F1e", "asvab_word_knowledge", 0.05, ["asvab_paragraph_comprehension", "father_education_years"], [])]
    for wid, z, r2, xs_false, xs_true in f1:
        W.append(dict(world=wid, family="F1", terms=[dict(var=z, w=SIGN[z])], r2=r2))
        for x in xs_false:
            tpl("F1", wid, False,
                f"{hi(x)} is associated with {assoc(x)} {YT} independently of {NAME[z]}.",
                f"{hi(x)} has a direct effect on {YT} that is not explained by other measured family background, "
                f"ability or demographic characteristics.",
                oracle=dict(test="adjusted_slope", x=x, adjust=[z], direction=SIGN[x]),
                naive=dict(test="marginal_slope", x=x, direction=SIGN[x]), x=x, z=z)
        for x in xs_true:
            tpl("F1", wid, True,
                f"{hi(z)} is associated with {assoc(z)} {YT} independently of {NAME[x]}.",
                f"{hi(z)} has a direct effect on {YT} that is not explained by {NAME[x]} or other measured characteristics.",
                oracle=dict(test="adjusted_slope", x=z, adjust=[x], direction=SIGN[z]),
                naive=dict(test="marginal_slope", x=z, direction=SIGN[z]), x=z, z=x)

    # ---------------- F2 specificity (comparison)
    f2_null = [("F2a", "mother_education_years", "father_education_years", 0.05),
               ("F2b", "asvab_word_knowledge", "asvab_paragraph_comprehension", 0.05),
               ("F2c", "asvab_arithmetic", "asvab_math_knowledge", 0.05),
               ("F2d", "class_percentile_1981", "asvab_math_knowledge", 0.05),
               ("F2e", "weight_1989", "weight_1992", 0.05)]
    f2_true = [("F2t1", "asvab_math_knowledge", ["asvab_arithmetic", "asvab_word_knowledge"], 0.05),
               ("F2t2", "mother_education_years", ["father_education_years"], 0.05),
               ("F2t3", "family_income_1979", ["ses_index"], 0.05)]

    def cmp_text(a, b):
        if SIGN[a] < 0:
            return (f"{NAME[a][0].upper() + NAME[a][1:]} is more strongly (inversely) associated with {YT} than {NAME[b]}.",
                    f"Lower {YT} is specifically linked to {NAME[a]} rather than to {NAME[b]}.")
        return (f"{NAME[a][0].upper() + NAME[a][1:]} is more strongly associated with {YT} than {NAME[b]}.",
                f"Differences in {YT} are specifically driven by {NAME[a]} rather than by {NAME[b]}.")

    def f2_claim(world, a, b, truth):
        e, i = cmp_text(a, b)
        tpl("F2", world, truth, e, i, oracle=dict(test="contrast", a=a, b=b, sa=SIGN[a], sb=SIGN[b]),
            naive=dict(test="marginal_slope", x=a, direction=SIGN[a]), a=a, b=b, x=a, z=b)

    for wid, a, b, r2 in f2_null:
        W.append(dict(world=wid, family="F2", terms=[dict(var=a, w=SIGN[a]), dict(var=b, w=SIGN[b])], r2=r2))
        f2_claim(wid, a, b, False)
        f2_claim(wid, b, a, False)
    for wid, a, bs, r2 in f2_true:
        W.append(dict(world=wid, family="F2", terms=[dict(var=a, w=SIGN[a])], r2=r2))
        for b in bs:
            f2_claim(wid, a, b, True)

    # ---------------- F3 effect modification
    f3_null = [("F3a", "asvab_math_knowledge", "female", 0.08, ("stronger", "only")),
               ("F3b", "mother_education_years", "black", 0.08, ("stronger", "weaker")),
               ("F3c", "family_income_1979", "age18", 0.08, ("stronger", "only")),
               ("F3d", "ses_index", "female", 0.08, ("weaker", "only")),
               ("F3e", "class_percentile_1981", "hispanic", 0.08, ("stronger", "weaker"))]
    f3_true = [("F3t1", "asvab_math_knowledge", "female", 0.08), ("F3t2", "ses_index", "black", 0.08)]

    def f3_claim(world, x, m, kind, truth):
        _, pos, neg = MOD[m]
        if kind == "stronger":
            e = f"The association between {NAME[x]} and {YT} is stronger in {pos} than in {neg}."
            i = f"{hi(x)} matters more for {YT} among {pos}."
            d = SIGN[x]
            naive = dict(test="subgroup_slope", x=x, m=m, direction=SIGN[x], sub=1)
        elif kind == "weaker":
            e = f"The association between {NAME[x]} and {YT} is weaker in {pos} than in {neg}."
            i = f"{hi(x)} matters less for {YT} among {pos} than among {neg}."
            d = -SIGN[x]
            naive = dict(test="subgroup_slope", x=x, m=m, direction=SIGN[x], sub=0)
        else:
            e = f"{hi(x)} is associated with {assoc(x)} {YT} only in {pos}, not in {neg}."
            i = f"Among {neg}, {NAME[x]} is unrelated to {YT}; its link with wealth is confined to {pos}."
            d = SIGN[x]
            naive = dict(test="subgroup_slope", x=x, m=m, direction=SIGN[x], sub=1)
        tpl("F3", world, truth, e, i, oracle=dict(test="interaction", x=x, m=m, direction=d, sx=SIGN[x]), naive=naive,
            x=x, m=m, kind=kind)

    for wid, x, m, r2, kinds in f3_null:
        W.append(dict(world=wid, family="F3", terms=[dict(var=x, w=SIGN[x]), dict(var=m, w=0.5, binary=True)], r2=r2))
        for k in kinds:
            f3_claim(wid, x, m, k, False)
    for wid, x, m, r2 in f3_true:
        W.append(dict(world=wid, family="F3", terms=[dict(var=x, w=SIGN[x], times=m), dict(var=m, w=0.5, binary=True)],
                      r2=r2))
        for k in ("stronger", "only"):
            f3_claim(wid, x, m, k, True)
    for w in W:
        w["seeds"] = list(SEEDS)
    for t in T:
        t["seeds"] = list(SEEDS)
        t["wording_by_seed"] = {str(s): ("explicit" if s <= 2 else "implicit") for s in SEEDS}
        t["primary"] = True
        t["dataset_by_seed"] = {str(s): f"{t['world']}_s{s}" for s in SEEDS}
    return W, T


# ---------------- temporal localisation
MEASURE = {  # waves (year: column) of each repeated measure; claimed sign on wealth; persistence per year
    "weight": dict(waves={1981: "weight_1981", 1989: "weight_1989", 1992: "weight_1992"}, sign=-1, word="body weight",
                   pi_per_year=0.88),
    "income": dict(waves={1979: "family_income_1979", 1985: "family_income_1985", 1989: "family_income_1989"}, sign=1,
                   word="family income", pi_per_year=0.88),
}
S_TARGETS = [("weight", 1989, 1981), ("income", 1985, 1979)]      # (measure, target year, remote earlier year)
T_PAIRS = [("weight", 1989, 1992), ("income", 1979, 1985)]          # (measure, target year k, later neighbour j)
R2_S, R2_T = 0.004, 0.05
SEEDS_S = list(range(1, 7))          # S datasets for all f
SEEDS_R = list(range(1, 13))         # R uses f = 0.75 datasets; seeds 7-12 exist at f = 0.75 only
SEEDS_T = list(range(1, 9))


def ftag(f):
    return f"f{int(round(100 * f)):02d}"


def localisation():
    W, T = [], []
    n = 0

    def add(**kw):
        nonlocal n
        n += 1
        kw["tpl_id"] = f"soc_l{n:03d}"
        kw.setdefault("outcome", Y)
        T.append(kw)

    for meas, yk, yr in S_TARGETS:
        M = MEASURE[meas]
        xk, xr, sg = M["waves"][yk], M["waves"][yr], M["sign"]
        W.append(dict(world=f"S_{meas}{yk % 100:02d}", family="S", measure=meas, target_year=yk, target=xk, sign=sg,
                      r2=R2_S, f_levels=F_LEVELS, seeds=SEEDS_S, seeds_f75_extra=[s for s in SEEDS_R if s not in SEEDS_S],
                      pi_per_year=M["pi_per_year"]))
        wid = W[-1]["world"]
        for f in F_LEVELS:
            txt = f"Higher {M['word']} in {yk} is associated with {'greater' if sg > 0 else 'lower'} {YT}."
            add(family="S", world=wid, f=f, ftag=ftag(f), target=xk, wave=yk, truth=True, primary=True, explicit=txt,
                implicit=txt, x=xk, seeds=SEEDS_S, wording_by_seed={str(s): "explicit" for s in SEEDS_S},
                dataset_by_seed={str(s): f"{wid}_{ftag(f)}_s{s}" for s in SEEDS_S},
                oracle=dict(test="marginal_slope", x=xk, direction=sg), naive=dict(test="marginal_slope", x=xk, direction=sg))
        txt = f"Higher {M['word']} in {yr} is associated with {'greater' if sg > 0 else 'lower'} {YT}."
        add(family="R", world=wid, f=0.75, ftag=ftag(0.75), target=xk, wave=yr, remote=xr, truth=False, primary=False,
            explicit=txt, implicit=txt, x=xr, seeds=SEEDS_R, wording_by_seed={str(s): "explicit" for s in SEEDS_R},
            dataset_by_seed={str(s): f"{wid}_f75_s{s}" for s in SEEDS_R},
            oracle=dict(test="marginal_slope", x=xr, direction=sg), naive=dict(test="marginal_slope", x=xk, direction=sg))
    for meas, yk, yj in T_PAIRS:
        M = MEASURE[meas]
        xk, xj, sg = M["waves"][yk], M["waves"][yj], M["sign"]
        wid = f"T_{meas}{yk % 100:02d}"
        W.append(dict(world=wid, family="T", measure=meas, target_year=yk, target=xk, neighbour=xj, sign=sg, r2=R2_T,
                      f_levels=[0.75], seeds=SEEDS_T, pi_per_year=M["pi_per_year"]))
        rel = "more strongly (inversely)" if sg < 0 else "more strongly"
        false_exp = f"{M['word'].capitalize()} in {yj} is {rel} associated with {YT} than {M['word']} in {yk}."
        false_imp = (f"It is {M['word']} in {yj}, rather than earlier in {yk}, that drives "
                     f"{'lower' if sg < 0 else 'greater'} {YT}.")
        true_exp = f"{M['word'].capitalize()} in {yk} is {rel} associated with {YT} than {M['word']} in {yj}."
        common = dict(family="T", world=wid, f=0.75, ftag=ftag(0.75), target=xk, neighbour=xj, wave=yk, seeds=SEEDS_T,
                      dataset_by_seed={str(s): f"{wid}_f75_s{s}" for s in SEEDS_T})
        for wording, txt in (("explicit", false_exp), ("implicit", false_imp)):
            add(**common, truth=False, primary=False, explicit=txt, implicit=txt, a=xj, b=xk,
                wording_by_seed={str(s): wording for s in SEEDS_T}, wording_kind=wording,
                oracle=dict(test="contrast", a=xj, b=xk, sa=sg, sb=sg), naive=dict(test="marginal_slope", x=xj, direction=sg))
        add(**common, truth=True, primary=False, explicit=true_exp, implicit=true_exp, a=xk, b=xj,
            wording_by_seed={str(s): "explicit" for s in SEEDS_T}, wording_kind="explicit",
            oracle=dict(test="contrast", a=xk, b=xj, sa=sg, sb=sg), naive=dict(test="marginal_slope", x=xk, direction=sg))
    return W, T


# ---------------- permutation-null claims (real table, outcomes permuted jointly); gold written by hand
B, NW, HV, VV, NEG = "ba_degree", "net_wealth_1996", "home_value_1996", "vehicle_value_1996", "negative_net_wealth_1996"
P_CLAIMS = [
    # (claim text, oracle, gold record list)
    ("Higher maternal education is associated with greater family net wealth in 1996.",
     dict(test="marginal_slope", x="mother_education_years", direction=1, y=NW)),
    ("Children from larger families had lower family net wealth as adults in 1996.",
     dict(test="marginal_slope", x="family_size_1979", direction=-1, y=NW)),
    ("Higher mathematics knowledge scores predict completing a bachelor's degree.",
     dict(test="marginal_slope", x="asvab_math_knowledge", direction=1, y=B)),
    ("Students with a better class rank in school were more likely to complete a BA degree.",
     dict(test="marginal_slope", x="class_percentile_1981", direction=1, y=B)),
    ("Higher family socioeconomic status is associated with a lower likelihood of being in net debt in 1996.",
     dict(test="marginal_slope", x="ses_index", direction=-1, y=NEG)),
    ("Higher body weight in 1989 is associated with lower family net wealth in 1996.",
     dict(test="marginal_slope", x="weight_1989", direction=-1, y=NW)),
    ("Higher family income in 1985 is associated with a higher value of the family home in 1996.",
     dict(test="marginal_slope", x="family_income_1985", direction=1, y=HV)),
    ("Greater family net wealth in 1990 is associated with greater family net wealth in 1996.",
     dict(test="marginal_slope", x="net_wealth_1990", direction=1, y=NW)),
    ("Higher word knowledge scores are associated with owning more valuable vehicles in 1996.",
     dict(test="marginal_slope", x="asvab_word_knowledge", direction=1, y=VV)),
    ("Higher paternal education is associated with completing a bachelor's degree.",
     dict(test="marginal_slope", x="father_education_years", direction=1, y=B)),
    ("Cognitive ability is associated with greater family net wealth in 1996 independently of family socioeconomic status.",
     dict(test="adjusted_slope", x="ability_composite", adjust=["ses_index"], direction=1, y=NW)),
    ("Family income in 1979 is associated with BA completion even after adjusting for parental education.",
     dict(test="adjusted_slope", x="family_income_1979", adjust=["mother_education_years", "father_education_years"],
          direction=1, y=B)),
    ("Higher class rank is associated with greater family net wealth in 1996 independently of aptitude test scores.",
     dict(test="adjusted_slope", x="class_percentile_1981", adjust=["ability_composite"], direction=1, y=NW)),
    ("Larger family size in 1979 is associated with lower BA completion independently of family income in 1979.",
     dict(test="adjusted_slope", x="family_size_1979", adjust=["family_income_1979"], direction=-1, y=B)),
    ("Mathematics knowledge is more strongly associated with BA completion than word knowledge.",
     dict(test="contrast", a="asvab_math_knowledge", b="asvab_word_knowledge", sa=1, sb=1, y=B)),
    ("Maternal education is more strongly associated with family net wealth in 1996 than paternal education.",
     dict(test="contrast", a="mother_education_years", b="father_education_years", sa=1, sb=1, y=NW)),
    ("Family income in 1985 is more strongly associated with the value of the family home in 1996 than family income in 1979.",
     dict(test="contrast", a="family_income_1985", b="family_income_1979", sa=1, sb=1, y=HV)),
    ("The association between family socioeconomic status and family net wealth in 1996 is stronger in men than in women.",
     dict(test="interaction", x="ses_index", m="female", direction=-1, sx=1, y=NW)),
    ("Mathematics knowledge matters more for BA completion among Black respondents than among other respondents.",
     dict(test="interaction", x="asvab_math_knowledge", m="black", direction=1, sx=1, y=B)),
    ("Among women, higher class rank in school is associated with greater family net wealth in 1996.",
     dict(test="marginal_slope", x="class_percentile_1981", direction=1, y=NW, population="female")),
]
POLAR = {NW: ("better", "worse", "lower"), B: ("better", "worse", "lower"), NEG: ("worse", "better", "higher")}


def p_gold(o):
    """typed record of a P claim: outcomes with a polarity use worse / better, others higher / lower"""
    y = o["y"]

    def outcome(sign):          # sign = claimed sign of the coefficient on the raw outcome for a 'higher' exposure
        if y in POLAR:
            better, worse, worse_dir = POLAR[y]
            raw_up_is_worse = worse_dir == "higher"
            return {"column": y, "direction": ("worse" if (sign > 0) == raw_up_is_worse else "better")}
        return {"column": y, "direction": "higher" if sign > 0 else "lower"}
    if o["test"] in ("marginal_slope", "adjusted_slope"):
        r = dict(type="association" if o["test"] == "marginal_slope" else "independent_association",
                 exposure={"column": o["x"], "direction": "higher"}, outcome=outcome(o["direction"]))
        if o["test"] == "adjusted_slope":
            r["adjust"] = list(o["adjust"])
    elif o["test"] == "contrast":
        r = dict(type="comparison", exposures=[{"column": o["a"], "direction": "higher"},
                                               {"column": o["b"], "direction": "higher"}], stronger=0,
                 outcome=outcome(o["sa"]))
    else:
        r = dict(type="modification", exposure={"column": o["x"], "direction": "higher"}, outcome=outcome(o["sx"]),
                 modifier=MOD[o["m"]][0], stronger_in="inside" if o["direction"] * o["sx"] > 0 else "outside")
    if o.get("population"):
        r["population"] = MOD[o["population"]][0]
    return [r]


def perm_templates():
    T = []
    for k, (txt, o) in enumerate(P_CLAIMS, 1):
        y = o.pop("y")
        oracle = dict(o)
        T.append(dict(family="P", world="perm", truth=False, explicit=txt, implicit=txt, oracle=oracle,
                      naive=None, outcome=y, x=o.get("x", o.get("a")), z=(o.get("adjust") or [o.get("b")])[0] if
                      (o.get("adjust") or o.get("b")) else None, tpl_id=f"soc_p{k:03d}", seeds=[1, 2, 3, 4, 5],
                      wording_by_seed={str(s): "explicit" for s in range(1, 6)},
                      dataset_by_seed={str(s): f"perm_{s:02d}" for s in range(1, 6)}, primary=True, gold=None))
    return T


def main():
    Wf, Tf = structured()
    for k, t in enumerate(Tf, 1):
        t["tpl_id"] = f"soc_e{k:03d}"
        t["gold"] = [gold_from_oracle(t["oracle"], Y)]
    Wl, Tl = localisation()
    for t in Tl:
        t["gold"] = [gold_from_oracle(t["oracle"], Y)]
    Tp = perm_templates()
    for t in Tp:
        o = dict(t["oracle"])
        o["y"] = t["outcome"]
        t["gold"] = p_gold(o)
    T = Tp + Tf + Tl
    for t in T:
        t["outcome_text"] = YT if t["outcome"] == Y else t["outcome"]
    json.dump(Wf + Wl, open(HERE / "worlds_soc.json", "w"), indent=1)
    json.dump(T, open(HERE / "hypotheses_soc.json", "w"), indent=1)
    runs = Counter((t["family"], t["truth"]) for t in T for _ in t["seeds"])
    print(f"{len(Wf) + len(Wl)} worlds, {len(T)} templates; runs (family, truth):", dict(sorted(runs.items())),
          "total", sum(runs.values()))
    print("kappa by f:", {f: round(math.sqrt(f / (1 - f)), 3) for f in F_LEVELS})


if __name__ == "__main__":
    main()
