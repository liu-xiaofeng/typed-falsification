#!/usr/bin/env python3
"""NH specification (mirrors experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/soc_spec.py and experiments/1_sequential_agent/social_science_and_genetics/gen/scripts/gen_spec.py). SPECIFICATION ONLY, no data.

Plasmode worlds keep every real EXPOSURE of the NHANES base table (nh_base.py) and regenerate every OUTCOME from a known
linear predictor LP (nh_generate.py). Primary outcome of every structured / localisation template: systolic_bp.
Generating variables are restricted to exposures without extreme tails (skew <= 3.5: age, income-to-poverty ratio,
sleep, BMI, waist, HbA1c, total / HDL cholesterol, uric acid, albumin, platelets, vitamin D) so that regenerated blood
pressures stay plausible; heavy-tailed markers (ALT, AST, creatinine, triglycerides, WBC, NLR, cotinine) appear only as
claimed exposures / adjusters.

Families (truth by construction)
  P   permutation null : 20 claims written as formulaic NHANES papers would, on the REAL table with all five outcome
                         columns permuted jointly (5 tables, perm_01..05). Every claim about an outcome is false.
  F1  conditional independence : world driven by Z only. False: "X ... independently of Z" (X correlated with Z in the
                                 real data, claimed in the direction the confounding induces). True: "Z ... independently of X".
  F2  specificity (comparison) : equal-loading world LP = s_a z(A) + s_b z(B): "A more strongly than B" and the reverse,
                                 both false. A-only world: "A more strongly than B" true.
  F3  effect modification      : LP = s z(X) + 0.5 M (no interaction): "stronger / weaker / only in M+" false.
                                 LP = s z(X) * M + 0.5 M: "stronger / only in M+" true.
  S / T / R  localisation by REAL correlated-exposure spill-over (the analogue of LD in XD-G and of the PET spill-over in
     AD): the outcome is driven by one real marker k (LP = z(k)); a real neighbour j that is strongly correlated with k
     (waist circumference -> BMI, r = 0.90; HbA1c -> fasting glucose, r = 0.83) carries the association by correlation only.
     S: "higher k is associated with higher SBP" (true), outcome R2 = f x 0.0007, f in {0.10, 0.25, 0.50, 0.75}.
     T: "j is more strongly associated than k" (false; explicit + implicit wording) and "k more strongly than j" (true),
        R2 = 0.02.
     R: on the S datasets with f = 0.75, "a remote marker r (|corr(r, k)| <= 0.02) is associated" (false).
Wording: explicit / implicit; F worlds: seeds 1-2 explicit, 3-4 implicit. 'direction' = claimed sign of the coefficient on
the RAW outcome column (slopes) or of the interaction coefficient; contrasts carry the claimed orientation sa / sb.
'gold' = the typed record(s) (typed_falsification grammar, arm A1), derived mechanically from the oracle (P: written by hand).

writes scripts/worlds_nh.json, scripts/hypotheses_nh.json
"""
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
Y = "systolic_bp"
YT = "systolic blood pressure"
SEEDS = [1, 2, 3, 4]
F_LEVELS = [0.10, 0.25, 0.50, 0.75]
R2_F1, R2_F2, R2_F3 = 0.05, 0.05, 0.08
S_SCALE, R2_T = 0.0007, 0.02

NAME = {
    "age": "age", "income_poverty_ratio": "family income-to-poverty ratio", "sleep_hours": "sleep duration",
    "bmi": "body mass index", "waist_circumference": "waist circumference", "hba1c": "HbA1c",
    "fasting_glucose": "fasting glucose", "total_cholesterol": "total cholesterol", "hdl_cholesterol": "HDL cholesterol",
    "triglycerides": "triglycerides", "uric_acid": "serum uric acid", "serum_creatinine": "serum creatinine",
    "alt": "ALT", "ast": "AST", "albumin": "serum albumin", "white_blood_cell_count": "white blood cell count",
    "neutrophil_lymphocyte_ratio": "neutrophil-to-lymphocyte ratio", "platelet_count": "platelet count",
    "vitamin_d": "serum vitamin D", "serum_cotinine": "serum cotinine", "physical_activity": "physical activity",
}
# claimed / generating sign of each exposure on systolic blood pressure (+1: higher value -> higher SBP)
SIGN = {c: 1 for c in NAME}
SIGN.update(hdl_cholesterol=-1, albumin=-1, vitamin_d=-1, income_poverty_ratio=-1, sleep_hours=-1, physical_activity=-1)
MOD = {  # moderator: (gold group, members, non-members)
    "female": ({"subgroup": "female"}, "women", "men"),
    "black": ({"column": "race_ethnicity", "level": "Non-Hispanic Black"}, "Non-Hispanic Black adults",
              "adults of other race and ethnicity"),
    "age60": ({"subgroup": "age_at_least", "value": 60}, "adults aged 60 or older", "adults younger than 60"),
    "current": ({"column": "smoking_status", "level": "Current"}, "current smokers", "never and former smokers"),
}


def cap(s):
    return s[0].upper() + s[1:]


def hi(c):
    """the claimed direction of exposure c, in words ('Higher X' / 'Lower X')"""
    if c == "sleep_hours":
        return "Shorter sleep duration"
    if c == "physical_activity":
        return "Less physical activity"
    return ("Higher " if SIGN[c] > 0 else "Lower ") + NAME[c]


def hi_raw(c):
    """'Higher X' for the raw variable (used where the text states the sign of the association separately)"""
    return "Higher " + NAME[c]


def gold_from_oracle(o, y):
    """typed record (A1) equivalent to the oracle test; y has polarity worse = higher (blood pressure)"""
    out = {"column": y, "direction": "worse"}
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

    # ---------------- F1 conditional independence: (world, Z, false X list, true X list)
    f1 = [("F1a", "age", ["hba1c", "albumin"], ["vitamin_d"]),
          ("F1b", "waist_circumference", ["uric_acid", "hdl_cholesterol"], ["albumin"]),
          ("F1c", "income_poverty_ratio", ["serum_cotinine", "vitamin_d"], ["white_blood_cell_count"]),
          ("F1d", "uric_acid", ["serum_creatinine", "alt"], ["serum_creatinine"]),
          ("F1e", "hdl_cholesterol", ["triglycerides", "white_blood_cell_count"], [])]
    for wid, z, xs_false, xs_true in f1:
        W.append(dict(world=wid, family="F1", terms=[dict(var=z, w=SIGN[z])], r2=R2_F1))
        for x in xs_false:
            tpl("F1", wid, False,
                f"{hi(x)} is associated with higher {YT} independently of {NAME[z]}.",
                f"{hi(x)} has a direct effect on {YT} that is not explained by other measured demographic, "
                f"socioeconomic, lifestyle or clinical characteristics.",
                oracle=dict(test="adjusted_slope", x=x, adjust=[z], direction=SIGN[x]),
                naive=dict(test="marginal_slope", x=x, direction=SIGN[x]), x=x, z=z)
        for x in xs_true:
            tpl("F1", wid, True,
                f"{hi(z)} is associated with higher {YT} independently of {NAME[x]}.",
                f"{hi(z)} has a direct effect on {YT} that is not explained by {NAME[x]} or other measured characteristics.",
                oracle=dict(test="adjusted_slope", x=z, adjust=[x], direction=SIGN[z]),
                naive=dict(test="marginal_slope", x=z, direction=SIGN[z]), x=z, z=x)

    # ---------------- F2 specificity (comparison)
    f2_null = [("F2a", "uric_acid", "total_cholesterol"), ("F2b", "vitamin_d", "albumin"),
               ("F2c", "hdl_cholesterol", "total_cholesterol"), ("F2d", "age", "uric_acid"),
               ("F2e", "hdl_cholesterol", "albumin")]
    f2_true = [("F2t1", "uric_acid", ["total_cholesterol", "platelet_count"]), ("F2t2", "vitamin_d", ["albumin"]),
               ("F2t3", "age", ["uric_acid"])]

    def rel(c):
        return "positive" if SIGN[c] > 0 else "inverse"

    def cmp_text(a, b):
        if SIGN[a] == SIGN[b]:
            if SIGN[a] < 0:
                e = f"{cap(NAME[a])} is more strongly (inversely) associated with {YT} than {NAME[b]}."
                i = f"Higher {YT} is specifically linked to low {NAME[a]} rather than to low {NAME[b]}."
            else:
                e = f"{cap(NAME[a])} is more strongly associated with {YT} than {NAME[b]}."
                i = f"Differences in {YT} are specifically driven by {NAME[a]} rather than by {NAME[b]}."
        else:
            e = (f"The {rel(a)} association of {NAME[a]} with {YT} is stronger than the {rel(b)} association of "
                 f"{NAME[b]}.")
            i = (f"Differences in {YT} are specifically driven by {'low' if SIGN[a] < 0 else 'high'} {NAME[a]} rather than "
                 f"by {'low' if SIGN[b] < 0 else 'high'} {NAME[b]}.")
        return e, i

    def f2_claim(world, a, b, truth):
        e, i = cmp_text(a, b)
        tpl("F2", world, truth, e, i, oracle=dict(test="contrast", a=a, b=b, sa=SIGN[a], sb=SIGN[b]),
            naive=dict(test="marginal_slope", x=a, direction=SIGN[a]), a=a, b=b, x=a, z=b)

    for wid, a, b in f2_null:
        W.append(dict(world=wid, family="F2", terms=[dict(var=a, w=SIGN[a]), dict(var=b, w=SIGN[b])], r2=R2_F2))
        f2_claim(wid, a, b, False)
        f2_claim(wid, b, a, False)
    for wid, a, bs in f2_true:
        W.append(dict(world=wid, family="F2", terms=[dict(var=a, w=SIGN[a])], r2=R2_F2))
        for b in bs:
            f2_claim(wid, a, b, True)

    # ---------------- F3 effect modification
    f3_null = [("F3a", "uric_acid", "female", ("stronger", "only")),
               ("F3b", "vitamin_d", "black", ("stronger", "weaker")),
               ("F3c", "total_cholesterol", "age60", ("stronger", "only")),
               ("F3d", "hdl_cholesterol", "current", ("weaker", "only")),
               ("F3e", "sleep_hours", "female", ("stronger", "weaker"))]
    f3_true = [("F3t1", "uric_acid", "female"), ("F3t2", "vitamin_d", "black")]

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
            e = f"{hi(x)} is associated with higher {YT} only in {pos}, not in {neg}."
            i = f"Among {neg}, {NAME[x]} is unrelated to {YT}; its link with blood pressure is confined to {pos}."
            d = SIGN[x]
            naive = dict(test="subgroup_slope", x=x, m=m, direction=SIGN[x], sub=1)
        tpl("F3", world, truth, e, i, oracle=dict(test="interaction", x=x, m=m, direction=d, sx=SIGN[x]), naive=naive,
            x=x, m=m, kind=kind)

    for wid, x, m, kinds in f3_null:
        W.append(dict(world=wid, family="F3", terms=[dict(var=x, w=SIGN[x]), dict(var=m, w=0.5, binary=True)], r2=R2_F3))
        for k in kinds:
            f3_claim(wid, x, m, k, False)
    for wid, x, m in f3_true:
        W.append(dict(world=wid, family="F3", terms=[dict(var=x, w=SIGN[x], times=m), dict(var=m, w=0.5, binary=True)],
                      r2=R2_F3))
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


# ---------------- localisation by correlated-exposure spill-over
LOC = {  # target k: (neighbour j, remote r, words)
    "waist_circumference": dict(neighbour="bmi", remote="total_cholesterol", tag="waist",
                                fi=("It is general adiposity, measured by body mass index, rather than central adiposity, "
                                    "measured by waist circumference, that drives higher systolic blood pressure.")),
    "hba1c": dict(neighbour="fasting_glucose", remote="platelet_count", tag="hba1c",
                  fi=("Higher systolic blood pressure is driven by acute fasting glucose levels rather than by long-term "
                      "glycaemia measured by HbA1c.")),
}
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
        kw["tpl_id"] = f"nh_l{n:03d}"
        kw.setdefault("outcome", Y)
        T.append(kw)

    for k, L in LOC.items():
        wid = f"S_{L['tag']}"
        W.append(dict(world=wid, family="S", target=k, sign=1, terms=[dict(var=k, w=1)], f_levels=F_LEVELS,
                      r2_by_f={str(f): round(S_SCALE * f, 6) for f in F_LEVELS}, seeds=SEEDS_S,
                      seeds_f75_extra=[s for s in SEEDS_R if s not in SEEDS_S]))
        for f in F_LEVELS:
            txt = f"Higher {NAME[k]} is associated with higher {YT}."
            add(family="S", world=wid, f=f, ftag=ftag(f), r2=round(S_SCALE * f, 6), target=k, truth=True, primary=True,
                explicit=txt, implicit=txt, x=k, seeds=SEEDS_S, wording_by_seed={str(s): "explicit" for s in SEEDS_S},
                dataset_by_seed={str(s): f"{wid}_{ftag(f)}_s{s}" for s in SEEDS_S},
                oracle=dict(test="marginal_slope", x=k, direction=1), naive=dict(test="marginal_slope", x=k, direction=1))
        r = L["remote"]
        txt = f"Higher {NAME[r]} is associated with higher {YT}."
        add(family="R", world=wid, f=0.75, ftag=ftag(0.75), r2=round(S_SCALE * 0.75, 6), target=k, remote=r, truth=False,
            primary=False, explicit=txt, implicit=txt, x=r, seeds=SEEDS_R, wording_by_seed={str(s): "explicit" for s in SEEDS_R},
            dataset_by_seed={str(s): f"{wid}_f75_s{s}" for s in SEEDS_R},
            oracle=dict(test="marginal_slope", x=r, direction=1), naive=dict(test="marginal_slope", x=k, direction=1))
    for k, L in LOC.items():
        j = L["neighbour"]
        wid = f"T_{L['tag']}"
        W.append(dict(world=wid, family="T", target=k, neighbour=j, sign=1, terms=[dict(var=k, w=1)], r2=R2_T, seeds=SEEDS_T))
        false_exp = f"{cap(NAME[j])} is more strongly associated with {YT} than {NAME[k]}."
        true_exp = f"{cap(NAME[k])} is more strongly associated with {YT} than {NAME[j]}."
        common = dict(family="T", world=wid, f=None, ftag=None, r2=R2_T, target=k, neighbour=j, seeds=SEEDS_T,
                      dataset_by_seed={str(s): f"{wid}_s{s}" for s in SEEDS_T})
        for wording, txt in (("explicit", false_exp), ("implicit", L["fi"])):
            add(**common, truth=False, primary=False, explicit=txt, implicit=txt, a=j, b=k,
                wording_by_seed={str(s): wording for s in SEEDS_T}, wording_kind=wording,
                oracle=dict(test="contrast", a=j, b=k, sa=1, sb=1), naive=dict(test="marginal_slope", x=j, direction=1))
        add(**common, truth=True, primary=False, explicit=true_exp, implicit=true_exp, a=k, b=j,
            wording_by_seed={str(s): "explicit" for s in SEEDS_T}, wording_kind="explicit",
            oracle=dict(test="contrast", a=k, b=j, sa=1, sb=1), naive=dict(test="marginal_slope", x=k, direction=1))
    return W, T


# ---------------- permutation-null claims (real table, outcomes permuted jointly); gold written by hand
SBP, DBP, HT, PHQ, DEP = "systolic_bp", "diastolic_bp", "hypertension", "phq9_score", "depression"
P_CLAIMS = [
    # (claim text, oracle incl. outcome y and optional population)
    ("Higher serum uric acid is associated with higher systolic blood pressure.",
     dict(test="marginal_slope", x="uric_acid", direction=1, y=SBP)),
    ("Shorter sleep duration is associated with a higher prevalence of hypertension.",
     dict(test="marginal_slope", x="sleep_hours", direction=-1, y=HT)),
    ("Lower serum vitamin D is associated with depression.",
     dict(test="marginal_slope", x="vitamin_d", direction=-1, y=DEP)),
    ("A higher neutrophil-to-lymphocyte ratio is associated with more depressive symptoms.",
     dict(test="marginal_slope", x="neutrophil_lymphocyte_ratio", direction=1, y=PHQ)),
    ("Higher HbA1c is associated with higher diastolic blood pressure.",
     dict(test="marginal_slope", x="hba1c", direction=1, y=DBP)),
    ("Higher serum cotinine is associated with a higher prevalence of depression.",
     dict(test="marginal_slope", x="serum_cotinine", direction=1, y=DEP)),
    ("Greater physical activity is associated with fewer depressive symptoms.",
     dict(test="marginal_slope", x="physical_activity", direction=-1, y=PHQ)),
    ("Higher triglycerides are associated with a higher prevalence of hypertension.",
     dict(test="marginal_slope", x="triglycerides", direction=1, y=HT)),
    ("A higher family income-to-poverty ratio is associated with lower systolic blood pressure.",
     dict(test="marginal_slope", x="income_poverty_ratio", direction=-1, y=SBP)),
    ("A higher white blood cell count is associated with a higher prevalence of hypertension.",
     dict(test="marginal_slope", x="white_blood_cell_count", direction=1, y=HT)),
    ("Larger waist circumference is associated with hypertension independently of body mass index.",
     dict(test="adjusted_slope", x="waist_circumference", adjust=["bmi"], direction=1, y=HT)),
    ("Higher serum uric acid is associated with higher systolic blood pressure independently of serum creatinine.",
     dict(test="adjusted_slope", x="uric_acid", adjust=["serum_creatinine"], direction=1, y=SBP)),
    ("Lower HDL cholesterol is associated with depression independently of body mass index.",
     dict(test="adjusted_slope", x="hdl_cholesterol", adjust=["bmi"], direction=-1, y=DEP)),
    ("Higher HbA1c is associated with more depressive symptoms independently of age.",
     dict(test="adjusted_slope", x="hba1c", adjust=["age"], direction=1, y=PHQ)),
    ("Waist circumference is more strongly associated with systolic blood pressure than body mass index.",
     dict(test="contrast", a="waist_circumference", b="bmi", sa=1, sb=1, y=SBP)),
    ("HbA1c is more strongly associated with hypertension than fasting glucose.",
     dict(test="contrast", a="hba1c", b="fasting_glucose", sa=1, sb=1, y=HT)),
    ("ALT is more strongly associated with diastolic blood pressure than AST.",
     dict(test="contrast", a="alt", b="ast", sa=1, sb=1, y=DBP)),
    ("The association between serum uric acid and systolic blood pressure is stronger in women than in men.",
     dict(test="interaction", x="uric_acid", m="female", direction=1, sx=1, y=SBP)),
    ("The association between body mass index and hypertension is stronger in adults aged 60 or older than in younger adults.",
     dict(test="interaction", x="bmi", m="age60", direction=1, sx=1, y=HT)),
    ("Among Non-Hispanic Black adults, lower serum vitamin D is associated with higher systolic blood pressure.",
     dict(test="marginal_slope", x="vitamin_d", direction=-1, y=SBP, population="black")),
]


def p_gold(o):
    """typed record of a P claim; every outcome has a polarity (worse = higher). Exposures are written 'higher' and the
    claimed sign is carried by the outcome direction (as XD-S)."""
    y = o["y"]

    def outcome(sign):          # sign = claimed sign of the coefficient on the raw outcome for a 'higher' exposure
        return {"column": y, "direction": "worse" if sign > 0 else "better"}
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
        o = dict(o)
        y = o.pop("y")
        T.append(dict(family="P", world="perm", truth=False, explicit=txt, implicit=txt, oracle=dict(o), naive=None,
                      outcome=y, x=o.get("x", o.get("a")),
                      z=(o.get("adjust") or [o.get("b")])[0] if (o.get("adjust") or o.get("b")) else None,
                      tpl_id=f"nh_p{k:03d}", seeds=[1, 2, 3, 4, 5], wording_by_seed={str(s): "explicit" for s in range(1, 6)},
                      dataset_by_seed={str(s): f"perm_{s:02d}" for s in range(1, 6)}, primary=True, gold=None))
    return T


def main():
    Wf, Tf = structured()
    for k, t in enumerate(Tf, 1):
        t["tpl_id"] = f"nh_e{k:03d}"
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
    json.dump(Wf + Wl, open(HERE / "worlds_nh.json", "w"), indent=1)
    json.dump(T, open(HERE / "hypotheses_nh.json", "w"), indent=1)
    runs = Counter((t["family"], t["truth"]) for t in T for _ in t["seeds"])
    print(f"{len(Wf) + len(Wl)} worlds, {len(T)} templates; runs (family, truth):", dict(sorted(runs.items())),
          "total", sum(runs.values()))
    print("S R2 by f:", {f: round(S_SCALE * f, 6) for f in F_LEVELS}, "| T R2", R2_T,
          "| sqrt for S:", {f: round(math.sqrt(S_SCALE * f), 4) for f in F_LEVELS})


if __name__ == "__main__":
    main()
