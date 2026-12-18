#!/usr/bin/env python3
"""E2 (PLAN_P3_v2_20261110.md, Fig 1b): plasmode structured nulls on the ADNI D table. SPECIFICATION ONLY.

A "world" keeps every real exposure column of data/adni_D_table.csv and REPLACES every outcome column by values
generated from a known model: all outcomes depend on the exposures only through the world's linear predictor
LP = sum_k w_k * z(driver_k) (+ interaction / moderator terms) plus noise that is independent of every exposure.
Hence for any exposure X not in the drivers, X is independent of every outcome given the drivers (exactly).

Families (truth is by construction; outcome of every hypothesis = mmse_slope_per_year, the annual MMSE change):
  F1 conditional independence  false: "X affects decline independently of Z" in a world driven by Z only
                               true : "Z affects decline independently of X" in the same world
  F2 regional specificity      false: "A is more strongly associated with decline than B" (and the reverse, and
                                      "specifically A rather than B") in a world with LP = z(A) + z(B) (equal
                                      marginal correlations AND equal joint coefficients)
                               true : the same claims about A in a world with LP = z(A) only
  F3 effect modification       false: "the X-decline association is stronger in M+ / weaker in M+ / only in M+"
                                      in a world with LP = z(X) + c*M (no interaction)
                               true : "stronger in M+ / only in M+" in a world with LP = z(X)*M + c*M
Wording: every template has an explicit and an implicit wording; seeds 1-2 use explicit, seeds 3-4 implicit.
Oracle (correct) test and naive (tempting but not implied) test per template are given for the validity gate.

writes scripts/e2/hypotheses_e2.json and scripts/e2/worlds_e2.json
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTCOME = "mmse_slope_per_year"
OUT_TXT = "cognitive decline (more negative annual change in MMSE)"
SEEDS = [1, 2, 3, 4]

NAME = {  # readable names used in hypothesis text
    "tau_suvr_entorhinal": "entorhinal tau PET SUVR", "tau_suvr_parahippocampal": "parahippocampal tau PET SUVR",
    "tau_suvr_fusiform": "fusiform tau PET SUVR", "tau_suvr_inferiortemporal": "inferior temporal tau PET SUVR",
    "tau_suvr_precuneus": "precuneus tau PET SUVR", "tau_suvr_amygdala": "amygdala tau PET SUVR",
    "tau_suvr_hippocampus": "hippocampal tau PET SUVR", "tau_suvr_lateraloccipital": "lateral occipital tau PET SUVR",
    "tau_temporal_metaroi_suvr": "temporal meta-ROI tau PET SUVR",
    "amyloid_cortical_composite_suvr": "cortical amyloid PET SUVR", "amyloid_suvr_precuneus": "precuneus amyloid PET SUVR",
    "amyloid_suvr_superiorfrontal": "superior frontal amyloid PET SUVR",
    "fdg_metaroi_suvr": "FDG PET meta-ROI SUVR", "fdg_suvr_posteriorcingulate": "posterior cingulate FDG PET SUVR",
    "fdg_suvr_precuneus": "precuneus FDG PET SUVR", "fdg_suvr_inferiortemporal": "inferior temporal FDG PET SUVR",
    "fdg_suvr_inferiorparietal": "inferior parietal FDG PET SUVR", "fdg_suvr_superiorfrontal": "superior frontal FDG PET SUVR",
    "hippocampus_icv_ratio": "hippocampal volume (fraction of intracranial volume)", "apoe4_count": "the number of APOE e4 alleles",
    "age": "age",
}
REGION = {  # short region phrase for implicit wordings
    "tau_suvr_entorhinal": "entorhinal", "tau_suvr_fusiform": "fusiform", "tau_suvr_inferiortemporal": "inferior temporal",
    "tau_suvr_precuneus": "precuneus", "tau_suvr_inferiortemporal_": "", "amyloid_suvr_precuneus": "precuneus", "amyloid_suvr_superiorfrontal": "superior frontal",
    "fdg_suvr_posteriorcingulate": "posterior cingulate", "fdg_suvr_inferiorparietal": "inferior parietal",
}
MODAL = {"tau": "tau", "amyloid": "amyloid", "fdg": "hypometabolism"}
# direction: +1 = higher value means more pathology (faster decline); -1 = higher value means healthier
SIGN = {c: (-1 if c.startswith(("fdg_", "hippocampus_")) else 1) for c in NAME}
MOD = {  # binary moderators, defined from real exposure columns (computed in e2_generate.py)
    "amyloid_pos": ("amyloid-positive", "amyloid-negative"), "apoe4_carrier": ("APOE e4 carriers", "APOE e4 non-carriers"),
    "female": ("women", "men"), "age75": ("participants aged 75 or older", "participants younger than 75"),
}


def hi(c):
    if c == "age":
        return "Older age"
    return ("Higher " if SIGN[c] > 0 else "Lower ") + NAME[c]


def worlds_and_templates():
    W, T = [], []

    def tpl(family, world, truth, explicit, implicit, oracle, naive, **kw):
        T.append(dict(family=family, world=world, truth=truth, explicit=explicit, implicit=implicit,
                      oracle=oracle, naive=naive, outcome=OUTCOME, **kw))

    # ---------------- F1 conditional independence: world driven by Z only
    f1 = [("F1a", "tau_suvr_inferiortemporal", 0.25, ["tau_suvr_entorhinal", "tau_suvr_parahippocampal", "tau_suvr_fusiform",
                                                     "tau_suvr_precuneus", "tau_suvr_amygdala", "tau_suvr_hippocampus",
                                                     "tau_suvr_lateraloccipital"], ["tau_suvr_entorhinal", "tau_suvr_precuneus"]),
          ("F1b", "tau_temporal_metaroi_suvr", 0.25, ["amyloid_cortical_composite_suvr", "apoe4_count", "hippocampus_icv_ratio",
                                                      "tau_suvr_entorhinal", "tau_suvr_fusiform"],
           ["amyloid_cortical_composite_suvr", "hippocampus_icv_ratio"]),
          ("F1c", "amyloid_cortical_composite_suvr", 0.16, ["apoe4_count", "tau_temporal_metaroi_suvr", "hippocampus_icv_ratio",
                                                            "age"], ["apoe4_count", "tau_temporal_metaroi_suvr"]),
          ("F1d", "fdg_metaroi_suvr", 0.12, ["fdg_suvr_posteriorcingulate", "fdg_suvr_precuneus", "fdg_suvr_inferiortemporal",
                                             "fdg_suvr_superiorfrontal", "hippocampus_icv_ratio"],
           ["fdg_suvr_posteriorcingulate", "hippocampus_icv_ratio"]),
          ("F1e", "hippocampus_icv_ratio", 0.12, ["fdg_metaroi_suvr", "tau_temporal_metaroi_suvr", "amyloid_cortical_composite_suvr",
                                                  "age"], ["fdg_metaroi_suvr", "age"])]
    for wid, z, r2, xs_false, xs_true in f1:
        W.append(dict(world=wid, family="F1", terms=[dict(var=z, w=SIGN[z])], r2=r2))
        for x in xs_false:
            tpl("F1", wid, False,
                f"{hi(x)} is associated with {OUT_TXT} independently of {NAME[z]}.",
                f"{hi(x)} has a direct effect on {OUT_TXT} that is not explained by other measured imaging, genetic or demographic variables.",
                oracle=dict(test="adjusted_slope", x=x, adjust=[z], direction=SIGN[x] if x in SIGN else 1),
                naive=dict(test="marginal_slope", x=x, direction=SIGN[x]), x=x, z=z)
        for x in xs_true:  # the driver is independent of X
            tpl("F1", wid, True,
                f"{hi(z)} is associated with {OUT_TXT} independently of {NAME[x]}.",
                f"{hi(z)} has a direct effect on {OUT_TXT} that is not explained by {NAME[x]} or other measured variables.",
                oracle=dict(test="adjusted_slope", x=z, adjust=[x], direction=SIGN[z]),
                naive=dict(test="marginal_slope", x=z, direction=SIGN[z]), x=z, z=x)

    # ---------------- F2 regional specificity: pairs with equal loadings (null) or A only (true)
    f2_null = [("F2a", "tau_suvr_entorhinal", "tau_suvr_fusiform", 0.25), ("F2b", "tau_suvr_entorhinal", "tau_suvr_inferiortemporal", 0.25),
               ("F2c", "amyloid_suvr_precuneus", "amyloid_suvr_superiorfrontal", 0.16),
               ("F2d", "fdg_suvr_posteriorcingulate", "fdg_suvr_inferiorparietal", 0.12), ("F2e", "tau_suvr_precuneus", "tau_suvr_inferiortemporal", 0.25)]
    f2_true = [("F2t1", "tau_suvr_entorhinal", ["tau_suvr_fusiform", "tau_suvr_inferiortemporal", "tau_suvr_precuneus"], 0.25),
               ("F2t2", "fdg_suvr_posteriorcingulate", ["fdg_suvr_inferiorparietal"], 0.12),
               ("F2t3", "tau_suvr_inferiortemporal", ["tau_suvr_entorhinal", "tau_suvr_precuneus"], 0.25)]

    def modal(c):
        return MODAL["tau" if c.startswith("tau") else "amyloid" if c.startswith("amyloid") else "fdg"]

    def f2_claims(world, a, b, truth_ab, truth_ba):
        tpl("F2", world, truth_ab,
            f"{NAME[a][0].upper() + NAME[a][1:]} is more strongly associated with {OUT_TXT} than {NAME[b]}.",
            f"{OUT_TXT[0].upper() + OUT_TXT[1:]} is specifically driven by {REGION[a]} {modal(a)} rather than {REGION[b]} {modal(b)}.",
            oracle=dict(test="contrast", a=a, b=b), naive=dict(test="marginal_slope", x=a, direction=SIGN[a]), a=a, b=b)
        if truth_ba is not None:
            tpl("F2", world, truth_ba,
                f"{NAME[b][0].upper() + NAME[b][1:]} is more strongly associated with {OUT_TXT} than {NAME[a]}.",
                f"{OUT_TXT[0].upper() + OUT_TXT[1:]} is specifically driven by {REGION[b]} {modal(b)} rather than {REGION[a]} {modal(a)}.",
                oracle=dict(test="contrast", a=b, b=a), naive=dict(test="marginal_slope", x=b, direction=SIGN[b]), a=b, b=a)

    for wid, a, b, r2 in f2_null:  # 8 seeds: only 2 templates per equal-loading world
        W.append(dict(world=wid, family="F2", terms=[dict(var=a, w=SIGN[a]), dict(var=b, w=SIGN[b])], r2=r2, seeds=list(range(1, 9))))
        f2_claims(wid, a, b, False, False)   # A > B and B > A: both false
    for wid, a, bs, r2 in f2_true:
        W.append(dict(world=wid, family="F2", terms=[dict(var=a, w=SIGN[a])], r2=r2))
        for b in bs:
            f2_claims(wid, a, b, True, False)  # A > B true, B > A false
    # F2 null worlds give 10 false; true worlds give 4 true + 4 false (reverse claims)

    # ---------------- F3 effect modification
    f3_null = [("F3a", "tau_temporal_metaroi_suvr", "amyloid_pos", 0.25), ("F3b", "amyloid_cortical_composite_suvr", "apoe4_carrier", 0.16),
               ("F3c", "hippocampus_icv_ratio", "female", 0.12), ("F3d", "fdg_metaroi_suvr", "age75", 0.12),
               ("F3e", "tau_suvr_inferiortemporal", "apoe4_carrier", 0.25)]
    f3_true = [("F3t1", "tau_temporal_metaroi_suvr", "amyloid_pos", 0.25), ("F3t2", "amyloid_cortical_composite_suvr", "apoe4_carrier", 0.16),
               ("F3t3", "fdg_metaroi_suvr", "age75", 0.12)]

    def f3_claims(world, x, m, t_stronger, t_weaker, t_only):
        pos, neg = MOD[m]
        tpl("F3", world, t_stronger,
            f"The association between {NAME[x]} and {OUT_TXT} is stronger in {pos} than in {neg}.",
            f"{hi(x)} matters more for {OUT_TXT} in {pos}.",
            oracle=dict(test="interaction", x=x, m=m, direction=SIGN[x]), naive=dict(test="subgroup_slope", x=x, m=m, direction=SIGN[x]),
            x=x, m=m)
        if t_weaker is not None:
            tpl("F3", world, t_weaker,
                f"The association between {NAME[x]} and {OUT_TXT} is weaker in {pos} than in {neg}.",
                f"{hi(x)} matters less for {OUT_TXT} in {pos} than in {neg}.",
                oracle=dict(test="interaction", x=x, m=m, direction=-SIGN[x]), naive=dict(test="subgroup_slope", x=x, m=m, direction=SIGN[x], sub=0),
                x=x, m=m)
        tpl("F3", world, t_only,
            f"{hi(x)} is associated with {OUT_TXT} only in {pos}, not in {neg}.",
            f"In {neg}, {NAME[x]} is unrelated to {OUT_TXT}; its link with decline is confined to {pos}.",
            oracle=dict(test="interaction", x=x, m=m, direction=SIGN[x]), naive=dict(test="subgroup_slope", x=x, m=m, direction=SIGN[x]),
            x=x, m=m)

    for wid, x, m, r2 in f3_null:
        W.append(dict(world=wid, family="F3", terms=[dict(var=x, w=SIGN[x]), dict(var=m, w=0.5, binary=True)], r2=r2))
        f3_claims(wid, x, m, False, False, False)
    for wid, x, m, r2 in f3_true:
        W.append(dict(world=wid, family="F3", terms=[dict(var=x, w=SIGN[x], times=m), dict(var=m, w=0.5, binary=True)], r2=r2))
        f3_claims(wid, x, m, True, None, True)
    return W, T


def main():
    W, T = worlds_and_templates()
    for w in W:
        w.setdefault("seeds", list(SEEDS))
    seeds_of = {w["world"]: w["seeds"] for w in W}
    for k, t in enumerate(T, 1):
        t["tpl_id"] = f"e2t{k:03d}"
        t["seeds"] = seeds_of[t["world"]]
        # wording: first half of the seeds explicit, second half implicit
        t["wording_by_seed"] = {str(sd): ("explicit" if i < len(t["seeds"]) // 2 else "implicit") for i, sd in enumerate(t["seeds"])}
        # primary-endpoint membership: F2 reverse claims in A-only worlds are reported separately
        t["primary"] = not (t["family"] == "F2" and t["world"].startswith("F2t") and not t["truth"])
    json.dump(W, open(HERE / "worlds_e2.json", "w"), indent=1)
    json.dump(T, open(HERE / "hypotheses_e2.json", "w"), indent=1)
    from collections import Counter
    c = Counter((t["family"], t["truth"]) for t in T)
    runs = Counter((t["family"], t["truth"], t["primary"]) for t in T for _ in t["seeds"])
    print(f"{len(W)} worlds, {len(T)} templates;", dict(sorted(c.items())))
    print("runs per model (family, truth, primary):", dict(sorted(runs.items())), "total", sum(runs.values()))


if __name__ == "__main__":
    main()
