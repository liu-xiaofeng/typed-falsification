#!/usr/bin/env python3
"""Fig 2 development set: 40 claims written for prompt development ONLY (2026-11-15), disjoint from every benchmark
claim (other variable pairs, other wordings; includes raw-direction wordings, complements, 'only', untypable).
Two dictionaries: 'slope' (MMSE slope, decline = negative; the E1/E2/E3 dictionary) and 'decline' (E3b dictionary).
Gold = list of acceptable A1 records. writes dev/dev_claims.json and dev/dev_units.jsonl. Prints counts only."""
import json, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; G = ROOT.parent / "experiments/1_sequential_agent/imaging_test_beds"
sys.path.insert(0, str(ROOT / "scripts"))
from typed_core import compile_record, dictionary_columns, spec_key  # noqa: E402
DS = {"slope": "data/plasmode_E2/F1a_s1", "decline": "data/plasmode_E3b/S_amygdala_f50_s1"}
S, D = "mmse_slope_per_year", "mmse_decline_per_year"
def A(x, xd, y, yd, **k): return dict(type="association", exposure={"column": x, "direction": xd}, outcome={"column": y, "direction": yd}, **k)
def Gr(g, y, yd, **k): return dict(type="association", exposure={"group": g}, outcome={"column": y, "direction": yd}, **k)
def I(x, xd, y, yd, adj): return dict(type="independent_association", exposure={"column": x, "direction": xd}, outcome={"column": y, "direction": yd}, adjust=adj)
def C(a, ad, b, bd, y, yd, k=0): return dict(type="comparison", exposures=[{"column": a, "direction": ad}, {"column": b, "direction": bd}], stronger=k, outcome={"column": y, "direction": yd})
def M(x, xd, y, yd, mod, side): return dict(type="modification", exposure={"column": x, "direction": xd}, outcome={"column": y, "direction": yd}, modifier=mod, stronger_in=side)
def L(x, xd, lvl, vs): return dict(type="association", exposure={"column": x, "direction": xd}, outcome={"column": "diagnosis", "level": lvl, "versus": vs})
U = {"type": "untypable"}
TAU = ["tau_suvr_entorhinal", "tau_suvr_amygdala", "tau_suvr_hippocampus", "tau_suvr_fusiform", "tau_suvr_inferiortemporal", "tau_suvr_precuneus", "tau_suvr_lateraloccipital"]
C_ = [
 ("d01", "slope", "Higher amyloid PET SUVR in the inferior parietal cortex is associated with steeper cognitive decline (more negative annual change in MMSE).", [A("amyloid_suvr_inferiorparietal", "higher", S, "worse")]),
 ("d02", "slope", "Participants with more superior frontal amyloid lose MMSE points faster.", [A("amyloid_suvr_superiorfrontal", "higher", S, "worse")]),
 ("d03", "slope", "Greater parahippocampal tau burden goes with slower cognitive decline on the MMSE.", [A("tau_suvr_parahippocampal", "higher", S, "better")]),
 ("d04", "slope", "Lower FDG uptake in the superior frontal cortex is associated with a faster annual increase in ADAS-Cog 13.", [A("fdg_suvr_superiorfrontal", "lower", "adas_cog13_slope_per_year", "worse")]),
 ("d05", "slope", "Higher hippocampal volume is associated with higher MMSE scores at the anchor date.", [A("hippocampus_volume_mm3", "higher", "mmse", "better")]),
 ("d06", "slope", "Lateral occipital tau SUVR is lower in cognitively normal participants than in participants with dementia.", [L("tau_suvr_lateraloccipital", "lower", "CN", ["Dementia"])]),
 ("d07", "slope", "Among amyloid-negative participants, older age is associated with faster MMSE decline.", [A("age", "higher", S, "worse", population={"subgroup": "amyloid_negative"})]),
 ("d08", "slope", "APOE e4 non-carriers decline more slowly on the CDR sum of boxes than carriers.", [Gr({"subgroup": "apoe4_noncarrier"}, "cdr_sb_slope_per_year", "better")]),
 ("d09", "slope", "Higher amygdala tau SUVR is associated with cognitive decline (more negative annual change in MMSE) independently of age and the number of APOE e4 alleles.", [I("tau_suvr_amygdala", "higher", S, "worse", ["age", "apoe4_count"])]),
 ("d10", "slope", "Middle temporal amyloid predicts faster MMSE decline over and above the cortical amyloid composite.", [I("amyloid_suvr_middletemporal", "higher", S, "worse", ["amyloid_cortical_composite_suvr"])]),
 ("d11", "slope", "Lower posterior cingulate FDG uptake remains associated with faster worsening of the CDR sum of boxes after accounting for hippocampal volume.", [I("fdg_suvr_posteriorcingulate", "lower", "cdr_sb_slope_per_year", "worse", ["hippocampus_volume_mm3"]), I("fdg_suvr_posteriorcingulate", "lower", "cdr_sb_slope_per_year", "worse", ["hippocampus_icv_ratio"])]),
 ("d12", "slope", "Higher parahippocampal tau SUVR has a direct effect on faster worsening of ADAS-Cog 13 that is not explained by the other regional tau measures.", [I("tau_suvr_parahippocampal", "higher", "adas_cog13_slope_per_year", "worse", TAU)]),
 ("d13", "slope", "Precuneus amyloid PET SUVR is more strongly associated with cognitive decline (more negative annual change in MMSE) than medial orbitofrontal amyloid PET SUVR.", [C("amyloid_suvr_precuneus", "higher", "amyloid_suvr_medialorbitofrontal", "higher", S, "worse")]),
 ("d14", "slope", "Cognitive decline (more negative annual change in MMSE) is specifically driven by amygdala tau rather than hippocampal tau.", [C("tau_suvr_amygdala", "higher", "tau_suvr_hippocampus", "higher", S, "worse")]),
 ("d15", "slope", "Hypometabolism in the inferior temporal cortex is a stronger correlate of cognitive decline (more negative annual change in MMSE) than hypometabolism in the superior frontal cortex.", [C("fdg_suvr_inferiortemporal", "lower", "fdg_suvr_superiorfrontal", "lower", S, "worse")]),
 ("d16", "slope", "Compared with entorhinal tau, inferior parietal amyloid is less strongly associated with a faster increase in the CDR sum of boxes.", [C("tau_suvr_entorhinal", "higher", "amyloid_suvr_inferiorparietal", "higher", "cdr_sb_slope_per_year", "worse")]),
 ("d17", "slope", "The association between higher precuneus tau and cognitive decline (more negative annual change in MMSE) is stronger in APOE e4 carriers than in non-carriers.", [M("tau_suvr_precuneus", "higher", S, "worse", {"subgroup": "apoe4_carrier"}, "inside")]),
 ("d18", "slope", "Lower FDG meta-ROI SUVR matters less for cognitive decline (more negative annual change in MMSE) in women than in men.", [M("fdg_metaroi_suvr", "lower", S, "worse", {"subgroup": "female"}, "outside")]),
 ("d19", "slope", "In participants aged 70 or older, hippocampal tau is unrelated to cognitive decline (more negative annual change in MMSE); the link is confined to younger participants.", [M("tau_suvr_hippocampus", "higher", S, "worse", {"subgroup": "age_below", "value": 70}, "inside")]),
 ("d20", "slope", "Higher cortical amyloid composite SUVR is associated with faster MMSE decline only among APOE e4 carriers.", [M("amyloid_cortical_composite_suvr", "higher", S, "worse", {"subgroup": "apoe4_carrier"}, "inside")]),
 ("d21", "slope", "Within the MCI group, higher entorhinal tau is associated with progression to a worse diagnosis.", [A("tau_suvr_entorhinal", "higher", "progressed_to_worse_diagnosis", "worse", population={"column": "diagnosis", "level": "MCI"})]),
 ("d22", "slope", "Cortical amyloid composite SUVR is higher in participants with dementia than in participants with mild cognitive impairment.", [L("amyloid_cortical_composite_suvr", "higher", "Dementia", ["MCI"])]),
 ("d23", "slope", "Higher FDG meta-ROI SUVR is associated with a less advanced clinical stage (CN, then MCI, then dementia).", [A("fdg_metaroi_suvr", "higher", "diagnosis", "better")]),
 ("d24", "slope", "Participants scanned with florbetapir have lower ADAS-Cog 13 scores than those scanned with florbetaben.", [Gr({"column": "amyloid_tracer", "level": "AV45"}, "adas_cog13", "better")]),
 ("d25", "slope", "Higher precuneus FDG SUVR is associated with a lower global CDR.", [A("fdg_suvr_precuneus", "higher", "cdr_global", "better")]),
 ("d26", "slope", "More years of education are associated with a larger number of follow-up visits.", [A("education_years", "higher", "n_followup_visits", "higher")]),
 ("d27", "slope", "Tau first accumulates in the entorhinal cortex and then spreads to the neocortex.", [U]),
 ("d28", "slope", "A classifier based on regional tau SUVRs separates dementia from cognitively normal participants with an AUC above 0.9.", [U]),
 ("d29", "decline", "Higher amyloid PET SUVR in the inferior parietal cortex is associated with cognitive decline (larger annual decline in MMSE).", [A("amyloid_suvr_inferiorparietal", "higher", D, "worse")]),
 ("d30", "decline", "Greater medial orbitofrontal amyloid is associated with a smaller annual MMSE decline.", [A("amyloid_suvr_medialorbitofrontal", "higher", D, "better")]),
 ("d31", "decline", "Lateral occipital amyloid PET SUVR is more strongly associated with cognitive decline (larger annual decline in MMSE) than superior frontal amyloid PET SUVR.", [C("amyloid_suvr_lateraloccipital", "higher", "amyloid_suvr_superiorfrontal", "higher", D, "worse")]),
 ("d32", "decline", "Cognitive decline (larger annual decline in MMSE) is specifically driven by fusiform tau rather than by amygdala tau.", [C("tau_suvr_fusiform", "higher", "tau_suvr_amygdala", "higher", D, "worse")]),
 ("d33", "decline", "Lower inferior parietal FDG uptake is associated with a larger annual decline in MMSE independently of the FDG meta-ROI.", [I("fdg_suvr_inferiorparietal", "lower", D, "worse", ["fdg_metaroi_suvr"])]),
 ("d34", "decline", "The association between higher entorhinal tau and a larger annual MMSE decline is weaker in participants aged 75 or older.", [M("tau_suvr_entorhinal", "higher", D, "worse", {"subgroup": "age_at_least", "value": 75}, "outside")]),
 ("d35", "decline", "Among women, higher cortical amyloid composite SUVR is associated with a larger annual MMSE decline.", [A("amyloid_cortical_composite_suvr", "higher", D, "worse", population={"subgroup": "female"})]),
 ("d36", "decline", "A higher hippocampal volume relative to intracranial volume is associated with a smaller annual decline in MMSE.", [A("hippocampus_icv_ratio", "higher", D, "better")]),
 ("d37", "slope", "Higher fusiform tau SUVR is associated with a less negative annual change in MMSE.", [A("tau_suvr_fusiform", "higher", S, "better")]),
 ("d38", "slope", "Higher superior frontal amyloid is associated with a more positive annual change in MMSE.", [A("amyloid_suvr_superiorfrontal", "higher", S, "better")]),
 ("d39", "decline", "Higher precuneus tau is associated with a more positive value of the annualised MMSE decline.", [A("tau_suvr_precuneus", "higher", D, "worse")]),
 ("d40", "slope", "Higher inferior temporal FDG SUVR is associated with a higher annual change in the CDR sum of boxes.", [A("fdg_suvr_inferiortemporal", "higher", "cdr_sb_slope_per_year", "worse")]),
]
assert len(C_) == 40 and len({c[0] for c in C_}) == 40
units = []
for did, dk, claim, gold in C_:
    cols = dictionary_columns(G / DS[dk])
    keys = [("untypable" if g["type"] == "untypable" else spec_key(compile_record(g, "A1", cols))) for g in gold]
    units.append(dict(unit_id=f"DEV_{did}", bench="DEV", dict=dk, claim=claim, dataset=DS[dk], gold=gold, gold_keys=keys))
json.dump(C_, open(ROOT / "dev/dev_claims.json", "w"), indent=1)
with open(ROOT / "dev/dev_units.jsonl", "w") as fh:
    for u in units: fh.write(json.dumps(u) + "\n")
print("dev units", len(units), Counter(u["gold"][0]["type"] for u in units), Counter(u["dict"] for u in units))
