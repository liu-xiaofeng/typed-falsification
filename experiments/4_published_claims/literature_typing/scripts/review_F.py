#!/usr/bin/env python3
"""§REVIEW-F (A1c prereg): analysis-agent review of the fresh set F, applied IN MEMORY by scripts/assemble_fresh.py
(batch files stay as the annotators wrote them). Decided 2026-11-16 before any typing of F, from the annotators'
notes and the guideline; the corresponding author's instruction for conflicting precedents: unify by precedent.
Rules (written into the prereg §REVIEW-F):
  R-F1 A whole-sample restriction by amyloid status stated in the abstract is prefixed (E4(d)) as that status ->
       population amyloid_positive / amyloid_negative, also when the sample spans several diagnoses (precedents Le259,
       a763, a833, a1592; guideline E4(d) v1 names "amyloid-positive individuals" as a prefixable restriction).
  R-F4 A whole-sample restriction to SEVERAL diagnostic levels ("without dementia", "nondemented", "dementia-free",
       "AD or MCI due to AD") is not prefixed (E4(d) v1: "a sample of several diagnostic groups gets no prefix";
       precedents a563, a782, a1724); non-diagnostic parts of the restriction (age threshold, amyloid status) are.
       This resolves the open UNIFY item of ADJUDICATION_notes (a782 vs a806 / a978 / a996).
  R-F2 R5 applies to predictors co-listed from ONE multivariable model even without "independently" (precedent
       ADJUDICATION_notes: a204, a206); a co-listed predictor without a column makes the claim U-dict (R14 code).
  R-F3 A single-country sample (Japanese, Korean, Chinese, ...) is cohort context, not an ethnic restriction
       (precedents a205, a857) -> no change needed (every F skip citing nationality has another out-of-domain reason).
  R-F5 A gold alternative that cannot vary in its population is removed (progressed_to_worse_diagnosis inside
       Dementia: a1321).
  U2 (§6.2) two stated group values + p -> direction stated (a949).
Public text only."""
import copy

MCOG = ["mmse", "cdr_sb", "adas_cog13"]
FDG_PT = ["fdg_suvr_inferiortemporal", "fdg_suvr_inferiorparietal", "fdg_suvr_precuneus", "fdg_suvr_posteriorcingulate",
          "fdg_suvr_isthmuscingulate", "fdg_metaroi_suvr"]
AMY = "amyloid_cortical_composite_suvr"
A_POS = {"subgroup": "amyloid_positive"}


def assoc(x, y, pop=None):
    r = {"type": "association", "exposure": x, "outcome": y}
    if pop:
        r["population"] = pop
    return r


def col(c, d):
    return {"column": c, "direction": d}


# (a, ref, claim prefix to match) -> action
#   ("drop_prefix", old_prefix, new_prefix)           text edit only (class kept unless "set" given)
#   ("add_prefix", new_prefix)                         text edit + population added to every T gold record
#   ("set", {fields})                                  replace fields
CHANGES = []


def ch(a, ref, start, rule, **kw):
    CHANGES.append(dict(a=a, ref=ref, start=start, rule=rule, **kw))


# ---- R-F4: diagnostic-span prefixes removed
for s in ("this study provides strong evidence of distinctive degeneration of semantic abilities early on in relation to cognitive",
          "this study provides strong evidence of distinctive degeneration of semantic abilities early on in relation to AD-",
          "semantic fluency declined fastest in apolipoprotein", "semantic fluency declined fastest in those with a Clinical",
          "semantic fluency declined fastest in those with amnestic"):
    ch(805, None, "In older adults without dementia, " + s, "R-F4", drop=("In older adults without dementia, ", ""))
ch(806, "s8", "In individuals 80 years or older without dementia, baseline Aβ deposition was a determinant of incident", "R-F4",
   drop=("In individuals 80 years or older without dementia, ", "In individuals 80 years or older, "),
   set={"class": "T", "reason": None, "flags": ["approx_event"],
        "gold": [assoc(col(AMY, "higher"), col("progressed_to_worse_diagnosis", "worse"), {"subgroup": "age_at_least", "value": 80})]})
ch(806, "s8", "In individuals 80 years or older without dementia, baseline Aβ deposition was a determinant of short-term", "R-F4",
   drop=("In individuals 80 years or older without dementia, ", "In individuals 80 years or older, "))
ch(806, "s4", "In individuals 80 years or older without dementia, cortical thickness", "R-F4",
   drop=("In individuals 80 years or older without dementia, ", "In individuals 80 years or older, "))
ch(806, "s5", "In nondemented individuals, Aβ accumulation was faster", "R-F4", drop=("In nondemented individuals, ", ""))
for s in ("after controlling for age and education, amyloid deposition and RBANS Index of Immediate",
          "after controlling for age and education, amyloid deposition and RBANS Index of Delayed",
          "after controlling for age and education, amyloid deposition and RBANS Total", "the Delayed Memory Index",
          "18F-Flutemetamol binding was not"):
    ch(948, None, "In nondemented community-dwelling adults over the age of 65, " + s, "R-F4",
       drop=("In nondemented community-dwelling adults over the age of 65, ", "In community-dwelling adults over the age of 65, "))
for s in ("the PiB+ individuals were comparable to the PiB- individuals on demographics",
          "the PiB+ individuals were comparable to the PiB- individuals on cognition",
          "the PiB+ individuals were comparable to the PiB- individuals on hippocampal"):
    ch(949, "s2", "In elderly individuals without dementia, " + s, "R-F4", drop=("In elderly individuals without dementia, ", ""))
ch(949, "s2", "In elderly individuals without dementia, the PiB+ individuals were not comparable", "R-F4 + U2",
   drop=("In elderly individuals without dementia, ", ""),
   set={"class": "T", "reason": None, "flags": ["approx_cutoff"],
        "gold": [assoc({"group": {"subgroup": "apoe4_carrier"}}, col(AMY, "higher")),
                 assoc(col("apoe4_count", "higher"), col(AMY, "higher")),
                 assoc({"group": A_POS}, col("apoe4_count", "higher"))]})
ch(978, "s4", "In nondemented older adults, APOE may interact", "R-F4", drop=("In nondemented older adults, ", ""),
   set={"class": "U-vague", "reason": "no_direction"})
ch(978, "s4", "In nondemented older adults, elevated MTL tau", "R-F4", drop=("In nondemented older adults, ", ""))
ch(978, "s1", "In nondemented older adults, adjusting for tau PET, Aβ was not", "R-F4", drop=("In nondemented older adults, ", ""))
ch(978, "s1", "In nondemented older adults, adjusting for tau PET, Aβ did not", "R-F4", drop=("In nondemented older adults, ", ""))
ch(978, "s2", "In nondemented older adults, in contrast", "R-F4", drop=("In nondemented older adults, ", ""))
ch(996, "s7", "In dementia-free participants, the adjusted prevalence estimates of an amyloid-positive PET status markedly increased with age",
   "R-F4", drop=("In dementia-free participants, ", ""),
   set={"class": "T", "reason": None, "flags": ["approx_cutoff", "unnamed_covariates", "role_symmetric"],
        "gold": [assoc(col("age", "higher"), col(AMY, "higher"))]})
ch(996, "s7", "In dementia-free participants, the adjusted prevalence estimates of an amyloid-positive PET status markedly increased with APOE4",
   "R-F4", drop=("In dementia-free participants, ", ""),
   set={"class": "T", "reason": None, "flags": ["approx_cutoff", "unnamed_covariates"],
        "gold": [assoc(col("apoe4_count", "higher"), col(AMY, "higher")),
                 assoc({"group": {"subgroup": "apoe4_carrier"}}, col(AMY, "higher"))]})
ch(1117, "s1", "In patients with AD or MCI due to AD, the SPM analysis showed that the bilateral parietotemporal FDG accumulations and MMSE",
   "R-F4", drop=("In patients with AD or MCI due to AD, the SPM", "The SPM"),
   set={"class": "T", "reason": None, "flags": ["approx_region"], "gold": [assoc(col(FDG_PT, "higher"), col("mmse", "better"))]})
ch(1117, "s1", "In patients with AD or MCI due to AD, the SPM analysis showed that the bilateral parietotemporal FDG accumulations were negatively",
   "R-F4", drop=("In patients with AD or MCI due to AD, the SPM", "The SPM"),
   set={"class": "T", "reason": None, "flags": ["approx_region"], "gold": [assoc(col(FDG_PT, "higher"), col("adas_cog13", "better"))]})
for s in ("MMSE", "ADAS"):
    ch(1117, "s2", f"In patients with AD or MCI due to AD, there were significant correlations between bilateral parietotemporal THK5351 accumulations and {s}",
       "R-F4", drop=("In patients with AD or MCI due to AD, there", "There"), set={"class": "U-vague", "reason": "no_direction"})
ch(1145, "s3", "In individuals without dementia, in medial temporal", "R-F4", drop=("In individuals without dementia, in", "In"),
   set={"class": "U-dict", "reason": "pet_region_absent"})
ch(1145, "s4", "In individuals without dementia, in brain regions", "R-F4", drop=("In individuals without dementia, in", "In"))
ch(1145, "s5", "In individuals without dementia, amyloid-β in Alzheimer", "R-F4", drop=("In individuals without dementia, amyloid", "Amyloid"),
   set={"class": "T", "reason": None, "flags": ["approx_dichotomised"],
        "gold": [{"type": "modification", "exposure": col("tau_temporal_metaroi_suvr", "higher"), "outcome": col(MCOG, "worse"),
                  "modifier": A_POS, "stronger_in": "inside"}]})
ch(1145, "s1", "In individuals without dementia, in both cohorts, tau-PET", "R-F4", drop=("In individuals without dementia, in", "In"))
ch(1145, "s2", "In individuals without dementia, in both cohorts, in regions", "R-F4", drop=("In individuals without dementia, in", "In"),
   set={"class": "U-vague", "reason": "no_direction"})
# ---- R-F1: whole-sample amyloid restriction prefixed (every claim of the abstract)
for a, pre, starts in ((1064, "In Aβ-positive participants, ", ("A slight relationship", "The regions most affected", "During the clinical stages",
                                                                  "Tau PET measurements within", "Brain volume measurements within")),
                       (1099, "In amyloid-positive patients, ", ("Overall, females", "Females had higher global", "Females had higher temporal",
                                                                    "Sex differences in temporal", "No sex differences were present")),
                       (1659, "In amyloid-positive patients, ", ("18F-PI-2620 PET imaging of neuropathologic tau deposits may reflect underlying neurodegeneration in AD with significant correlations with hippocampal",
                                                                    "18F-PI-2620 PET imaging of neuropathologic tau deposits may reflect underlying neurodegeneration in AD with significant correlations with amyloid",
                                                                    "Percentage of visually", "18F-PI-2620 standardized", "Low hippocampal volume"))):
    for s in starts:
        ch(a, None, s, "R-F1", add_prefix=pre)
# ---- R-F2: co-listed predictors of one model
for s in ("hippocampal atrophy", "MMSE"):
    ch(1018, "s6", f"However, for MCI participants at baseline, {s} predicted", "R-F2",
       set={"class": "U-dict", "reason": "mri_other", "gold": None, "flags": []})
for s in ("age.", "brain metabolism.", "APOE-ε4."):
    ch(1150, "s5", f"In 816 individuals with amnestic mild cognitive impairments, the risk of progression to AD was associated with {s}", "R-F2",
       set={"class": "U-dict", "reason": "cognition_domain", "gold": None, "flags": []})
# ---- R-F5
ch(1321, "s3", "Visual read (VR) tau-PET-negative AD patients", "R-F5",
   set={"flags": ["approx_positivity"],
        "gold": [assoc(col("tau_temporal_metaroi_suvr", "higher"),
                       col(["mmse_slope_per_year", "cdr_sb_slope_per_year", "adas_cog13_slope_per_year"], "worse"),
                       {"column": "diagnosis", "level": "Dementia"})]})


def _lower_first(s):
    w = s.split()[0] if s else ""
    acronym = len(w) > 1 and (w.isupper() or any(ch.isdigit() for ch in w))
    return s if (not s or acronym) else s[0].lower() + s[1:]


def apply(rows):
    """rows: batch records (dicts). Returns (new rows, log lines). Every change must match exactly one record."""
    out, log, hit = [], [], [0] * len(CHANGES)
    for x in rows:
        if "no_claim" in x:
            out.append(x)
            continue
        y = copy.deepcopy(x)
        for k, c in enumerate(CHANGES):
            if x["a"] != c["a"] or (c["ref"] and x["ref"] != c["ref"]) or not x["claim"].startswith(c["start"]):
                continue
            hit[k] += 1
            if "drop" in c:
                old, new = c["drop"]
                assert y["claim"].startswith(old), (x["a"], old)
                y["claim"] = new + y["claim"][len(old):]
                left = new.startswith("In ") and new.strip().endswith(",")      # a non-diagnostic prefix remains
                y["edits"] = [e for e in y["edits"] if e != "population_prefix"] + (["population_prefix"] if left else [])
                if not new:
                    y["claim"] = y["claim"][0].upper() + y["claim"][1:]
            if "add_prefix" in c:
                y["claim"] = c["add_prefix"] + _lower_first(y["claim"])
                y["edits"] = sorted(set(y["edits"]) | {"population_prefix"})
                if y["class"] == "T":
                    for g in y["gold"]:
                        assert "population" not in g, (x["a"], "population already set")
                        g["population"] = dict(A_POS)
                    y["flags"] = sorted(set(y["flags"]) | {"approx_cutoff"})
            for f, v in c.get("set", {}).items():
                y[f] = copy.deepcopy(v)
            y["note"] = (y.get("note") or "") + f" | REVIEW-F {c['rule']}: {x['class']} -> {y['class']}"
            log.append(f"{x['a']} {x['ref']} {c['rule']}: {x['class']}/{x['reason']} -> {y['class']}/{y['reason']} | {y['claim'][:90]}")
        out.append(y)
    bad = [(CHANGES[k]["a"], CHANGES[k]["start"][:50], n) for k, n in enumerate(hit) if n != 1]
    assert not bad, f"REVIEW-F changes not matched exactly once: {bad}"
    return out, log
