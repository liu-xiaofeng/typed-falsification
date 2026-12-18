#!/usr/bin/env python3
"""Re-apply guideline v1 §6.1 rules that change T / U to the first-wave batches (analysis-agent review, 2026-11-16,
before any typing). Originals are kept in lit/batches_wave1_original/. Every change is listed here and in the prereg.
Idempotent: matches on (a, ref, claim prefix)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AMY = "amyloid_cortical_composite_suvr"
SLOPES = ["mmse_slope_per_year", "cdr_sb_slope_per_year", "adas_cog13_slope_per_year"]
CHANGES = [
    # (batch, a, ref, claim prefix, new fields, rule)
    ("test_121_160", 126, "s1", "In patients with MCI, Clinical Dementia Rating (CDR) scores",
     dict(claim="In patients with MCI, Clinical Dementia Rating (CDR) scores predicted MCI progression to AD independently of "
                "Alzheimer's Disease Assessment Scale (ADAS) scores and PS on multivariate logistic regression.",
          edits=["split", "population_prefix", "pronoun"], **{"class": "U-dict"}, reason="other", gold=None, flags=[],
          note="R5: co-listed predictors are the named adjustment set; PS (psych radiomics signature) has no column"), "R5"),
    ("test_121_160", 143, "s10", "In cognitively normal, late-middle-aged adults, early Aβ aggregation is associated with deleterious changes in brain structure",
     dict(claim="In cognitively normal adults, early Aβ aggregation is associated with deleterious changes in brain structure, even in midlife.",
          **{"class": "U-dict"}, reason="mri_other", note="R4: age descriptor without a number is not a population; brain structure = cortical thickness (mri_other)"), "R4"),
    ("test_121_160", 143, "s10", "In cognitively normal, late-middle-aged adults, early Aβ aggregation is associated with deleterious changes in cognitive function",
     dict(claim="In cognitively normal adults, early Aβ aggregation is associated with deleterious changes in cognitive function, even in midlife.",
          **{"class": "T"}, reason=None,
          gold=[{"type": "association", "exposure": {"column": AMY, "direction": "higher"},
                 "outcome": {"column": SLOPES, "direction": "worse"}, "population": {"column": "diagnosis", "level": "CN"}},
                {"type": "association", "exposure": {"group": {"subgroup": "amyloid_positive"}},
                 "outcome": {"column": SLOPES, "direction": "worse"}, "population": {"column": "diagnosis", "level": "CN"}}],
          flags=["approx_cutoff"], note="R4: 'late-middle-aged' is a sample description; Aβ status by visual read (approx_cutoff)"), "R4"),
    ("test_201_240", 203, "s7", "Fluorodeoxy glucose positron emission tomography (FDG-PET) has been reported",
     None, "R10: statement attributed to prior literature is not a claim (removed; no further candidate in the E1 region)"),
    ("enriched_101_150", 102, "s1", "In cognitively normal adults, older age was associated with smaller hippocampal volume on the left",
     dict(**{"class": "U-dict"}, reason="mri_other", gold=None, flags=[], note="R2: one-hemisphere hippocampal volume is not the bilateral column"), "R2"),
    ("enriched_101_150", 149, "s10", "In APOE4 homozygous carriers mean baseline amyloid was increased",
     dict(**{"class": "T"}, reason=None,
          gold=[{"type": "association", "exposure": {"column": "apoe4_count", "direction": "higher"}, "outcome": {"column": AMY, "direction": "higher"}},
                {"type": "association", "exposure": {"group": {"subgroup": "apoe4_carrier"}}, "outcome": {"column": AMY, "direction": "higher"}}],
          flags=[], note="R3: homozygotes vs non-carriers -> e4 dose (carrier record also accepted)"), "R3"),
    # --- second pass (after wave 2; unification of conflicting wave-1 / wave-2 readings), 2026-11-16 ---
    ("enriched_101_150", 146, "s6", "Patients with MCI due to AD had higher baseline PIB SUVR",
     dict(**{"class": "U-form"}, reason="measurement", gold=None, flags=[],
          note="U1: amyloid status read from the same PiB scans -> SUVR difference is a quantification relation (as a709, a865); 'MCI due to AD' is also compound"), "U1"),
    ("enriched_601_650", 615, "s5", "The adjusted mean CDR-SB changes were 2.28 and 0.98",
     dict(**{"class": "T"}, reason=None,
          gold=[{"type": "association", "exposure": {"column": "tau_temporal_metaroi_suvr", "direction": "higher"},
                 "outcome": {"column": "cdr_sb_slope_per_year", "direction": "worse"}}],
          flags=["approx_positivity"], note="U2: two stated group means with a significance statement give the direction (as a377)"), "U2"),
    ("enriched_401_450", 450, "s17", "The cognitive decline patterns of the Aβ+ and Aβ- MCI groups were revealed to be different",
     dict(**{"class": "U-vague"}, reason="no_direction", gold=None, flags=[],
          note="U3: 'patterns ... different' states no direction of the group difference (§3.6, R11)"), "U3"),
    ("enriched_551_600", 555, None, "Rate of cognitive decline on MMSE was also predicted by the dementia prognosis index",
     dict(**{"class": "U-dict"}, reason="other", gold=None, flags=[],
          note="U4: the dementia prognosis index is a derived FDG ratio index, not the FDG meta-ROI SUVR (same-thing rule)"), "U4"),
    ("enriched_551_600", 555, None, "Rate of cognitive decline on ADAS-cog was powerfully predicted by the dementia prognosis index",
     dict(**{"class": "U-dict"}, reason="other", gold=None, flags=[],
          note="U4: the dementia prognosis index is a derived FDG ratio index, not the FDG meta-ROI SUVR (same-thing rule)"), "U4"),
    # --- third pass: second-annotator check (b), prereg §CHECK, 2026-11-16 (no typing output seen) ---
    ("enriched_651_700", 677, "s2", "The Eight-Item Informant Interview to Differentiate Aging and Dementia (AD8) correlated",
     dict(**{"class": "U-form"}, reason="measurement",
          note="§CHECK: agreement of a screening instrument with the CDR = measurement (concurrent validity); "
               "§2 precedence (1) relation-type U-form > (2) U-dict"), "CHECK-b"),
    ("enriched_651_700", 677, "s2", "The Montreal Cognitive Assessment (MoCA) correlated moderately with the CDR",
     dict(**{"class": "U-form"}, reason="measurement",
          note="§CHECK: sibling of the AD8 claim, same rule (precedence (1) > (2))"), "CHECK-b"),

]


def main():
    done = 0
    for batch, a, ref, pre, new, rule in CHANGES:
        p = ROOT / f"lit/batches/{batch}.jsonl"
        rows = [json.loads(l) for l in open(p) if l.strip()]
        hit = [i for i, x in enumerate(rows) if x.get("a") == a and (ref is None or x.get("ref") == ref) and x.get("claim", "").startswith(pre[:60])]
        if not hit:
            already = [x for x in rows if x.get("a") == a and x.get("ref") == ref]
            print(f"{batch} a{a} {ref}: not found (already applied? {len(already)} rows at this ref)")
            continue
        i = hit[0]
        if new is None:
            rows.pop(i)
        else:
            rows[i] = {**rows[i], **new}
        with open(p, "w") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        done += 1
        print(f"{batch} a{a} {ref}: {rule} applied")
    print(f"{done} change(s) applied")


if __name__ == "__main__":
    main()
