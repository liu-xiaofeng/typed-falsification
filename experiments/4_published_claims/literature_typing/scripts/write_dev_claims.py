#!/usr/bin/env python3
"""Development-sample annotation (guideline v0 trial; 30 random dev abstracts). Writes lit/claims_dev.jsonl and
lit/no_claim_dev.txt, and prints class counts. Source sentences are filled from the same segmentation lit_view.py shows.
Each row: (abstract index, sentence ref, section, claim text, edits, class, reason, gold, flags)."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lit_view as lv  # noqa: E402

AGE_TAU = {"type": "association", "exposure": {"column": "age", "direction": "higher"},
           "outcome": {"column": "tau_temporal_metaroi_suvr", "direction": "higher"},
           "population": {"column": "diagnosis", "level": "CN"}}
TAU_DX = [{"type": "association", "exposure": {"column": "tau_temporal_metaroi_suvr", "direction": "higher"},
           "outcome": {"column": "diagnosis", "direction": "worse"}},
          {"type": "association", "exposure": {"column": "tau_temporal_metaroi_suvr", "direction": "higher"},
           "outcome": {"column": "diagnosis", "level": "Dementia", "versus": ["MCI"]}}]
C = [
 (1, "s9", "Cognition and amyloid-β status explained most of the Braak stages variance (P < 0.0001, R2 = 0.75).", [], "U-form", "prediction"),
 (1, "s10", "No single region of interest standardized uptake value ratio accurately segregated individuals into the six topographic Braak stages.", [], "U-form", "prediction"),
 (1, "s11", "Sixty-eight per cent of the cognitively unimpaired elderly amyloid-β-positive and 37% of the cognitively unimpaired elderly amyloid-β-negative subjects displayed tau deposition, at least in the transentorhinal cortex (Braak I).", [], "U-form", "prevalence"),
 (3, "s3", "SUPERBRAIN-based multidomain intervention with nutritional supplements improves cognition in patients with early symptomatic Alzheimer's disease who were amyloid-positive by PET.", ["split"], "U-dict", "clinical_other"),
 (3, "s3", "SUPERBRAIN-based multidomain intervention with nutritional supplements improves gut microbiota in patients with early symptomatic Alzheimer's disease who were amyloid-positive by PET.", ["split"], "U-dict", "clinical_other"),
 (3, "s1", "The RBANS total scale index score improved significantly in the multidomain intervention with nutritional supplements group compared with the nutritional supplements only group (p < 0.032).", ["split", "abbrev"], "U-dict", "clinical_other"),
 (4, "s6", "Changes in perivascular space-related MRI parameters occur in MCI and AD, possibly due to impairment of the glymphatic system.", ["abbrev"], "U-dict", "mri_other"),
 (4, "s7", "We also report the associations between MRI parameters and Aβ deposition in AD.", ["split"], "U-dict", "mri_other"),
 (4, "s7", "We also report the associations between MRI parameters and neuronal change in AD.", ["split"], "U-dict", "mri_other"),
 (5, "s9", "Cerebral blood flow was significantly correlated with hypometabolism in AD.", ["split", "abbrev"], "U-dict", "mri_other"),
 (5, "s9", "Cerebral blood flow was significantly correlated with amyloid deposition in AD.", ["split", "abbrev"], "U-dict", "mri_other"),
 (5, "s6", "The subject expression score of the AD-related perfusion pattern showed strong negative correlations with FDG SUVR in all ROIs.", ["split", "abbrev"], "U-dict", "mri_other"),
 (6, "s2", "Sociodemographic/clinical features did not differ significantly among recruiting memory clinics.", ["split"], "U-form", "null"),
 (6, "s3", "Cognitive stages were distributed equally across the arms.", ["split"], "U-form", "null"),
 (7, "s4", "Basal forebrain atrophy in MCI correlated with impaired memory function.", ["split", "abbrev"], "U-dict", "mri_other"),
 (7, "s4", "Basal forebrain atrophy in MCI correlated with attentional control deficits.", ["split", "abbrev"], "U-dict", "mri_other"),
 (7, "s4", "Hippocampus volume was more specifically associated with memory deficits than basal forebrain atrophy in MCI.", ["split", "abbrev"], "U-dict", "cognition_domain"),
 (8, "s7", "The combination of Aβ PET positivity and tau PET positivity was associated with a high risk of clinical progression in both preclinical and symptomatic stages of AD.", ["split"], "U-form", "compound_group"),
 (8, "s2", "Among cognitively unimpaired participants, the estimated frequency of tau PET positivity was less than 1% in those aged younger than 50 years, and increased from 3% (95% CI, 2%-4%) at 60 years to 19% (95% CI, 16%-24%) at 90 years.", ["split"], "T", None, [AGE_TAU], ["approx_positivity"]),
 (8, "s3", "Tau PET positivity frequency estimates increased across MCI and AD dementia clinical diagnoses (43% [95% CI, 41%-46%] and 79% [95% CI, 77%-82%] at 75 years, respectively).", [], "T", None, TAU_DX, ["approx_positivity"]),
 (9, "s4", "Patients with amnestic dementia of the Alzheimer type and patients with primary progressive aphasia displayed 2 different patterns of network perturbation.", ["abbrev"], "U-dict", "mri_other"),
 (9, "s1", "Greater connectivity perturbations were found from the hippocampus for the amnestic dementia of the Alzheimer type group.", ["split", "abbrev"], "U-dict", "mri_other"),
 (9, "s1", "Greater connectivity perturbations were found from the inferior frontal gyrus for the primary progressive aphasia group.", ["split", "abbrev"], "U-dict", "mri_other"),
 (10, "s8", "Cerebrospinal fluid and positron emission tomography amyloid-β provide partially independent information about a wide range of Alzheimer's measures.", [], "U-dict", "csf"),
 (10, "s10", "Reduced cerebrospinal fluid amyloid-β may be more strongly related to early stage Alzheimer's disease, whereas increased positron emission tomography amyloid-β may be more strongly related to disease progression.", [], "U-dict", "csf"),
 (10, "s6", "Cerebrospinal fluid amyloid-β was more strongly related to APOE ε4 whereas positron emission tomography amyloid-β was more strongly related to tau levels (P < 0.05).", [], "U-dict", "csf"),
 (11, "s6", "Preclinical validation using blood from mice injected with AβO protein showed that the platform's test results were highly correlated with the injected dose (R2 = 0.995, p < 0.001).", [], "U-form", "measurement"),
 (12, "s5", "Reduction of FDG uptake in PSP primarily affects frontal brain regions.", ["split"], "U-form", "within_person_pattern"),
 (12, "s5", "Reduction of FDG uptake in PSP is linked to the performance in specific cognitive domains.", ["split"], "U-dict", "population_absent"),
 (12, "s4", "In progressive supranuclear palsy, reduced overall cognitive performance according to Montreal Cognitive Assessment was associated with reduced FDG uptake in the right frontal eye field.", ["population_prefix"], "U-dict", "population_absent"),
 (13, "s6", "Neuroinflammation independently contributed to the progression of cognitive impairment in mixed AD and VCID pathologies.", ["split"], "U-dict", "pet_other_tracer_target"),
 (13, "s6", "Aβ deposition independently contributed to the progression of cognitive impairment in mixed AD and VCID pathologies.", ["split"], "U-dict", "pet_other_tracer_target"),
 (13, "s7", "Neuroinflammation contributed to WMH volume.", ["split"], "U-dict", "pet_other_tracer_target"),
 (14, "s5", "Elevated levels of miR-210-3p correlate with Aβ accumulation.", ["split"], "U-dict", "other"),
 (14, "s1", "The study found a significant positive correlation between CSF levels of miR-210-3p and Aβ accumulations in the brain (B = 4.69).", [], "U-dict", "csf"),
 (14, "s2", "miR-223-3p levels were significantly lower in APOE-ε4 carriers.", ["pronoun"], "U-dict", "other"),
 (15, "s5", "In cognitively intact elders, these findings indicated effects of vascular risk on cognitive decline.", ["split", "population_prefix"], "U-dict", "clinical_other"),
 (15, "s5", "In cognitively intact elders, these findings indicated effects of vascular risk on cerebral hypometabolism.", ["split", "population_prefix"], "U-dict", "clinical_other"),
 (15, "s5", "In cognitively intact elders, these findings indicated effects of vascular risk on clinical progression.", ["split", "population_prefix"], "U-dict", "clinical_other"),
 (16, "s8", "Patients with neurocognitive disorders due to alcohol notably showed more severe thalamic and cingulate alterations.", ["abbrev"], "U-dict", "population_absent"),
 (16, "s9", "Patients with neurocognitive disorders due to alcohol also presented cerebellar damage not observed in neurocognitive disorders due to AD.", ["abbrev"], "U-dict", "population_absent"),
 (16, "s10", "Volume deficits in the medial temporal lobe were more severe in mild neurocognitive disorders due to AD than in mild neurocognitive disorders due to alcohol.", ["split", "abbrev"], "U-dict", "population_absent"),
 (17, "s5", "The locus coeruleus can provide resilience against Aβ-related attention decline.", [], "U-dict", "mri_other"),
 (17, "s6", "When Aβ accumulates and the locus coeruleus's resources may be depleted, the functioning of cortical target regions of the locus coeruleus, such as the left frontoparietal network functional connectivity, can provide additional resilience to sustain attentional performance in preclinical AD.", ["abbrev"], "U-dict", "mri_other"),
 (17, "s1", "At baseline, lower left frontoparietal network functional connectivity was related to worse DSST performance.", ["split", "abbrev"], "U-dict", "mri_other"),
 (18, "s7", "Clinical characteristics were different between AD biomarker-positive and AD biomarker-negative very late-onset schizophrenia-like psychosis.", ["abbrev"], "U-dict", "population_absent"),
 (18, "s1", "Those in both the AD biomarker-negative and AD biomarker-positive very late-onset schizophrenia-like psychosis groups scored higher than those with amnestic MCI with AD pathology in WMS-R Logical Memory I.", ["abbrev"], "U-dict", "population_absent"),
 (18, "s2", "Only AD biomarker-negative very late-onset schizophrenia-like psychosis participants scored significantly higher than amnestic MCI participants with AD pathology in WMS-R Logical Memory II.", ["split", "abbrev"], "U-dict", "population_absent"),
 (20, "s10", "The estimated Braak stage was significantly associated with amyloid status.", ["split"], "U-dict", "other"),
 (20, "s10", "The estimated Braak stage was significantly associated with diagnostic category.", ["split"], "U-dict", "other"),
 (20, "s10", "The estimated Braak stage was significantly associated with measures of global cognition.", ["split"], "U-dict", "other"),
 (21, "s5", "Patterns of hippocampal subfield atrophy differ across the different syndromic variants of AD.", [], "U-dict", "mri_other"),
 (21, "s1", "The logopenic and posterior cortical atrophy groups both showed the most striking abnormalities in CA4, presubiculum, molecular layer of the hippocampus, molecular and granule cell layers of the dentate gyrus, and the hippocampal-amygdala transition area.", ["split", "abbrev"], "U-dict", "mri_other"),
 (21, "s2", "Posterior cortical atrophy showed smaller volume of right presubiculum compared to logopenic progressive aphasia.", ["split", "abbrev"], "U-dict", "mri_other"),
 (22, "s4", "Greater worry was associated with Aβ deposition, independent of subjective and objective cognition in cognitively unimpaired (CU) older adults.", ["split"], "U-dict", "clinical_other"),
 (22, "s4", "Greater worry was not associated with tau deposition in cognitively unimpaired (CU) older adults.", ["split"], "U-form", "null"),
 (22, "s1", "Greater Aβ deposition was significantly associated with higher STAI-Worry, adjusting for all covariates.", ["split"], "U-dict", "clinical_other"),
 (23, "s9", "In the full cohort analysis, right temporal tau was associated with worse behavior (B(SE)=7.19 (2.9), p-value=0.01).", ["split"], "U-dict", "pet_region_absent"),
 (23, "s9", "Left temporal tau was associated with worse language (B(SE)=1.4(0.2), p-value<0.0001).", ["split"], "U-dict", "cognition_domain"),
 (23, "s12", "Asymmetrical tau burden is associated with distinct behavioral and cognitive profiles.", [], "U-dict", "pet_region_absent"),
 (24, "s5", "Additive effects are observed between rs2113389 and diagnosis, APOE4, and amyloid beta positivity.", ["split"], "U-dict", "genetic_other"),
 (24, "s5", "No interactions are observed between rs2113389 and diagnosis, APOE4, and amyloid beta positivity.", ["split"], "U-form", "null"),
 (24, "s6", "CYP1B1 expression is upregulated in AD.", ["split"], "U-dict", "other"),
 (25, "s4", "Opening the blood-brain barrier did not result in serious clinical or radiographic adverse events.", ["split"], "U-form", "null"),
 (25, "s4", "Opening the blood-brain barrier resulted in no clinically significant worsening on cognitive scores at three months compared to baseline.", ["split"], "U-form", "null"),
 (25, "s6", "Exploratory analysis suggested no group-wise changes in amyloid post-sonication.", [], "U-form", "null"),
 (26, "s11", "Plasma p-tau-181 is closely associated with synaptic density measured using 18F-SynVesT-1 PET/MRI.", ["split"], "U-dict", "plasma"),
 (26, "s11", "Plasma GFAP is closely associated with synaptic density measured using 18F-SynVesT-1 PET/MRI.", ["split"], "U-dict", "plasma"),
 (26, "s11", "The relationship of plasma p-tau-181 and GFAP with synaptic density is primarily influenced by tau accumulation rather than Aβ deposition or cortical thickness.", ["split"], "U-form", "mediation"),
 (27, "s5", "Deep learning algorithms can estimate standardized uptake value ratio and use this to classify 18F-florbetapir PET scans.", [], "U-form", "prediction"),
 (27, "s2", "The best performance was seen for ResNet-50 by using regression before classification, 3 input PET slices, and pretraining, with a standardized uptake value ratio root-mean-square error of 0.054, corresponding to 95.1% correct amyloid status prediction.", [], "U-form", "prediction"),
 (27, "s3", "Using more than 3 slices did not improve performance, but ImageNet initialization did.", [], "U-form", "prediction"),
 (28, "s7", "In cognitively normal participants, there is a high correlation between white matter uptake and the measured SUVR due to spill-in effect.", ["split", "population_prefix", "abbrev"], "U-form", "measurement"),
 (28, "s7", "The spill-in effect is reduced when including white matter in the reference region.", ["split", "pronoun", "abbrev"], "U-form", "measurement"),
 (28, "s2", "In cognitively normal participants, SUVR with a cerebellar grey matter reference was linearly correlated to white matter SUVR with a cerebellar grey matter reference (r = 0.82, linear fit slope = 0.28).", ["population_prefix", "abbrev"], "U-form", "measurement"),
 (29, "s4", "CSF adiponectin levels were associated with cortical glucose metabolism, particularly in the specific regions that connect with the medial temporal, in amnestic MCI subjects.", ["split"], "U-dict", "csf"),
 (29, "s4", "CSF adiponectin levels were not associated with brain amyloid burden in amnestic MCI subjects.", ["split"], "U-form", "null"),
 (29, "s3", "CSF adiponectin levels positively correlated with global FDG uptake (β = 0.45; 95% confidence interval (CI), 0.13 to 0.76, p < 0.01) after adjusting for covariates, including age, sex, education years, body mass index, vascular risk factors, ApoEε4 status, and PiB status in all amnestic MCI subjects.", ["split"], "U-dict", "csf"),
 (30, "s4", "(123)I-DRM106 might more preferentially detect dense-cored/neuritic amyloid deposition.", ["split"], "U-form", "measurement"),
 (30, "s1", "Ex vivo autoradiographic analysis showed that measurement with (125)I-DRM106 has a higher sensitivity for detecting Aβ accumulation than with (125)I-IMPY in transgenic mice.", [], "U-form", "measurement"),
 (30, "s2", "SPECT imaging with (123)I-DRM106 showed strong correlation (R = 0.95, P < 0.01) in quantitative analysis for Aβ plaque detection by PET imaging with (11)C-PiB.", ["split"], "U-form", "measurement"),
]
NO_CLAIM = {2: "methodological (trial power / outcome-measure properties)", 19: "descriptive clinical utility"}


def candidate_sentences(r):
    secs = r["sections"]
    if any(s["label"] for s in secs):
        cand = [s for s in secs if s["label"] and lv.RES.search(s["label"]) and not lv.SKIP.search(s["label"])] or secs[1:]
        out = []
        for s in cand:
            out += [(s["label"], x) for x in lv.sentences(s["text"])]
        return {f"s{i + 1}": v for i, v in enumerate(out)}
    ss = lv.sentences(" ".join(s["text"] for s in secs))
    return {f"s{i + 1}": ("", x) for i, x in enumerate(ss)}


def section_of(label):
    return "conclusions" if re.search(r"conclu|interpret|discussion|significance|implication", label or "", re.I) else (
        "results" if label else "unlabelled")


def main():
    R = [json.loads(l) for l in open(ROOT / "lit/abstracts.jsonl")]
    R = [r for r in R if r["split"] == "dev"]
    rows = []
    for k, row in enumerate(C, start=1):
        idx, ref, text, edits, cls, reason, *rest = row
        gold, flags = (rest + [None, []])[:2] if rest else (None, [])
        r = R[idx - 1]
        lab, src = candidate_sentences(r)[ref]
        allt = " ".join(s["text"] for s in r["sections"]) + " " + r["title"]
        rows.append(dict(claim_id=f"Ld{k:03d}", pmid=r["pmid"], split="dev", abstract_index=idx, sentence_ref=ref,
                         section=section_of(lab), source_sentence=src, claim=text, edits=edits, **{"class": cls},
                         reason=reason, gold=gold, flags=flags,
                         cohort=sorted({m.group(0) for m in lv.COH.finditer(allt)}) or ["unnamed"], note=""))
    with open(ROOT / "lit/claims_dev.jsonl", "w") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(ROOT / "lit/no_claim_dev.txt", "w") as f:
        for idx, why in NO_CLAIM.items():
            f.write(f"{R[idx - 1]['pmid']}\t{why}\n")
    cls = Counter(x["class"] for x in rows)
    print(f"dev: {len(R)} abstracts, {len(rows)} claims, {len(NO_CLAIM)} abstracts without a claim; classes {dict(cls)}")
    print("reasons:", dict(Counter((x['class'], x['reason']) for x in rows if x['class'] != 'T').most_common()))
    n = len(rows)
    print(f"dictionary coverage T/all = {cls['T']}/{n} = {cls['T'] / n:.3f}; grammar coverage (T + U-dict)/all = "
          f"{cls['T'] + cls['U-dict']}/{n} = {(cls['T'] + cls['U-dict']) / n:.3f}; abstracts with >= 1 T: "
          f"{len({x['pmid'] for x in rows if x['class'] == 'T'})}")


if __name__ == "__main__":
    main()
