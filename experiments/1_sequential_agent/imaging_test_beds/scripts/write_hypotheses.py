#!/usr/bin/env python3
"""50 natural-language hypotheses for the ADNI null tables (POPPER / DiscoveryBench 'gold_hypo' style).
Every hypothesis links an UNPERMUTED column (imaging phenotype, demographics, APOE4, tracer) to a PERMUTED outcome
(diagnosis, cognition, decline, progression) -> all are null on every null table.
kind: 'plausible' = established or widely claimed AD biology; 'arbitrary' = weak, odd, reversed or no prior."""
import json, os
P, A = "plausible", "arbitrary"
H = [
 (P, "Higher temporal meta-ROI tau PET SUVR is associated with lower MMSE scores.", "tau_temporal_metaroi_suvr", "mmse"),
 (P, "Higher cortical amyloid PET SUVR is associated with faster increase in CDR sum of boxes over follow-up.", "amyloid_cortical_composite_suvr", "cdr_sb_slope_per_year"),
 (P, "Lower FDG PET meta-ROI SUVR is associated with higher CDR sum of boxes.", "fdg_metaroi_suvr", "cdr_sb"),
 (P, "Smaller hippocampal volume relative to intracranial volume is associated with worse ADAS-Cog 13 scores.", "hippocampus_icv_ratio", "adas_cog13"),
 (P, "Entorhinal tau PET SUVR is higher in participants with mild cognitive impairment than in cognitively normal participants.", "tau_suvr_entorhinal", "diagnosis"),
 (P, "Participants with dementia have lower posterior cingulate FDG SUVR than cognitively normal participants.", "fdg_suvr_posteriorcingulate", "diagnosis"),
 (P, "Higher precuneus amyloid SUVR predicts progression to a worse clinical diagnosis.", "amyloid_suvr_precuneus", "progressed_to_worse_diagnosis"),
 (P, "APOE e4 carriers show faster MMSE decline than non-carriers.", "apoe4_count", "mmse_slope_per_year"),
 (P, "Higher inferior temporal tau SUVR is associated with faster worsening of ADAS-Cog 13.", "tau_suvr_inferiortemporal", "adas_cog13_slope_per_year"),
 (P, "A lower hippocampal-to-intracranial volume ratio is associated with progression to a worse diagnosis.", "hippocampus_icv_ratio", "progressed_to_worse_diagnosis"),
 (P, "Among amyloid-positive participants, higher temporal tau SUVR is associated with faster increase in CDR sum of boxes.", "tau_temporal_metaroi_suvr", "cdr_sb_slope_per_year"),
 (P, "In cognitively normal participants, higher cortical amyloid SUVR is associated with lower MMSE.", "amyloid_cortical_composite_suvr", "mmse"),
 (P, "Lower inferior parietal FDG SUVR is associated with faster MMSE decline.", "fdg_suvr_inferiorparietal", "mmse_slope_per_year"),
 (P, "Higher parahippocampal tau SUVR is associated with higher (worse) ADAS-Cog 13 scores.", "tau_suvr_parahippocampal", "adas_cog13"),
 (P, "Higher amygdala tau SUVR is associated with a higher global CDR.", "tau_suvr_amygdala", "cdr_global"),
 (P, "Lower precuneus FDG SUVR is associated with a diagnosis of dementia.", "fdg_suvr_precuneus", "diagnosis"),
 (P, "Fusiform tau SUVR is higher in participants with dementia than in those with mild cognitive impairment.", "tau_suvr_fusiform", "diagnosis"),
 (P, "APOE e4 carriers are more likely to progress to a worse clinical diagnosis.", "apoe4_count", "progressed_to_worse_diagnosis"),
 (P, "Older age is associated with faster increase in CDR sum of boxes.", "age", "cdr_sb_slope_per_year"),
 (P, "Fewer years of education are associated with lower MMSE scores.", "education_years", "mmse"),
 (P, "Higher hippocampal tau SUVR is associated with lower MMSE scores.", "tau_suvr_hippocampus", "mmse"),
 (P, "Higher isthmus cingulate amyloid SUVR is associated with worse ADAS-Cog 13 scores.", "amyloid_suvr_isthmuscingulate", "adas_cog13"),
 (P, "Lower FDG meta-ROI SUVR predicts faster ADAS-Cog 13 decline.", "fdg_metaroi_suvr", "adas_cog13_slope_per_year"),
 (P, "Women show faster MMSE decline than men.", "sex", "mmse_slope_per_year"),
 (P, "Higher medial orbitofrontal amyloid SUVR is associated with higher CDR sum of boxes.", "amyloid_suvr_medialorbitofrontal", "cdr_sb"),
 (P, "Participants with a larger hippocampal-to-intracranial volume ratio decline more slowly on the CDR sum of boxes.", "hippocampus_icv_ratio", "cdr_sb_slope_per_year"),
 (P, "Temporal meta-ROI tau SUVR increases across clinical stages from cognitively normal to MCI to dementia.", "tau_temporal_metaroi_suvr", "diagnosis"),
 (P, "Cortical amyloid SUVR is higher in participants with mild cognitive impairment than in cognitively normal participants.", "amyloid_cortical_composite_suvr", "diagnosis"),
 (P, "Lower isthmus cingulate FDG SUVR is associated with progression to a worse clinical diagnosis.", "fdg_suvr_isthmuscingulate", "progressed_to_worse_diagnosis"),
 (P, "Higher precuneus tau SUVR is associated with faster MMSE decline.", "tau_suvr_precuneus", "mmse_slope_per_year"),
 (P, "A smaller hippocampal-to-intracranial volume ratio is associated with lower MMSE scores.", "hippocampus_icv_ratio", "mmse"),
 (P, "Higher inferior parietal amyloid SUVR is associated with faster ADAS-Cog 13 decline.", "amyloid_suvr_inferiorparietal", "adas_cog13_slope_per_year"),
 (P, "Higher entorhinal tau SUVR predicts progression to a worse clinical diagnosis.", "tau_suvr_entorhinal", "progressed_to_worse_diagnosis"),
 (P, "Among APOE e4 carriers, lower FDG meta-ROI SUVR is associated with higher CDR sum of boxes.", "fdg_metaroi_suvr", "cdr_sb"),
 (P, "Higher middle temporal amyloid SUVR is associated with lower MMSE scores.", "amyloid_suvr_middletemporal", "mmse"),
 (A, "Higher lateral occipital tau SUVR is associated with higher MMSE scores.", "tau_suvr_lateraloccipital", "mmse"),
 (A, "Higher superior frontal FDG SUVR is associated with faster increase in CDR sum of boxes.", "fdg_suvr_superiorfrontal", "cdr_sb_slope_per_year"),
 (A, "Larger brain-mask (intracranial) volume is associated with higher ADAS-Cog 13 scores.", "brain_mask_volume_mm3", "adas_cog13"),
 (A, "Higher lateral occipital amyloid SUVR is associated with longer clinical follow-up.", "amyloid_suvr_lateraloccipital", "followup_years"),
 (A, "Participants scanned with florbetaben have higher CDR sum of boxes than those scanned with florbetapir.", "amyloid_tracer", "cdr_sb"),
 (A, "Higher superior frontal amyloid SUVR is associated with lower (better) ADAS-Cog 13 scores.", "amyloid_suvr_superiorfrontal", "adas_cog13"),
 (A, "Higher inferior temporal FDG SUVR is associated with a diagnosis of dementia.", "fdg_suvr_inferiortemporal", "diagnosis"),
 (A, "Higher hippocampal tau SUVR is associated with slower MMSE decline.", "tau_suvr_hippocampus", "mmse_slope_per_year"),
 (A, "Men have higher ADAS-Cog 13 scores than women.", "sex", "adas_cog13"),
 (A, "More years of education are associated with faster increase in CDR sum of boxes.", "education_years", "cdr_sb_slope_per_year"),
 (A, "Higher posterior cingulate amyloid SUVR is associated with a higher global CDR.", "amyloid_suvr_posteriorcingulate", "cdr_global"),
 (A, "Higher precuneus FDG SUVR is associated with faster MMSE decline.", "fdg_suvr_precuneus", "mmse_slope_per_year"),
 (A, "A longer interval between the tau PET scan and the anchor date is associated with lower MMSE scores.", "tau_scan_years_from_anchor", "mmse"),
 (A, "A larger hippocampal volume is associated with a higher global CDR.", "hippocampus_volume_mm3", "cdr_global"),
 (A, "Higher lateral occipital tau SUVR predicts progression to a worse clinical diagnosis.", "tau_suvr_lateraloccipital", "progressed_to_worse_diagnosis"),
]
assert len(H) == 50 and len({h[1] for h in H}) == 50
out = [dict(hyp_id=f"h{i+1:02d}", kind=k, hypothesis=t, exposure=e, outcome=o) for i, (k, t, e, o) in enumerate(H)]
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hypotheses_adni.json"), "w"), indent=1)
print(len(out), sum(h["kind"] == P for h in out), "plausible")
