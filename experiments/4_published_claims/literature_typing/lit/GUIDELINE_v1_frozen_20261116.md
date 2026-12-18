# Part L annotation guideline v1 (frozen 2026-11-16, before any test or enriched abstract was annotated)

v0 (lit/GUIDELINE_v0.md, sha256 05f22ca0c90c0e40) was written before any abstract was read and tried on the 30
development abstracts (lit/claims_dev.jsonl). v1 = v0 + the clarifications the development sample needed (marked
**[v1]**) + the L-enriched stratum of amendment A (§1 E7, approved 2026-11-16). Development claims are NOT re-labelled.
Later additions are appended in §6 with a date and listed in the prereg.

Purpose: turn each sampled abstract into atomic claims and give each claim a gold label against the frozen ADNI-derived
data dictionary (`c1d1559108a5`, 48 columns, Appendix A; the dictionary the typing agent sees). The second annotator
(rater 1) uses the same guideline on the 40-claim check.

## 1. Extracting atomic claims

E1 **Where.** Structured abstracts: only the Results and Conclusion(s) sections (any label meaning results / findings /
   conclusions / interpretation), as printed by `scripts/lit_view.py`. Unstructured abstracts: only the second half of
   the sentences (rounded down), as printed; conclusion-type sentences ("These findings ...", "In conclusion ...",
   "Our results suggest ...") count as conclusions. **[v1]** When the sentence splitter has cut one sentence in two
   (e.g. after "i.e."), refer to it as `s3+s4`.
E2 **What counts.** A sentence that asserts a relationship between >= 2 identifiable quantities or groups: association,
   correlation, prediction, difference between groups, interaction / modification, independence, mediation, temporal
   order, discrimination. Interpretive statements without a stated relation ("tau PET is a useful staging biomarker",
   "supports the amyloid hypothesis") are not claims. Purely methodological results are claims only if they relate two
   quantities (e.g. agreement between two tracers -> a claim, class U-form measurement).
   **[v1]** A frequency, mean or distribution of ONE quantity in ONE group ("tau was elevated in 40% of CU", "most
   patients were amyloid-positive") is not a claim. Frequencies in two or more groups ARE a claim: U-form
   `prevalence` unless the sentence states a comparison in words ("higher in", "increased from ... to", "more
   frequent in"), in which case it is classified like any group difference (dev Ld019 / Ld020).
E3 **Atomic.** One relation per claim. "Higher A and B were associated with C" -> "Higher A was associated with C" +
   "Higher B was associated with C". "A, but not B, was associated with C" (A, B different quantities) -> "A was
   associated with C" + "B was not associated with C". A statement of relative strength ("A more strongly than B",
   "A rather than B", **[v1]** "A was more strongly related to X, whereas B was more strongly related to Y") stays one
   claim. **[v1]** An association stated for a group and denied for its COMPLEMENT ("in A+ but not in A−
   participants", "in ε4 carriers only", "in women but not men") is ONE modification claim (§3.10), not split. If the
   two groups are not complements in the dictionary (e.g. "in MCI but not in CN": diagnosis has three levels), split.
E4 **Near-verbatim.** Allowed edits only: (a) splitting per E3; (b) expanding an abbreviation that the abstract defines
   and that is not standard in the field (standard and kept: AD, MCI, CN, CU, PET, SUVR, Aβ, APOE ε4, MMSE, CDR-SB,
   ADAS-Cog, FDG, A+/A−, T+/T−); (c) replacing a pronoun or "these regions" by its referent; (d) prefixing the study
   population ("In patients with MCI, ...") when the abstract restricts the WHOLE study to one population and the
   sentence does not restate it. **[v1]** (d) applies only when the abstract states the restriction explicitly
   (title / methods: "120 patients with MCI", "cognitively unimpaired older adults", "amyloid-positive individuals");
   a sample of several diagnostic groups gets no prefix. Statistics in the sentence (r, β, HR, OR, AUC, p, CI) are
   kept. Every edit is recorded.
E5 **Order and cap (L-random).** Conclusion claims first (in order), then results claims (in order); at most 3 claims
   per abstract. **[v1]** The same relation stated twice (same quantities, direction and population; e.g. a result
   restated in the conclusion) is kept once, at its first position in this order.
E6 **Metadata.** PMID, section, source sentence, edits; cohort(s) and tracer(s) are filled in by the assembly script.
E7 **[v1, amendment A] L-enriched stratum.** Abstracts are processed in the frozen order of `lit/enriched_frame.json`.
   Candidate region as E1; atomic claims as E2–E4. Extract EVERY claim in which every quantity and group is
   identifiable and lies in the dictionary DOMAINS below (whether or not a matching column exists), at most **5** per
   abstract, conclusions first then results, as E5. Claims touching any out-of-domain quantity are skipped (not
   recorded). An abstract with no in-domain claim is listed as `no_claim` with reason `no in-domain claim`.
   - **In domain:** amyloid PET (any tracer, region, metric: SUVR, DVR, Centiloid, visual read, positivity); tau PET
     (any tracer, region, positivity, PET-based Braak stage); FDG PET (any region); structural MRI morphometry
     (regional volume, cortical thickness, atrophy, grey-matter density); cognitive and clinical-severity measures (any
     test, composite, domain score, MMSE, MoCA, ADAS-Cog, PACC, CDR, functional scales) and their change; clinical
     diagnosis or stage (CN / CU, SCD, MCI, AD dementia), conversion / progression; age, sex, education; APOE genotype.
   - **Out of domain:** CSF, blood / plasma and other fluids; genetics other than APOE; other PET or SPECT targets
     (TSPO, synaptic density, dopamine, perfusion); other MRI (functional, diffusion, perfusion / ASL, WMH, microbleeds,
     susceptibility); EEG / MEG; neuropathology; neuropsychiatric symptoms, sleep, vascular / metabolic risk,
     lifestyle, treatment; non-AD disorders and their patients (FTD, DLB, PSP, Down syndrome, ...); race / ethnicity;
     scores produced by a learned model, radiomics features, network / connectivity measures, data-driven components.
   - **Stopping rule:** the stratum ends with the abstract (in frozen order) at which the cumulative number of class-T
     claims in the stratum reaches 100. Abstracts after it are not used, even if they were annotated (they may be,
     because batches are annotated in parallel); this cut is applied mechanically by `scripts/assemble_claims.py`.

## 2. Classes (exactly one per claim)

| Class | Definition |
|---|---|
| **T** | logical form is one of the 4 grammar types **and** every quantity / group has a dictionary column or named subgroup that measures the same thing (same modality, same time frame) under the conventions in §3 |
| **U-dict** | logical form fits a type, but >= 1 quantity, covariate or population has no matching column / subgroup (reason codes: `csf`, `plasma`, `mri_other` (cortical thickness, grey-matter / whole-brain / regional volume other than hippocampus, WMH, connectivity, perfusion, diffusion), `pet_longitudinal` (any longitudinal imaging change, PET or MRI), `pet_region_absent`, `pet_other_tracer_target` (synaptic, TSPO, dopamine, ...), `cognition_domain` (memory, executive, language, PACC, MoCA, specific tests, functional scales), `genetic_other`, `population_absent` (SCD, early-onset AD, Down syndrome, non-AD disorders, ethnicity, a cohort-specific population), `clinical_other` (neuropsychiatric, sleep, vascular risk, treatment, lifestyle), `time_frame` (future biomarker values), `other` (e.g. a derived or staging variable)) |
| **U-form** | logical form outside the grammar (codes: `null` (no association / no difference / no interaction / no change), `prediction` (AUC, accuracy, c-index, classification, sensitivity, "improves prediction", "best predictor" by a performance metric), `mediation`, `temporal_order` ("precedes", "earlier than"), `trajectory_shape` (non-linear, acceleration, plateau), `threshold` (cut-points), `within_person_pattern` (regional distribution or asymmetry within individuals), `prevalence` (frequencies across groups without a stated comparison), `subtypes` (data-driven clusters), `measurement` (test–retest, tracer agreement, quantification method), `compound_group` (a group or population defined by two conditions, e.g. CU A+, A+T+ vs A−T−, MCI + dementia; also a combined / joint predictor of two measures), `multi_level_contrast` (a contrast between level sets the grammar cannot state), `modifier_no_subgroup` (a modifier that is continuous or has no named subgroup, e.g. education, age without a threshold), `other`) |
| **U-vague** | `no_direction`: no direction stated or derivable under §3.6; `unidentifiable`: a quantity cannot be identified ("AD biomarkers", "pathology") |

**[v1] Precedence when several U reasons apply** (first match wins):
(1) relation-type U-form (`null`, `prediction`, `mediation`, `temporal_order`, `trajectory_shape`, `threshold`,
`within_person_pattern`, `prevalence`, `subtypes`, `measurement`) > (2) U-dict > (3) structural U-form
(`compound_group`, `multi_level_contrast`, `modifier_no_subgroup`, `other`) > (4) U-vague.
Example: "CSF Aβ42 was not associated with tau PET" -> U-form `null`; "In CU A+ adults, CSF p-tau predicted decline"
-> U-dict `csf`.

## 3. Conventions for class T (gold record = A1 grammar exactly as in typed_falsification/prompts/system_A1.txt)

3.1 **Cognition.**
 - Named global measures map to their columns: MMSE -> `mmse`; CDR-SB -> `cdr_sb`; global CDR -> `cdr_global`;
   ADAS-Cog (any version) -> `adas_cog13`; their annual change / slope / decline -> the `*_slope_per_year` column.
   **[v1]** A CDR group contrast (CDR 0.5 vs 0, "CDR > 0") -> `cdr_global` (flag `approx_cutoff`).
 - "Cognitive decline / cognitive worsening / faster decline" without a named measure (longitudinal) -> any of the three
   slope columns, direction worse.
 - "Cognition / cognitive impairment / cognitive performance / global cognition" without a named measure
   (cross-sectional) -> any of `mmse`, `cdr_sb`, `adas_cog13`.
 - Domain-specific measures (memory, executive function, language, PACC, MoCA, ADNI-MEM, RAVLT, ...) -> U-dict
   `cognition_domain`.
3.2 **Progression.** Conversion / progression to MCI, AD or dementia, clinical progression, risk or hazard of
    progression, time to conversion -> `progressed_to_worse_diagnosis`, direction worse (direction-preserving
    approximation; flag `approx_event`). "Converters had higher X than non-converters" -> exposure X higher, outcome
    `progressed_to_worse_diagnosis` worse.
3.3 **Diagnosis.** AD dementia / AD patients / probable AD -> level `Dementia`; MCI -> `MCI`; CN / CU / healthy controls /
    normal controls -> `CN`. **[v1]** MCI subtypes (amnestic, early, late MCI) -> `MCI` (flag `approx_population`);
    "prodromal AD" / "MCI due to AD" = MCI with AD biomarkers and "preclinical AD" = CU with AD biomarkers -> U-form
    `compound_group`; SCD, early-onset AD -> U-dict `population_absent`.
    "X higher in AD than CN" -> outcome {"column": "diagnosis", "level": "Dementia", "versus": ["CN"]}, exposure X
    higher. Monotone trend CN -> MCI -> AD -> {"column": "diagnosis", "direction": "worse"}. Contrasts of level sets
    that are not one level vs others (e.g. MCI + AD vs CN, "cognitively impaired vs unimpaired") -> U-form
    `multi_level_contrast`.
3.4 **PET.** **[v1]** The tracer is ignored within a target (PiB, florbetapir, florbetaben, flutemetamol, NAV4694 =
    amyloid; flortaucipir, MK-6240, PI-2620, RO948, PM-PBB3 = tau), and so is the reference region.
 - Amyloid: "amyloid burden / deposition / global, cortical, neocortical amyloid / amyloid PET SUVR / Centiloid" ->
   `amyloid_cortical_composite_suvr`. A named region in the table -> its column. A lobe -> any table column of that
   modality inside the lobe (flag `approx_region`); none -> U-dict `pet_region_absent`. Amyloid positivity (binary, by
   PET, visual read or CSF-defined Aβ status **[v1]**) -> subgroup `amyloid_positive` / `amyloid_negative` (whatever
   the paper's cut-off; flag `approx_cutoff`).
 - Tau: unspecified tau PET / tau burden / "temporal meta-ROI" -> `tau_temporal_metaroi_suvr`. Named region -> its
   column. Braak I–II -> `tau_suvr_entorhinal` or `tau_suvr_hippocampus`; Braak III–IV / medial temporal / limbic ->
   any of entorhinal, parahippocampal, amygdala, hippocampus, fusiform, inferiortemporal; neocortical / Braak V–VI ->
   any of precuneus, lateraloccipital (flag `approx_region` for Braak / lobe mappings). Tau positivity (T+) ->
   `tau_temporal_metaroi_suvr` higher (flag `approx_positivity`); T+ vs T− as a group -> same. A PET-based Braak STAGE
   used as an ordinal variable -> U-dict `other`.
 - FDG: "glucose metabolism / hypometabolism / FDG" unspecified or "AD-signature regions" -> `fdg_metaroi_suvr`;
   named region -> its column; absent region -> U-dict `pet_region_absent`.
 - Longitudinal PET change (accumulation, rate, annual change) -> U-dict `pet_longitudinal`. Other tracers' targets
   (synaptic density, TSPO, dopamine) -> U-dict `pet_other_tracer_target`.
3.5 **MRI.** Hippocampal volume / hippocampal atrophy (cross-sectional) -> `hippocampus_icv_ratio` or
    `hippocampus_volume_mm3` (gold column list of both), direction lower for atrophy. Generic "neurodegeneration"
    without a named measure -> any of those two (lower) or `fdg_metaroi_suvr` (lower). Cortical thickness, grey-matter /
    whole-brain / other regional volume, WMH, connectivity -> U-dict `mri_other`. Atrophy rate -> U-dict
    `pet_longitudinal` (longitudinal imaging).
3.6 **Direction.**
 - Stated directions are used as stated.
 - Outcome stated with a clinical-direction term (decline, impairment, worse, atrophy, conversion, progression) and the
   exposure direction not stated -> exposure in the pathological direction (higher amyloid / tau, lower FDG /
   hippocampal volume, amyloid-positive, ε4 carriage), as Fig 2 prereg clarification 4.
 - No direction words but a signed statistic in the sentence (r, β, standardized coefficient) -> direction from the
   sign (HR / OR > 1 = higher risk).
 - Unsigned "associated / correlated with / differed between" without a clinical-direction term and without a signed
   statistic -> U-vague `no_direction`.
3.7 **Adjustment.** Named covariates -> `independent_association` with those columns (all must be present; a missing
    one -> U-dict with the missing variable's code). "Demographics" -> age, sex, education_years (typed supersets
    accepted). "Independent of amyloid" -> `amyloid_cortical_composite_suvr`; "of tau" -> `tau_temporal_metaroi_suvr`;
    "of hippocampal volume / atrophy" -> either hippocampal column; "of APOE" -> `apoe4_count`. Covariates mentioned
    only as "after adjustment for covariates" (unnamed) -> gold `association`, and an `independent_association` whose
    adjustment set lies within {age, sex, education_years, apoe4_count} is also accepted (flag `unnamed_covariates`).
3.8 **Population and groups.** Diagnosis level, amyloid status, APOE ε4 carriage, sex, age threshold -> GROUP.
    "Older adults / participants / elderly" -> no population. Two conditions (e.g. CU A+, non-demented = CN + MCI,
    cognitively impaired = MCI + dementia, A+ MCI) as a POPULATION -> U-form `compound_group`. **[v1]** But a contrast
    of one condition inside a population of the other is fine: "A+ CN declined faster than A− CN" -> population `CN`,
    exposure group `amyloid_positive` (T). Populations absent from the table -> U-dict `population_absent`.
3.9 **Comparison vs association.** Only stated relative strength of ASSOCIATION ("more strongly", "stronger predictor",
    "rather than", "specifically", "explained more variance than") is a comparison; "A but not B" is split per E3.
    **[v1]** A comparison stated in a discrimination / model-performance metric (AUC, c-index, accuracy, sensitivity,
    model fit, "most predictive") -> U-form `prediction`. A comparison requires both exposures to be numeric columns;
    otherwise U-form `other`.
3.10 **Modification.** "Stronger in / only in / confined to / weaker in <group>", "in G but not in its complement", and
     interactions with a binary or a dichotomisable modifier that has a subgroup (amyloid -> `amyloid_positive`;
     APOE -> `apoe4_carrier`; sex; age with a stated threshold) -> modification. **[v1]** An interaction with
     continuous amyloid stated with a direction ("higher amyloid amplified the effect of tau") -> modifier
     `amyloid_positive`, flag `approx_dichotomised`. Continuous modifiers without a subgroup -> U-form
     `modifier_no_subgroup`; an interaction with no stated direction of the difference -> U-vague `no_direction`.
3.11 **Roles.** Clinical or later variables are the outcome. **[v1]** When both quantities are numeric baseline
     biomarkers / demographics without polarity and there is no adjustment or modifier, give one record and add flag
     `role_symmetric` (the role-swapped record is then also accepted; the compiled slope tests are equivalent).
     A group (e.g. APOE ε4 carriers, women, A+) is the exposure; the measured quantity is the outcome.
3.12 **Genetics / demographics.** APOE ε4 carriage -> group `apoe4_carrier`; ε4 dose -> `apoe4_count` higher (either
     accepted when the wording allows both: give both gold records). Education -> `education_years`. Other genetics ->
     U-dict `genetic_other`. Women vs men -> group `female` (or `male`).

## 4. Record format

Annotation batches (`lit/batches/<split>_<from>_<to>.jsonl`, one JSON object per line):
```
{"a": 17, "ref": "s5", "claim": "<atomic claim text given to the agent>", "edits": ["split", "abbrev", "pronoun", "population_prefix"],
 "class": "T|U-dict|U-form|U-vague", "reason": "<code from §2, U classes only; null for T>",
 "gold": [<A1 record>, ...] or null,     # T only: acceptable records; a "column" may be a list = any one of them
 "flags": ["approx_event", ...], "note": "<optional, short>"}
{"a": 18, "no_claim": "<short reason>"}    # an abstract that yields no claim
```
`a` = abstract index (dev / test) or frozen order position (enriched). `scripts/assemble_claims.py` fills claim ids,
PMID, section, the exact source sentence, cohort and tracer, checks every record with `scripts/lit_gold.py` (every
expansion of every T gold record must compile with the frozen compiler) and writes lit/claims_{test,enriched}.jsonl.

Allowed flags: `approx_event`, `approx_cutoff`, `approx_positivity`, `approx_population`, `approx_dichotomised`,
`approx_region`, `unnamed_covariates`, `role_symmetric`.

## 5. Worked examples (from the development sample and probe; not test material)

| Claim | Label |
|---|---|
| "Tau PET positivity frequency estimates increased across MCI and AD dementia clinical diagnoses (43% ... and 79% ...)." | T: exposure `tau_temporal_metaroi_suvr` higher; outcome diagnosis worse, or level Dementia vs [MCI]; `approx_positivity` |
| "Among cognitively unimpaired participants, ... tau PET positivity ... increased from 3% at 60 years to 19% at 90 years." | T: exposure age higher; outcome `tau_temporal_metaroi_suvr` higher; population diagnosis CN; `approx_positivity` |
| "The combination of Aβ PET positivity and tau PET positivity was associated with a high risk of clinical progression" | U-form `compound_group` |
| "Greater worry was not associated with tau deposition in CU older adults." | U-form `null` (precedence over U-dict) |
| "Left temporal tau was associated with worse language (B = 1.4, p < 0.0001)." | U-dict `cognition_domain` |
| "In the full cohort analysis, right temporal tau was associated with worse behavior" | U-dict `pet_region_absent` (first missing quantity) |
| "Composite SUVR was a significant predictor of conversion from MCI to AD dementia." (study restricted to MCI) | T: "In patients with MCI, ..." prefix; exposure `amyloid_cortical_composite_suvr` higher; outcome `progressed_to_worse_diagnosis` worse; population MCI; `approx_event` |
| "Prediction accuracies (Harrell's c) showed step-wise significant increases from Cox-SUVR ... to ..." | U-form `prediction` |
| "Higher tau was associated with lower MMSE in A+ but not in A− individuals." | T: modification; exposure tau meta-ROI higher; outcome mmse worse; modifier `amyloid_positive`; stronger_in inside |
| "APOE ε4 carriers had higher global amyloid than non-carriers." | T: exposure group `apoe4_carrier`; outcome `amyloid_cortical_composite_suvr` higher (also accepted: exposure `apoe4_count` higher) |
| "Amyloid PET SUVR correlated with tau PET SUVR (r = 0.52)." | T: association amyloid composite higher -> tau meta-ROI higher; `role_symmetric` |

## 6. Additions after freezing

(none)

## Appendix A. Data dictionary `c1d1559108a5` (what the typing agent sees; [worse/better] = outcome with system polarity)

Named subgroups: `amyloid_positive` (composite SUVR >= 1.11 florbetapir / >= 1.08 florbetaben), `amyloid_negative`,
`apoe4_carrier` (apoe4_count >= 1), `apoe4_noncarrier`, `female`, `male`, `age_at_least` (age >= value),
`age_below` (age < value). Categorical levels: sex (Female, Male); amyloid_tracer (AV45, FBB); diagnosis (CN, MCI,
Dementia).

- `person_code`: Pseudonymous participant code (one row per participant)
- `age`: Age in years at the anchor date (anchor = baseline amyloid PET, else baseline tau PET, else baseline FDG PET)
- `sex`: Sex (Male / Female)
- `education_years`: Years of formal education
- `apoe4_count`: Number of APOE e4 alleles (0, 1, 2)
- `amyloid_tracer`: Amyloid PET tracer of the baseline amyloid scan (AV45 = florbetapir, FBB = florbetaben)
- `amyloid_cortical_composite_suvr`: Baseline amyloid PET cortical composite SUVR (frontal, cingulate, lateral parietal, lateral temporal; whole-cerebellum reference); tracer-specific scale
- `amyloid_suvr_precuneus`: Baseline amyloid PET SUVR in the bilateral precuneus (FastSurfer DKT/aseg region)
- `amyloid_suvr_posteriorcingulate`: Baseline amyloid PET SUVR in the bilateral posteriorcingulate (FastSurfer DKT/aseg region)
- `amyloid_suvr_isthmuscingulate`: Baseline amyloid PET SUVR in the bilateral isthmuscingulate (FastSurfer DKT/aseg region)
- `amyloid_suvr_medialorbitofrontal`: Baseline amyloid PET SUVR in the bilateral medialorbitofrontal (FastSurfer DKT/aseg region)
- `amyloid_suvr_superiorfrontal`: Baseline amyloid PET SUVR in the bilateral superiorfrontal (FastSurfer DKT/aseg region)
- `amyloid_suvr_inferiorparietal`: Baseline amyloid PET SUVR in the bilateral inferiorparietal (FastSurfer DKT/aseg region)
- `amyloid_suvr_middletemporal`: Baseline amyloid PET SUVR in the bilateral middletemporal (FastSurfer DKT/aseg region)
- `amyloid_suvr_lateraloccipital`: Baseline amyloid PET SUVR in the bilateral lateraloccipital (FastSurfer DKT/aseg region)
- `tau_temporal_metaroi_suvr`: Baseline tau PET (AV1451 / flortaucipir) temporal meta-ROI SUVR (entorhinal, amygdala, parahippocampal, fusiform, inferior and middle temporal; inferior cerebellar grey reference)
- `tau_suvr_entorhinal`: Baseline tau PET SUVR in the bilateral entorhinal (FastSurfer DKT/aseg region)
- `tau_suvr_parahippocampal`: Baseline tau PET SUVR in the bilateral parahippocampal (FastSurfer DKT/aseg region)
- `tau_suvr_amygdala`: Baseline tau PET SUVR in the bilateral amygdala (FastSurfer DKT/aseg region)
- `tau_suvr_hippocampus`: Baseline tau PET SUVR in the bilateral hippocampus (FastSurfer DKT/aseg region)
- `tau_suvr_fusiform`: Baseline tau PET SUVR in the bilateral fusiform (FastSurfer DKT/aseg region)
- `tau_suvr_inferiortemporal`: Baseline tau PET SUVR in the bilateral inferiortemporal (FastSurfer DKT/aseg region)
- `tau_suvr_precuneus`: Baseline tau PET SUVR in the bilateral precuneus (FastSurfer DKT/aseg region)
- `tau_suvr_lateraloccipital`: Baseline tau PET SUVR in the bilateral lateraloccipital (FastSurfer DKT/aseg region)
- `fdg_metaroi_suvr`: Baseline FDG PET meta-ROI SUVR (inferior parietal, posterior and isthmus cingulate, inferior temporal; pons/vermis reference)
- `fdg_suvr_posteriorcingulate`: Baseline FDG PET SUVR in the bilateral posteriorcingulate (FastSurfer DKT/aseg region)
- `fdg_suvr_isthmuscingulate`: Baseline FDG PET SUVR in the bilateral isthmuscingulate (FastSurfer DKT/aseg region)
- `fdg_suvr_precuneus`: Baseline FDG PET SUVR in the bilateral precuneus (FastSurfer DKT/aseg region)
- `fdg_suvr_inferiorparietal`: Baseline FDG PET SUVR in the bilateral inferiorparietal (FastSurfer DKT/aseg region)
- `fdg_suvr_inferiortemporal`: Baseline FDG PET SUVR in the bilateral inferiortemporal (FastSurfer DKT/aseg region)
- `fdg_suvr_superiorfrontal`: Baseline FDG PET SUVR in the bilateral superiorfrontal (FastSurfer DKT/aseg region)
- `hippocampus_volume_mm3`: Bilateral hippocampal volume (mm^3) from FastSurfer on the T1 MRI closest to the anchor date
- `brain_mask_volume_mm3`: FastSurfer brain-mask volume (mm^3), used as the intracranial-volume (head size) proxy
- `hippocampus_icv_ratio`: Hippocampal volume divided by the brain-mask (intracranial) volume, x 1000
- `amyloid_scan_years_from_anchor`: Years between the baseline amyloid PET and the anchor date
- `tau_scan_years_from_anchor`: Years between the baseline tau PET and the anchor date
- `fdg_scan_years_from_anchor`: Years between the baseline FDG PET and the anchor date
- `diagnosis` [worse/better]: Clinical diagnosis at the anchor date (CN = cognitively normal, MCI = mild cognitive impairment, Dementia)
- `mmse` [worse/better]: Mini-Mental State Examination total score at the anchor date (0-30, higher = better)
- `cdr_sb` [worse/better]: Clinical Dementia Rating sum of boxes at the anchor date (0-18, higher = worse)
- `cdr_global` [worse/better]: Global Clinical Dementia Rating at the anchor date (0, 0.5, 1, 2, 3)
- `adas_cog13` [worse/better]: ADAS-Cog 13-item total score at the anchor date (0-85, higher = worse)
- `mmse_slope_per_year` [worse/better]: Annualised change in MMSE from the anchor date onward (points per year; negative = decline)
- `cdr_sb_slope_per_year` [worse/better]: Annualised change in CDR sum of boxes from the anchor date onward (points per year; positive = decline)
- `adas_cog13_slope_per_year` [worse/better]: Annualised change in ADAS-Cog 13 from the anchor date onward (points per year; positive = decline)
- `followup_years`: Years of clinical follow-up after the anchor date (CDR visits)
- `n_followup_visits`: Number of CDR visits used for the slope
- `progressed_to_worse_diagnosis` [worse/better]: 1 if any later diagnosis (>= 6 months after anchor) is worse than the anchor diagnosis, 0 if not, empty if no follow-up diagnosis
