# M4 occlusion - result (2026-12-02)

Prereg: `provenance/prespecified_OC.txt` (frozen 11:28, sha256 cf4d3ba6...; infra note appended). Analysis run once with the
frozen `scripts/oc_analyze.py` (sha256 02df6518...). Full numbers: `results/OC_summary.txt`; matrices and per-edit tables:
`results/OC_A_matrix.csv`, `OC_A_units.csv`, `OC_B_units.csv`. Draft figure: `figures/SuppFig_occlusion.{pdf,png,svg,tiff}`,
legend draft `figures/SuppFig_occlusion_legend.md`, source data `figures/source_data_{a,b}.csv`.

## Run
5,487 typing requests (Qwen3.8-27B rev 37561816, profile q38main, arm A1, frozen prompt and client code), one RTX PRO 6000
Blackwell (gpu_devel, job 35461362), 57 min, 95.6 requests/min, 1,225 completion tokens/s; 0 request errors; status ok
4,062, untypable 1,424, invalid 1.

## Reading (set A, prespecified): SPECIFIC
Own field changed or no test, primary edits (n; Clopper-Pearson 95% CI):
- direction word flipped 89/89 = 1.000 [0.959, 1.000]
- exposure removed 137/140 = 0.979 [0.939, 0.996] (all as "no test": the model declines rather than guessing an exposure)
- outcome removed 134/140 = 0.957 [0.909, 0.984] (all as "no test")
- adjustment phrase deleted 57/57 = 1.000 [0.937, 1.000] (adjustment 57, claim type 50)
- comparator deleted 36/36 = 1.000 [0.903, 1.000] (exposure 36, type 36)
- modifier deleted 30/30 = 1.000 [0.884, 1.000] (modifier + type 16, no test 14)
Largest off-diagonal cell: direction flip -> adjustment 9/89 = 0.101, all in F1-implicit claims (open adjustment set "other
measured imaging, genetic or demographic variables"); the three unoccluded repeats already disagreed on the adjustment set
for 11 of 140 claims, so this cell is at the run-to-run noise of that field. Next: modifier -> direction 2/30 = 0.067. No
cell > 0.15.
Direction changed although no direction word was edited (exposure, adjustment, comparator, modifier edits): 2/263 = 0.008
[0.001, 0.027].

Secondary (descriptive): deleting "Higher" never changed the direction (0/60; "higher" is the default reading); deleting
"Lower" changed it in only 5/26 = 0.19 [0.07, 0.39] - for FDG and hippocampal volume the model kept "lower" without the
word (prior knowledge of the expected direction), but not for superior frontal FDG (2/2 changed). Removing the outcome
concept but keeping its operational definition changed nothing (0/140); deleting the definition but keeping "cognitive
decline" changed the outcome in 3/140 and gave no test in 7/140: the outcome column is read from either.

## Set B (descriptive)
Published claims (set L, testable): modal unoccluded record compiled for 97/123 (status differed across the 3 repeats for
10 claims); 1,649 single-word deletions: any change or no test 0.315 [0.293, 0.338]; outcome 0.096 [0.082, 0.111], exposure
0.086 [0.072, 0.100], no test 0.144 [0.128, 0.162], population 0.022, adjustment 0.018, type 0.015, direction 0.007
(11/1,649), modifier 0.001. Median share of sensitive words per claim 0.28 (IQR 0.13-0.43). Direction changes: 5/11 from a
direction-lexicon word; non-lexicon deletions changed the direction in 6/1,513 = 0.004 [0.001, 0.009].
Benchmark E1 claims (free wording): 624 deletions, any change or no test 0.123 [0.099, 0.152]; direction changes 12/12 from
lexicon words, 0/516 otherwise.

## Baselines and reproduction
Set A: 140/140 compiled; repeats disagreed on some field for 12/140 (adjustment 11, direction 1); modal record identical
to the original Fig. 2 production record for 130/140 = 0.929 [0.873, 0.965]. E1: 50/50, no disagreement, 50/50 identical.
Set L: 106/123 = 0.862 [0.788, 0.917] identical to the original Fig. 3 typing (L_A1_q38).

## Deviations from the brief / notes
- The 50 E1 benchmark claims have no template, so they were word-occluded (set B), not slot-occluded; set A = the 140
  templated claims.
- Primary direction edit is the antonym flip (deletion cannot test a default reading); deletion is reported.
- "Own" includes "no test" (removing the exposure or outcome should leave no test) and claim type for adjustment,
  comparator and modifier phrases (written into the prereg before results).
- Production ran on gpu_devel with --mem=60G given on the command line (sbatch file unchanged); smoke output not reused.
- Figure QA flags two overlaps between bounding boxes of rotated column headers in panel a; visually clear.
- Nothing integrated into the paper.
