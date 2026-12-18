# Notes on this release

## Analysis plans

`analysis_plans/` holds the analysis plan of each experiment with its amendments, as text files. The plans use the
working names of the experiment folders; the table below maps them to the folders of this repository.

| Working name | Folder |
|---|---|
| `fig_mech` | `experiments/1_sequential_agent/decisive_subtest/` |
| `fig_dr` | `experiments/1_sequential_agent/direction_instruction/` |
| `fig_fx` | `experiments/1_sequential_agent/frontier_models/` |
| `fig_nh` | `experiments/1_sequential_agent/health_survey/` |
| `gng2_popper_typeI` | `experiments/1_sequential_agent/imaging_test_beds/` |
| `fig_sx` | `experiments/1_sequential_agent/intended_analysis/` |
| `fig_ms` | `experiments/1_sequential_agent/same_claims_shuffled/` |
| `fig_xd` | `experiments/1_sequential_agent/social_science_and_genetics/` |
| `fig_af` | `experiments/2_other_agents_and_models/agent_frameworks/` |
| `fig_ni` | `experiments/2_other_agents_and_models/claims_written_by_people/` |
| `fig_ga` | `experiments/2_other_agents_and_models/one_shot_agent/` |
| `fig_om` | `experiments/2_other_agents_and_models/open_models/` |
| `fig_fr` | `experiments/2_other_agents_and_models/trained_agent/` |
| `fig_val` | `experiments/3_record_checks/consistency_checks/` |
| `fig_xo` | `experiments/3_record_checks/exclusive_claims/` |
| `fig_xg` | `experiments/3_record_checks/extended_grammar/` |
| `scripts` | `experiments/4_published_claims/evalue_calibration/` |
| `fig_ft` | `experiments/4_published_claims/full_text_analyses/` |
| `fig3_audit` | `experiments/4_published_claims/imaging_audit/` |
| `fig2_external` | `experiments/4_published_claims/literature_typing/` |
| `fig_ap` | `experiments/4_published_claims/records_for_analysts/` |
| `fig2_typed` | `typed_falsification/` |
| `provenance` | `docs/analysis_plans/` |

## What is not in the repository

- **Cohort data.** Participant-level data of the ten cohorts and of the institutional data set are held under the data
  use agreement of each study and cannot be redistributed. The harmonization code in `experiments/4_published_claims/imaging_audit/scripts/harmonise/`
  rebuilds the analysis tables from each cohort's own release. The registry that assigned participants to roles is not
  included.
- **Data sets derived from cohort data**: the permutation-null tables and the structured-null and spike-in data sets.
  Their generators are included. The synthetic replicas in `experiments/1_sequential_agent/frontier_models/data/synth_D/` were built from aggregate statistics
  only and are included; the cohort aggregates behind the table are not. The cohort-level mean spill fractions of the
  planted signals (`experiments/1_sequential_agent/frontier_models/synth/spill_means.json`; means over people for each target and region, and the two counts)
  are included, so that `experiments/1_sequential_agent/frontier_models/scripts/fx_e3syn.py` rebuilds the synthetic spike-in and localization units.
- **Public data** (NHANES, NLSY79 as packaged in DiscoveryBench, 1000 Genomes) are not redistributed; the download and
  build scripts are included.
- **Transcripts of the agents and raw model outputs.** They can contain values printed from cohort data. The run-level
  tables keep verdicts, P values and the agents' descriptions of their sub-tests; free-text output columns were removed.
- **Texts of published papers.** The full texts retrieved for the full-text check and the units of the AI-analyst
  experiment, which contain sections of the papers, are not redistributed; PubMed and PubMed Central identifiers are
  given (`experiments/4_published_claims/full_text_analyses/audited_claims_fulltext.csv`) and `experiments/4_published_claims/full_text_analyses/scripts/fetch_fulltext.py` retrieves the open texts again.
- **Code of the two agent frameworks.** They were run from their public repositories at the commits given in the
  Supplementary Methods.
- **Individual annotators' forms and labels**, and the claims written by people for the wording test with their briefs.
  The guideline, the consensus reference records and the agreement summaries are included.
- **Code that connected to the interfaces of the hosted models** (clients, logging layer and launch scripts). The agents,
  prompts and job lists are those used for the open-weight models.

Material that is not here is available from the corresponding author on reasonable request, where the data use
agreements allow it.

## Local resources

Paths to local resources are written as placeholders: `<COHORT_DATA>`, `<WEIGHTS>`, `<ENVS>`, `<REGISTRY>`, `<SHARED>`,
`<SCRATCH>`, `<WORK>` and `<ACCOUNT>`; in the shell scripts, the environments and the model weights are read from the
environment variables `ENVS` and `WEIGHTS`. Slurm scripts are as run on the authors' cluster.

## Checking the records

The SHA-256 values in the analysis plans are those of the files as written and run. For this release, local
paths, model identifiers and access details, internal run keys, names of people other than the authors, prices and
internal notes were removed or replaced in the copies in this repository, and quoted instructions of the corresponding
author were removed with their dates kept. An edited file therefore no longer matches its recorded hash.
`release_edits.tsv` lists every edited or renamed file with both values (as written and as released); the
unedited files are available to editors on request. Removed passages are marked `[model-access detail removed]`,
`[model-access script, not released]`, `[revision removed]`, `[amount removed]` or `[redacted]`. The documents also
name files that are not in this release (see above).

In the documents, "rater 1" and "rater 2" are the two human raters of the 40-claim check and X.L. adjudicated their
disagreements.
