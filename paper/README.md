# Figures, tables and supplementary data

`figures/` holds one script per figure (`make_fig1.py` ... `make_fig5.py`, `make_ed1.py` ... `make_ed5.py` for Extended
Data, `make_supp1.py` ... `make_supp8.py` for Supplementary Figures), the shared style (`paperstyle.py`, `edstyle.py`,
`schematics.py`) and the Source Data of each figure (`figures/source_data/`). `tables/` holds the code of Table 1, of
Supplementary Table 13 and of the group fields of Supplementary Tables 5 and 6. `supplementary/` holds Supplementary Tables 1, 2, 5 and 6 and Supplementary Data 1 as CSV files.

The scripts read aggregate and per-run result tables from the experiment folders; they run from the repository root
without cohort data and need matplotlib and openpyxl besides the packages of the quick start. Three of them need more
than this repository holds: `make_fig4.py` computes panel f from the per-claim replies of four typing runs, which are
raw model outputs and are not released (the values of the panel are in `figures/source_data/Fig4.xlsx`); and
`make_table1.py` and `make_supp_table13.py` write LaTeX fragments into `paper/latex/sections/`, a folder of the
manuscript source.

## Which script makes which display item

| Display item | Script | Folders it reads (experiment folders are under `experiments/`) |
|---|---|---|
| Fig. 1 | `paper/figures/make_fig1.py` | `1_sequential_agent/health_survey/`, `1_sequential_agent/imaging_test_beds/`, `1_sequential_agent/intended_analysis/`, `1_sequential_agent/same_claims_shuffled/`, `1_sequential_agent/social_science_and_genetics/`, `2_other_agents_and_models/one_shot_agent/`, `3_record_checks/consistency_checks/` |
| Fig. 2 | `paper/figures/make_fig2.py` | `1_sequential_agent/decisive_subtest/` |
| Fig. 3 | `paper/figures/make_fig3.py` | `1_sequential_agent/frontier_models/`, `1_sequential_agent/health_survey/`, `1_sequential_agent/social_science_and_genetics/`, `2_other_agents_and_models/agent_frameworks/`, `2_other_agents_and_models/open_models/`, `3_record_checks/consistency_checks/`, `3_record_checks/exclusive_claims/`, `typed_falsification/` |
| Fig. 4 | `paper/figures/make_fig4.py` | `1_sequential_agent/frontier_models/`, `4_published_claims/literature_typing/` |
| Fig. 5 | `paper/figures/make_fig5.py` | `4_published_claims/full_text_analyses/`, `4_published_claims/imaging_audit/` |
| Table 1 | `paper/tables/make_table1.py` | `2_other_agents_and_models/agent_frameworks/`, `4_published_claims/full_text_analyses/` |
| Table 1d (cohort counts) | `paper/tables/table1_cohort_counts.py` | `4_published_claims/imaging_audit/` |
| Extended Data Fig. 1 | `paper/figures/make_ed1.py` | `1_sequential_agent/frontier_models/`, `1_sequential_agent/health_survey/`, `1_sequential_agent/imaging_test_beds/`, `1_sequential_agent/social_science_and_genetics/` |
| Extended Data Fig. 2 | `paper/figures/make_ed2.py` | `4_published_claims/literature_typing/`, `typed_falsification/` |
| Extended Data Fig. 3 | `paper/figures/make_ed3.py` | `1_sequential_agent/health_survey/`, `1_sequential_agent/social_science_and_genetics/`, `2_other_agents_and_models/agent_frameworks/`, `2_other_agents_and_models/one_shot_agent/`, `2_other_agents_and_models/open_models/`, `typed_falsification/` |
| Extended Data Fig. 4 | `paper/figures/make_ed4.py` | `4_published_claims/imaging_audit/`, `4_published_claims/literature_typing/` |
| Extended Data Fig. 5 | `paper/figures/make_ed5.py` | `1_sequential_agent/health_survey/` |
| Supplementary Fig. 1 | `paper/figures/make_supp1.py` | `1_sequential_agent/health_survey/`, `1_sequential_agent/imaging_test_beds/`, `1_sequential_agent/same_claims_shuffled/`, `1_sequential_agent/social_science_and_genetics/`, `2_other_agents_and_models/one_shot_agent/`, `3_record_checks/consistency_checks/` |
| Supplementary Fig. 2 | `paper/figures/make_supp2.py` | `1_sequential_agent/frontier_models/`, `1_sequential_agent/health_survey/` |
| Supplementary Fig. 3 | `paper/figures/make_supp3.py` | `1_sequential_agent/decisive_subtest/`, `1_sequential_agent/imaging_test_beds/` |
| Supplementary Fig. 4 | `paper/figures/make_supp4.py` | `1_sequential_agent/decisive_subtest/` |
| Supplementary Fig. 5 | `paper/figures/make_supp5.py` | `3_record_checks/consistency_checks/`, `4_published_claims/imaging_audit/` |
| Supplementary Fig. 6 | `paper/figures/make_supp6.py` | `4_published_claims/imaging_audit/` |
| Supplementary Fig. 7 | `paper/figures/make_supp7.py` | `4_published_claims/imaging_audit/` |
| Supplementary Fig. 8 | `paper/figures/make_supp8.py` | `1_sequential_agent/frontier_models/`, `1_sequential_agent/imaging_test_beds/` |
| Supplementary Table 13 | `paper/tables/make_supp_table13.py` | the table next to the script |
| Supplementary Tables 5 and 6 (group fields) | `paper/tables/add_st5_st6_fields.py` | `4_published_claims/imaging_audit/` |

## Reproducing the reported results

- **Agent comparisons.** The DiscoveryBench implementation check with Qwen3.8-27B is in
  `experiments/1_sequential_agent/imaging_test_beds/results/summary_typeI.csv`. The one-shot agent's support decisions and the alternative
  score based on the reported P value are in `experiments/2_other_agents_and_models/one_shot_agent/results/GA_endpoints.csv`. The paired comparison
  after reversing the outcome coding is in `experiments/2_other_agents_and_models/one_shot_agent/results/GA_R_summary.txt`.
- **Main comparison with one model.** `experiments/2_other_agents_and_models/agent_frameworks/results/S2_decisions_q38.csv` holds the binary decision of the reference
  test, typed falsification, the one-shot agent, the two agent frameworks and the sequential agent on every one of the
  600 realistic false and 232 true claims, with the status of each run (usable record, verdict returned). The counts of
  Table 1b, Extended Data Fig. 3a and Supplementary Table 9 and the overlap between approaches
  (`experiments/2_other_agents_and_models/agent_frameworks/results/S2_overlap_summary.txt`) follow from this table. `experiments/2_other_agents_and_models/agent_frameworks/scripts/af_decisions.py` rebuilds it from the
  per-run files, which are not released.
- **Audit of published Alzheimer's claims.** `experiments/4_published_claims/imaging_audit/results/audit_sv/` is the audit reported in the paper (154 of
  241 claims supported): the ten paper-cohort pairs confirmed by the source-cohort check are treated as source cohorts.
  `experiments/4_published_claims/imaging_audit/results/audit/` is the first run, before that check (155 of 242). Supplementary Tables 5 and 6, Supplementary
  Data 1 and the figure scripts read `audit_sv` by default (`FIG3_AUDIT_SUBDIR=results/audit` selects the first run).
  `experiments/4_published_claims/imaging_audit/scripts/run_sv.sh` rebuilds the curated arm from the released per-test tables; its steps for the arm of the
  model's uncurated drafts also need `CONF_raw_tests.csv` and `CONF_pperm_raw_tests.csv`, the per-test tables of that
  arm, which are not released (their per-claim summaries `CONF_raw_claims.csv` and `CONF_raw_summary.txt` are).
  The shared-block analysis and the fixed-participant scale comparison are in `CB_common_blocks.csv` and
  `CB_measure_pairs_same_people.csv` in `experiments/4_published_claims/imaging_audit/results/audit_sv/`. Supplementary Table 6 gives the
  individual readings on their original analysis samples. The fixed-participant comparison requires both
  outcome measures in the same people and is reported as aggregate counts.
- **Audit of published NHANES claims.** Supplementary Table 1 and Extended Data Fig. 5 are rebuilt from the
  released files in `experiments/1_sequential_agent/health_survey/audit/results/` (including the per-claim tables written by
  `experiments/1_sequential_agent/health_survey/audit/scripts/write_release_tables.py`). Rerunning `experiments/1_sequential_agent/health_survey/audit/scripts/nh_analyze.py` from scratch needs
  the corpus and the run folders: the corpus is fetched again from PubMed and the NCHS catalogue
  (`fetch_pubmed.py`, `fetch_cdc_catalog.py`, `fetch_docs.py`, `build_corpus.py`); extraction and typing are rerun with
  a locally served model (`nh_extract.py`, `nh_type.py`); the survey-weighted tests are rerun on the downloaded public
  files (`download_nhanes.py`, `nh_execute.py`, `nh_svy_execute.R`, which needs R and the survey package).
- **Typed-claim tables.** `typed_falsification/scripts/gt_tables.py` reads the released per-unit tables from the repository root
  (or `--root <dir>`) and rewrites `typed_falsification/results/GT_tables.csv`; `typed_falsification/scripts/write_st7.py` writes
  Supplementary Table 2 from it.
