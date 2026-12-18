# Experiments

One folder per experiment, grouped by the section of the Results that reports it. Each folder keeps its own layout:
`scripts/` (generators, runners and analyses), `units/` or job lists, `prompts/` where the experiment adds one, and
`results/` (aggregate and per-run tables; no transcripts). Several folders have a README of their own.

The method itself is in [`../typed_falsification/`](../typed_falsification/) and the benchmark that packages the test
beds is in [`../structnull/`](../structnull/).

## 1_sequential_agent — shuffling can conceal a mismatch between a claim and its test (Results 2.1)

| Folder | Content | Figure and table scripts that read it |
|---|---|---|
| `imaging_test_beds/` | Alzheimer's imaging test beds (shuffled outcomes, realistic false claims, planted signals, re-coded outcome): specifications, generators, validity gates and reference tests; the runner of the sequential agent with its patch for locally served models (`popper_patch/`); run-level results | Fig. 1, Extended Data Fig. 1, Supplementary Fig. 1, Supplementary Fig. 3, Supplementary Fig. 8 |
| `social_science_and_genetics/` | The same design on NLSY79 and on 1000 Genomes genotypes with simulated phenotypes; typed falsification and the agents on both | Fig. 1, Fig. 3, Extended Data Fig. 1, Extended Data Fig. 3, Supplementary Fig. 1 |
| `health_survey/` | The NHANES test bed; frontier models on it (`fx/`); the audit of published NHANES claims (`audit/`) | Fig. 1, Fig. 3, Extended Data Fig. 1, Extended Data Fig. 3, Extended Data Fig. 5, Supplementary Fig. 1, Supplementary Fig. 2, Supplementary Table 1 |
| `frontier_models/` | Frontier models on synthetic replicas of the imaging test beds; the synthetic table (`data/synth_D/`) | Fig. 3, Fig. 4, Extended Data Fig. 1, Supplementary Fig. 2, Supplementary Fig. 8 |
| `same_claims_shuffled/` | The realistic false claims again on copies of their own tables with the outcome shuffled | Fig. 1, Supplementary Fig. 1 |
| `decisive_subtest/` | Evidence accumulated by the sequential test and the sub-test that decides a run; editing one phrase of a claim at a time (`occlusion/`) | Fig. 2, Supplementary Fig. 3, Supplementary Fig. 4 |
| `intended_analysis/` | Both agents given the intended analysis; the reference record compiled with one element removed (`fa/`) | Fig. 1 |
| `direction_instruction/` | The sequential agent with one instruction on the direction of evidence added to its test-design prompt | Supplementary Note 2 |

## 2_other_agents_and_models — false support varies less across models with typed falsification (Results 2.2)

| Folder | Content | Figure and table scripts that read it |
|---|---|---|
| `one_shot_agent/` | An agent that chooses one test and reports its own verdict | Fig. 1, Extended Data Fig. 3, Supplementary Fig. 1 |
| `agent_frameworks/` | Two published agent frameworks on the same tasks; the per-claim decisions of every approach with one model (`results/S2_decisions_q38.csv`) | Fig. 3, Table 1, Extended Data Fig. 3, Supplementary Table 9 |
| `open_models/` | Further open-weight models under typed falsification, the one-shot agent and the sequential agent | Fig. 3, Extended Data Fig. 3, Supplementary Tables 2, 13 |
| `trained_agent/` | A trained hypothesis-testing agent run through its released harness | Supplementary Table 7 |
| `claims_written_by_people/` | Claims written by researchers from descriptions of the findings (code and aggregate results) | Supplementary Table 3 |

## 3_record_checks — which errors can record checks reveal before analysis? (Results 2.3)

| Folder | Content | Figure and table scripts that read it |
|---|---|---|
| `consistency_checks/` | Records checked without data (reversed comparisons, reworded claims); opposite claims on the same table; the sequential decision against the written conclusion; summaries of the checks by raters and by other models | Fig. 1, Fig. 3, Supplementary Fig. 1, Supplementary Fig. 5 |
| `exclusive_claims/` | Claims that an association holds only in a group or is stronger in it: the new worlds, the fifth claim type with its test and prompt | Fig. 3, Supplementary Table 8 |
| `extended_grammar/` | Record types beyond Alzheimer's imaging, developed on held-out datasets and used for the health-survey claims | Methods (extended grammar) |

## 4_published_claims — which published claims can be tested, and how readings change the verdict (Results 2.4–2.5)

| Folder | Content | Figure and table scripts that read it |
|---|---|---|
| `literature_typing/` | Published Alzheimer's PET claims: annotation guideline, claim sets with PubMed identifiers and reference records, written conventions, reworded test-bed claims, the human typing check (`human_round2/`) | Fig. 4, Extended Data Fig. 2, Extended Data Fig. 4, Supplementary Table 4 |
| `imaging_audit/` | Audit of the 266 testable claims in cohorts outside their source cohorts: records and readings, cohort harmonization, executor, e-values, per-claim and per-test results | Fig. 5, Table 1, Extended Data Fig. 4, Supplementary Fig. 5, Supplementary Fig. 6, Supplementary Fig. 7, Supplementary Tables 5, 6, 12, Supplementary Data 1 |
| `full_text_analyses/` | The analyses described in the full texts of audited papers, translated into specifications and re-tested | Fig. 5, Table 1, Supplementary Table 10 |
| `records_for_analysts/` | AI analysts given the abstract, the Methods section or a record of the original analysis | Supplementary Table 11 |
| `evalue_calibration/` | Simulation used to choose the calibrator that converts P values into e-values | Methods (e-value calibrator) |

## Keys of models in file and run names

Hosted models are named by family, as in the paper: Gemini 4, Claude 5.5 and GPT 6. Their keys follow the experiment:
`gemini`, `claude` and `gpt` on the synthetic replicas, with `claude_fx2` and `gpt_fx2` for the second batch of runs
there; `gemini_nh`, `claude_nh` and `gpt_nh` in the health-survey experiments; `gpt_xd` in the social-science and
genetics test beds; `gemini_fw` in the agent-framework and full-text experiments. Keys of open-weight models: `q38`
Qwen3.8-27B, `w30` Qwen3-30B-A3B-Instruct-2507, `gemma4` Gemma-4-31B, `g4_26b` Gemma-4-26B, `g4_e4b` Gemma-4-E4B,
`glimmer` Muse-Glimmer-30B, `huatuo3` HuatuoGPT-3-27B, `medgemma15` MedGemma-1.5-4B, `mg2_26b` MedGemma-2-26B, `mg2_e4b`
MedGemma-2-E4B, `q4_35b` Qwen4-35B-A3B. Serving settings are in the worker scripts; the serving scripts read the
reasoning level of the model from the environment variable `REASONING_EFFORT`.
