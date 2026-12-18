# Typed falsification: the method

A language model reads one claim and the data dictionary (column names, descriptions and subgroup definitions; no data
rows) and returns a typed record. Fixed code validates the record, sets the sign of the effect from a polarity table,
compiles the record into one one-sided test and runs it. A claim without a usable record remains untested.

| File | What it is |
|---|---|
| `prompts/system_A1.txt` | The system prompt: the grammar with eight worked examples from an unrelated dictionary |
| `grammar/columns.json`, `grammar/subgroups.json` | The columns a record may name and the subgroups defined by the system |
| `grammar/polarity.json` | The direction of each outcome that means a worse clinical state |
| `scripts/typed_core.py` | `compile_record()` validates a record and returns its test specification; `execute()` runs the test; `spec_key()` gives the canonical key used to compare two records |
| `scripts/typed_client.py` | The single model call that writes the record (one retry if the reply does not compile) |
| `scripts/execute_runs.py`, `scripts/score_typing.py` | Run the compiled tests of a model on the test-bed tables and score its records against the reference records |
| `units/units.jsonl`, `gold/` | The 1,022 imaging tasks and their reference records |
| `results/` | Per-model typing and execution tables |
| `quickstart.py` | Compiles one record and runs it on the public synthetic table |

A record names a claim type and its elements:

```json
{"type": "comparison",
 "exposures": [{"column": "tau_suvr_entorhinal", "direction": "higher"},
               {"column": "tau_suvr_hippocampus", "direction": "higher"}],
 "stronger": 0,
 "outcome": {"column": "mmse_slope_per_year", "direction": "worse"}}
```

The four claim types are association, independent association, comparison and modification. The fifth type, exclusive
association, with its prompt and test, is in `experiments/3_record_checks/exclusive_claims/` (`prompts/system_A1x.txt`, `scripts/cores/`). The prompt in which
the model writes the coefficient sign itself (`prompts/system_A2.txt`) is the ablation of Extended Data Fig. 2. The
written conventions used for published claims are in `experiments/4_published_claims/literature_typing/prompts/`, and the record types added for the
health-survey claims in `experiments/3_record_checks/extended_grammar/` and `experiments/1_sequential_agent/health_survey/grammar/`.
