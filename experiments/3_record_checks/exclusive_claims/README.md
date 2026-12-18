# experiments/3_record_checks/exclusive_claims — "only in" versus "stronger in" (XO arm)

Plan, design, gate and hashes: `provenance/prespecified_XO.txt` (frozen 2026-12-13 23:29 EST, before any model run; note
XO-N1 = prompt A1x frozen). Aggregates only; no table row is printed by any script.

| Path | Content |
|---|---|
| `scripts/xo_worlds.py`, `xo_generate.py`, `worlds_xo.json` | Worlds F3u (association in both groups, twice as strong inside the group) and their 36 datasets (`data/`, `data/MANIFEST.tsv`), made by each field's own generator functions |
| `scripts/xo_make_cores.py`, `cores/`, `xo_core.py`, `xo_core_tests.py` | Copies of the four typed cores with the added claim type `exclusive`; tests (identity with the frozen cores on all 2,202 units) |
| `scripts/xo_build_units.py`, `units/` | 72 new units, the 252 existing F3 units with claim kind, all 2,202 existing units; job lists in `results/xo_q38_{pp,os}_*/jobs.jsonl` |
| `scripts/xo_gate.py`, `results/XO_gate.csv` | Validity gate (CPU) |
| `scripts/xo_cpu_arms.py`, `results/XO_reference.csv` | Reference tests (exclusive test for 'only', interaction test otherwise) |
| `prompts/system_A1x.txt`, `dev/` | Extended prompt; development sentences, dictionary and versions |
| `scripts/xo_typed_client.py`, `xo_execute.py`, `typed/` | Typing client, execution of typed records, run files and results |
| `scripts/xo_run_batch.py`, `xo_worker.sbatch`, `xo_worker_body.sh`, `xo_chain.sh` | Agent driver and Slurm jobs |
| `scripts/xo_status.py`, `xo_finish.sh`, `analyze_xo.py` | Completeness check; final step; frozen analysis -> `results/XO_endpoints.csv`, `XO_summary.txt` |

When the GPU jobs are done: `bash experiments/3_record_checks/exclusive_claims/scripts/xo_finish.sh`.
