# experiments/1_sequential_agent/direction_instruction — "direction" control for the sequential agent (DR arm)

Plan, design and hashes: `provenance/prespecified_DR.txt` (frozen 2026-12-14 12:56 EST, before any model run of the arm).
Aggregates only; no script prints a table row or any text of a run.

| Path | Content |
|---|---|
| `prompts/direction_block.txt` | The one block of text added to the framework's test-design prompt |
| `scripts/popper_runner_dr.py` | Wrapper: imports the frozen runner of the field, inserts the block into the prompt template in memory, calls the runner |
| `scripts/dr_build_units.py`, `units/units_dr.jsonl` | 492 units (parts i-iv) with the paths of the original-prompt and direction-prompt results; job lists in `results/<exp>/jobs.jsonl` |
| `scripts/dr_run_batch.py`, `dr_worker.sbatch`, `dr_worker_body.sh`, `dr_chain.sh` | Driver and Slurm jobs (profile xn, then ad) |
| `scripts/dr_prompt_check.py` | Counts logged test-design requests that contain the block |
| `scripts/dr_status.py`, `dr_finish.sh`, `analyze_dr.py` | Completeness; final step; frozen analysis -> `results/DR_endpoints.csv`, `DR_summary.txt` |
| `results/_mock/` | Pre-freeze test of the analysis with the original runs standing in (not results) |

When the GPU jobs are done: `bash experiments/1_sequential_agent/direction_instruction/scripts/dr_finish.sh`.
