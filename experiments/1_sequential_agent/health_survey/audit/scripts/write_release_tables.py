#!/usr/bin/env python3
"""Per-claim tables for the public release (2026-12-13), written from the per-run files of the lab copy.

The release carries no per-run files of the agents, but two outputs of the paper read them:
  - Supplementary Table 3 (experiments/4_published_claims/imaging_audit/scripts/make_supp_tables.py) marks the papers whose specification-C test had no P value;
  - Fig. 5h / Supplementary Table 3 (paper/figures/make_fig5.py, make_supp_tables.py) use the prespecified verdicts of the
    sequential agent with the three frontier models on the 32 executed NHANES claims (agent errors = not supported).
This script writes both as small tables (paper identifiers, model names and verdicts only; public claims, no participant data,
no agent text):
  experiments/1_sequential_agent/health_survey/audit/results/NH_specC_not_estimable.csv     paper_id
  experiments/1_sequential_agent/health_survey/fx/results/audit_pp_verdicts_by_paper.csv    model, paper_id, supported
The consumers read the per-run files when present and these tables otherwise (P3_USE_RELEASE_TABLES=1 forces the tables).
"""
import csv
import json
import sys
from pathlib import Path

P3 = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(P3 / "paper/figures"))
import paperstyle as ps  # noqa: E402

# papers with a specification-C test that ran but had no P value (non-positive design degrees of freedom)
ne = set()
for line in open(P3 / "experiments/1_sequential_agent/health_survey/audit/runs/exec_extended_q38_c/results.jsonl"):
    r = json.loads(line)
    if r.get("status") == "ok" and r.get("p_two") is None:
        ne.add(r["plan_id"].split("_")[0])

S = list(csv.DictReader(open(P3 / "experiments/1_sequential_agent/health_survey/audit/results/NH_audit_supplement.tsv"), delimiter="\t"))
executed = [s["paper_id"] for s in S if s["spec_B"].strip()]
assert len(executed) == 32, len(executed)
ne_exec = sorted(p for p in ne if p in executed)
assert ne_exec == ["NH122", "NH154", "NH211"], ne_exec

with open(P3 / "experiments/1_sequential_agent/health_survey/audit/results/NH_specC_not_estimable.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["paper_id"])
    for p in ne_exec:
        w.writerow([p])

rows = []
for model in ("gemini_nh", "claude_nh", "gpt_nh"):
    for pid in executed:
        fr = ps.nh_run(f"audit_pp_{ps.RK[model]}", f"{pid}_s1.json")
        r = json.load(open(fr))
        rows.append((model, pid, bool(r.get("res")) and not r.get("error")))
with open(P3 / "experiments/1_sequential_agent/health_survey/fx/results/audit_pp_verdicts_by_paper.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "paper_id", "supported"])
    w.writerows(rows)
print("spec-C not estimable:", ne_exec)
for model in ("gemini_nh", "claude_nh", "gpt_nh"):
    print(model, "supported", sum(r[2] for r in rows if r[0] == model), "of", sum(r[0] == model for r in rows))
