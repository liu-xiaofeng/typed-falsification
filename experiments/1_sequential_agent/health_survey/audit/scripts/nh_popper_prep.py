#!/usr/bin/env python3
"""Sequential POPPER (§6d, D5: 1 seed per claim) - data directories and job list for the NH-AUDIT execution set.
Per paper: the typed view (lib/nh_typedview) of the paper's FULL module table (the same columns as the typing
dictionary) restricted to the claim population rows (in_pop), plus the design columns SDMVSTRA, SDMVPSU and the
selected survey weight wt_final (described as such, so the agent may use them); one CSV + DiscoveryBench-style
metadata.json in popper_data/<paper_id>/ (experiments/1_sequential_agent/health_survey/audit only). Hypothesis = exactly the typing hypothesis (claim text +
context line). Jobs -> results/<exp>/jobs.jsonl for scripts/nh_run_batch.py (runner popper_runner_nh.py, task
nh_audit, relevance checker on, POPPER settings as Fig 1 / XD). Prints counts only.
usage: nh_popper_prep.py --exp nh_pp_q38 [--model local-qwen3.8-27b] [--extraction runs/extract_q38] [--only ids]"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

AUD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUD / "lib"))
sys.path.insert(0, str(AUD / "scripts"))
import nh_paper as NP  # noqa: E402
import nh_table as T  # noqa: E402
import nh_typedview as TV  # noqa: E402
from nh_type import build_units, load_extractions  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--model", default="local-qwen3.8-27b")
ap.add_argument("--extraction", default=str(AUD / "runs/extract_q38"))
ap.add_argument("--only", default="")
a = ap.parse_args()
extr = load_extractions(a.extraction)
only = set(a.only.split(",")) if a.only else None
pre = {json.loads(x)["paper_id"]: json.loads(x) for x in open(AUD / "corpus/nh_prescreen.jsonl")}
corpus = {json.loads(x)["paper_id"]: json.loads(x) for x in open(AUD / "corpus/nh_corpus.jsonl")}
units = {u["unit_id"]: u for u in build_units(extr, only)}
d_res = AUD / "results" / a.exp
d_res.mkdir(parents=True, exist_ok=True)
jobs, skipped = [], 0
for pid, u in sorted(units.items()):
    e = extr[pid]
    fl = e.get("flags", {})
    if pre[pid]["prescreen_class"] != "executable_standard" or fl.get("mortality") or fl.get("mixture"):
        skipped += 1
        continue
    spec = NP.paper_spec(corpus[pid], pre[pid], e)
    df, meta = T.build_table(spec)
    cols = [c["name"] for c in u["dictionary"][0]["columns"]]
    tv = TV.convert(df, cols, [str(x) for x in spec["cycles"]])
    for dcol in ("SDMVSTRA", "SDMVPSU", "wt_final"):
        tv[dcol] = df[dcol].values
    tv = tv[df["in_pop"].values == 1]
    pdir = AUD / "popper_data" / pid
    pdir.mkdir(parents=True, exist_ok=True)
    name = f"nhanes_{pid}.csv"
    tv.to_csv(pdir / name, index=False)
    desc = {c["name"]: c["description"] + (f" (levels: {', '.join(c['levels'])})" if c.get("levels") else "")
            for c in u["dictionary"][0]["columns"]}
    desc.update({"SDMVSTRA": "Masked variance pseudo-stratum (survey design)",
                 "SDMVPSU": "Masked variance pseudo-PSU (survey design)",
                 "wt_final": f"Survey weight for this analysis ({meta['weight']['family']}, NCHS multi-cycle rule)"})
    md = {"domain": "public health survey (NHANES, US National Health and Nutrition Examination Survey)",
          "datasets": [{"name": name, "description": u["dictionary"][0]["description"] +
                        " Rows: participants in the study population stated in the abstract.",
                        "columns": {"raw": [{"name": c, "description": desc.get(c, c)} for c in tv.columns]}}]}
    json.dump(md, open(pdir / "metadata.json", "w"), indent=1)
    run_id = f"{pid}_s1"
    jobs.append({"run_id": run_id, "task": "nh_audit", "paper_id": pid, "pdir": str(pdir), "hypothesis": u["hypothesis"],
                 "relevance": 1, "seed": 1, "model": a.model, "runner": "popper",
                 "out_json": str(d_res / f"{run_id}.json"), "logdir": str(AUD / "logs" / a.exp / run_id)})
(d_res / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
print(f"{a.exp}: jobs {len(jobs)}, papers outside the execution set {skipped}")
