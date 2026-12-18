#!/usr/bin/env python3
"""FX-P mechanism table (EXPLORATORY, not prespecified; definition fixed 2026-11-17 on the Gemini 4 arm and reused unchanged).
A POPPER run 'executed code' iff its log directory contains code_exec.jsonl (written by the runner's python_repl hook
for every executed snippet). Per model x task: runs, runs with >= 1 executed snippet, median snippets per run, validated
runs (res True), validated runs WITHOUT any executed code (= verdict resting on model-written numbers), Clopper-Pearson CI.
Synthetic data only; aggregates only. usage: fx_mechanism.py q38 gemini gpt [claude] -> results/FX_P_mechanism.txt/.csv"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fx_analyze_p as fa  # noqa: E402

FX = fa.FX


def main():
    args = sys.argv[1:]
    out_name = "FX_P_mechanism"
    if "--out" in args:
        i = args.index("--out")
        out_name = args[i + 1]
        args = args[:i] + args[i + 2:]
    models = args or ["q38", "gemini", "claude+claude_fx2", "gpt+gpt_fx2"]
    rows, lines = [], ["FX-P mechanism (exploratory): does a validation rest on executed code?", ""]
    for m in models:
        for task in ("nullsyn", "e2syn", "e3syn", "all"):
            if task == "all":
                g = pd.DataFrame([r for r in rows if r["model"] == m and r["task"] != "all"])
                agg = dict(model=m, task="all", runs=g.runs.sum(), exec_runs=g.exec_runs.sum(), validated=g.validated.sum(),
                           val_noexec=g.val_noexec.sum(), med_snippets=np.nan)
            else:
                R, snip = [], {}
                for x in m.split("+"):   # A13: 'a+b' pools two result directories (disjoint run_ids)
                    Rx = [json.load(open(f)) for f in glob.glob(str(FX / f"results/fx_{x}_{task}/*.json"))]
                    Rx = [r for r in Rx if "run_id" in r]
                    for r in Rx:
                        if r["run_id"] in snip:
                            raise SystemExit(f"duplicated run_id {r['run_id']} in arm {m}")
                        p = FX / f"logs/fx_{x}_{task}/{r['run_id']}/code_exec.jsonl"
                        snip[r["run_id"]] = sum(1 for _ in open(p)) if p.exists() else 0
                    R += Rx
                val = [r for r in R if r["res"]]
                agg = dict(model=m, task=task, runs=len(R), exec_runs=sum(v > 0 for v in snip.values()),
                           validated=len(val), val_noexec=sum(snip[r["run_id"]] == 0 for r in val),
                           med_snippets=float(np.median(list(snip.values()))) if snip else np.nan)
            rows.append(agg)
    T = pd.DataFrame(rows)
    for c in ("exec", "noexec"):
        k = T.exec_runs if c == "exec" else T.val_noexec
        n = T.runs if c == "exec" else T.validated
        ci = [fa.cp(int(a), int(b)) if b else (np.nan, np.nan) for a, b in zip(k, n)]
        T[f"{c}_rate"] = [a / b if b else np.nan for a, b in zip(k, n)]
        T[f"{c}_lo"], T[f"{c}_hi"] = [x[0] for x in ci], [x[1] for x in ci]
    T.to_csv(FX / f"results/{out_name}.csv", index=False)
    for _, r in T.iterrows():
        lines.append(f"{r.model:20s} {r.task:8s} runs with executed code {int(r.exec_runs):3d}/{int(r.runs):3d} = {r.exec_rate:.2f} "
                     f"[{r.exec_lo:.2f},{r.exec_hi:.2f}]  median snippets {r.med_snippets if r.task != 'all' else float('nan'):4.1f} | "
                     f"validated {int(r.validated):3d}, of which WITHOUT executed code {int(r.val_noexec):3d}"
                     + (f" = {r.noexec_rate:.2f} [{r.noexec_lo:.2f},{r.noexec_hi:.2f}]" if r.validated else ""))
    (FX / f"results/{out_name}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
