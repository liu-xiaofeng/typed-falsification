"""Synthetic plumbing test of scripts/nh_execute.make_plan -> scripts/nh_svy_execute.R (no NHANES data, no claim).
Builds a synthetic survey table (strata, PSUs, weights, categorical + binary + numeric columns), hand-written compiled
specs of every executable kind, writes plans + CSVs to dry/exec_synth/; rcheck/test_exec_plans.R then runs them and
recomputes slope / contrast / interaction / level with direct survey calls.
Run: python -I -B tests/test_exec_synthetic.py   (from experiments/1_sequential_agent/health_survey/audit)"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
from nh_execute import make_plan  # noqa: E402

rng = np.random.default_rng(20261119)
n = 3000
h = rng.integers(1, 16, n)
tv = pd.DataFrame({"SDMVSTRA": h, "SDMVPSU": rng.integers(1, 3, n), "wt_final": rng.uniform(500, 5000, n)})
tv["sex"] = np.where(rng.random(n) < 0.5, "Male", "Female")
tv["z"] = rng.normal(size=n)
tv["x"] = 0.5 * tv["z"] + rng.normal(size=n)
tv["x2"] = rng.normal(size=n)
tv["g"] = np.where(rng.random(n) < 0.3, "yes", "no")
tv["y"] = 1 + 0.3 * tv["x"] + 0.1 * tv["x2"] + 0.5 * tv["z"] + 0.4 * (tv["sex"] == "Female") + rng.normal(size=n)
tv["yb"] = (rng.random(n) < 1 / (1 + np.exp(-(-1 + 0.4 * tv["x"])))).astype(float)
tv["cat"] = rng.choice(["a", "b", "c"], n)
tv.loc[rng.random(n) < 0.05, "x"] = np.nan
tv["dom"] = (tv["sex"] == "Female").astype(int)
odir = os.path.join(HERE, "..", "dry", "exec_synth")
os.makedirs(odir, exist_ok=True)
specs = {
    "slope_num": dict(kind="slope", y="y", y_mode="numeric", x=[("col", "x", None)], s=[1], adjust=["z"]),
    "slope_neg": dict(kind="slope", y="y", y_mode="numeric", x=[("col", "x", None)], s=[-1], adjust=["z"]),
    "slope_bin": dict(kind="slope", y="yb", y_mode="binary", x=[("col", "x", None)], s=[1], adjust=["z", "cat"]),
    "slope_grp": dict(kind="slope", y="y", y_mode="numeric", x=[("grp", "g=yes", None)], s=[1], adjust=["z"]),
    "level_vs": dict(kind="slope", y="cat", y_mode="level_vs", level="a", versus=["b"], x=[("col", "x", None)], s=[1],
                     adjust=[]),
    "contrast": dict(kind="contrast", y="y", y_mode="numeric", x=[("col", "x", None), ("col", "x2", None)], s=[1, 1],
                     adjust=["z"]),
    "interact": dict(kind="interaction", y="y", y_mode="numeric", x=[("col", "x", None)], s=[1],
                     modifier=("g=yes", None, True), h1_interaction=1, adjust=["z"]),
    "level_mean": dict(kind="level", quantity="mean", y="y", reference=1.0, side=1),
    "level_prop": dict(kind="level", quantity="proportion", y=None, condition=("level", "g", "yes"), reference=0.2,
                       side=1),
    "trend_U": dict(kind="trend", time="x", y="y", shape="U"),
    "equiv": dict(kind="equivalence", y="y", y_mode="numeric", x=[("col", "x2", None)], adjust=["z"], margin=0.10),
    "rank_exp": dict(kind="rank_exposures", y="y", y_mode="numeric", focal=[("col", "x", None)], s=[1],
                     competitors=[("col", "x2", None)], adjust=["z"]),
    "rank_grp": dict(kind="rank_groups", by=["cat"], focal=["a"], quantity="mean", y="y", side=1),
}
with open(os.path.join(odir, "plans.jsonl"), "w") as f:
    for name, sp in specs.items():
        csv = os.path.join(odir, f"{name}.csv")
        plan, out = make_plan(sp, tv, None, sp.get("adjust", []), name, csv, False)
        assert plan["status"] == "planned", (name, plan)
        out.to_csv(csv, index=False)
        f.write(json.dumps(plan) + "\n")
print(f"synthetic plans written: {len(specs)} -> {odir}")
