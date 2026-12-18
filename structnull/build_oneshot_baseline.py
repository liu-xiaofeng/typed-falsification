#!/usr/bin/env python3
"""baselines/oneshot_q38.csv: verdicts of the one-shot agent with Qwen3.8-27B on the 2,202 cohort-data and public-data
units of StructNull (original condition) and on the 72 units of the exclusive-claim extension; the one-shot agent was not
run on the synthetic replicas or on the matched-shuffle copies. Run after build_structnull.py. One row per unit: unit_id, supported (the verdict that the agent stated; a run that ended in an
error or without a verdict counts as not supported). Reads the recorded run results; run from the laboratory tree."""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
P3 = HERE.parent
DIRS = {"social_science": "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_os_soc", "genetics": "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_os_gen",
        "health_survey": "experiments/1_sequential_agent/health_survey/results/nh_q38_os"}
XO_KEY = {"alzheimers_imaging": "ad", "social_science": "soc", "genetics": "gen", "health_survey": "nh"}


def main():
    m = pd.read_csv(HERE / "manifest.csv")
    m = m[m.condition.isin(["original", "exclusive_extension"]) & m.field.isin(["alzheimers_imaging", *DIRS])]
    rows, missing = [], 0
    for r in m.itertuples():
        if r.condition == "exclusive_extension":
            d = f"experiments/3_record_checks/exclusive_claims/results/xo_q38_os_{XO_KEY[r.field]}"
        else:
            d = f"experiments/2_other_agents_and_models/one_shot_agent/results/ga_q38_{r.bench.lower()}" if r.field == "alzheimers_imaging" else DIRS[r.field]
        f = P3 / d / f"{r.run_id}.json"
        if not f.exists():
            missing += 1
            continue
        rows.append(dict(unit_id=r.unit_id, supported=bool(json.load(open(f)).get("res", False))))
    out = pd.DataFrame(rows)
    assert missing == 0 and out.unit_id.is_unique, (missing, len(out))
    out.to_csv(HERE / "baselines/oneshot_q38.csv", index=False)
    print(f"oneshot_q38.csv: {len(out)} units, {int(out.supported.sum())} supported")


if __name__ == "__main__":
    main()
