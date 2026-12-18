"""Per-task decisions of every approach with Qwen3.8-27B on the 600 realistic false and 232 true claims of Table 1b,
and the overlap between approaches that Supplementary Note 2 reports.

One row per claim-dataset pair: the decision of the reference test, typed falsification, the one-shot agent, the two
agent frameworks and the sequential agent (binary, on identical run_ids), whether typed falsification returned a usable
record and whether each framework returned a verdict. A run without a verdict and a claim without a usable record count
as not supported, as in the paper. Only decisions and run status are read; no participant-level data.

Inputs (per-run files of each experiment):
  typed falsification  <typed>/results/exec_A1_q38.csv and <typed>/units/units.jsonl
                       (typed_falsification, experiments/1_sequential_agent/social_science_and_genetics/typed, experiments/1_sequential_agent/health_survey/typed; reference test from compiler_gate.csv or reject_oracle)
  one-shot agent       experiments/2_other_agents_and_models/one_shot_agent/results/ga_q38_e2, experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_os_<field>, experiments/1_sequential_agent/health_survey/results/nh_q38_os
  sequential agent     experiments/1_sequential_agent/imaging_test_beds/results/e2_q38, experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_pp_<field>, experiments/1_sequential_agent/health_survey/results/nh_q38_pp
  frameworks           experiments/2_other_agents_and_models/agent_frameworks/results/biodsa_react_<tag>, experiments/2_other_agents_and_models/agent_frameworks/results/metagpt_di_<tag>   (tag e2 for imaging)
Outputs: experiments/2_other_agents_and_models/agent_frameworks/results/S2_decisions_q38.csv, experiments/2_other_agents_and_models/agent_frameworks/results/S2_overlap_summary.txt
usage: af_decisions.py
"""
import json
from pathlib import Path

import pandas as pd

P3 = Path(__file__).resolve().parents[4]
OUT = P3 / "experiments/2_other_agents_and_models/agent_frameworks/results"
FIELD = {"ad": "Alzheimer's imaging", "soc": "Social science", "gen": "Genetics", "nh": "Health survey"}


def verdict(folder, run_id, key):
    v = json.loads((P3 / folder / f"{run_id}.json").read_text()).get(key)
    return v if isinstance(v, bool) else None


def load():
    rows = []
    for base in ("typed_falsification", "experiments/1_sequential_agent/social_science_and_genetics/typed", "experiments/1_sequential_agent/health_survey/typed"):
        root = P3 / base
        u = pd.read_json(root / "units/units.jsonl", lines=True)
        if base == "typed_falsification":
            u["dom"] = "ad"
        ex = pd.read_csv(root / "results/exec_A1_q38.csv")
        if base == "typed_falsification":
            g = pd.read_csv(root / "results/compiler_gate.csv")
            g["reject_oracle"] = g.p_oracle.fillna(g.p_gold) < 0.1
            ex = ex.merge(g[["unit_id", "reject_oracle"]], on="unit_id", validate="1:1")
        h = ex[ex.family.isin(["F1", "F2", "F3"]) & (ex.truth | ex.primary.eq(True))]
        h = h[["unit_id", "reject", "reject_oracle", "truth", "family", "status"]].merge(
            u[["unit_id", "run_id", "dom"]], on="unit_id", validate="1:1")
        for r in h.itertuples():
            d = r.dom
            tag = "e2" if d == "ad" else d
            one = "experiments/2_other_agents_and_models/one_shot_agent/results/ga_q38_e2" if d == "ad" else ("experiments/1_sequential_agent/health_survey/results/nh_q38_os" if d == "nh" else f"experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_os_{d}")
            seq = "experiments/1_sequential_agent/imaging_test_beds/results/e2_q38" if d == "ad" else ("experiments/1_sequential_agent/health_survey/results/nh_q38_pp" if d == "nh" else f"experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_pp_{d}")
            bio = verdict(f"experiments/2_other_agents_and_models/agent_frameworks/results/biodsa_react_{tag}", r.run_id, "supported")
            di = verdict(f"experiments/2_other_agents_and_models/agent_frameworks/results/metagpt_di_{tag}", r.run_id, "supported")
            rows.append(dict(field=FIELD[d], run_id=r.run_id, unit_id=r.unit_id, family=r.family, claim_true=bool(r.truth),
                             reference_test=bool(r.reject_oracle), typed_falsification=bool(r.reject),
                             typed_record_usable=r.status == "ok",
                             one_shot_agent=verdict(one, r.run_id, "res") is True,
                             biodsa_agent=bio is True, biodsa_verdict_returned=bio is not None,
                             data_interpreter=di is True, data_interpreter_verdict_returned=di is not None,
                             sequential_agent=verdict(seq, r.run_id, "res") is True))
    return pd.DataFrame(rows)


def main():
    T = load()
    arms = ["reference_test", "typed_falsification", "one_shot_agent", "biodsa_agent", "data_interpreter", "sequential_agent"]
    F, R = T[~T.claim_true], T[T.claim_true]
    # the counts of Table 1b
    assert (len(F), len(R)) == (600, 232)
    assert tuple(int(F[a].sum()) for a in arms) == (48, 55, 51, 51, 208, 231)
    assert tuple(int(R[a].sum()) for a in arms) == (232, 220, 224, 223, 93, 107)
    assert tuple(int((F[a] != F.reference_test).sum()) for a in arms[1:]) == (27, 49, 53, 220, 235)
    T.to_csv(OUT / "S2_decisions_q38.csv", index=False)
    L = ["Qwen3.8-27B, 600 realistic false and 232 true claims in four fields (Table 1b); binary decisions on identical run_ids.",
         "A run without a verdict and a claim without a usable record count as not supported.", ""]
    L.append("Supported (false claims / true claims) and decisions that differ from the reference test (false / true):")
    for a in arms:
        L.append(f"  {a:22s} {int(F[a].sum()):3d} / {int(R[a].sum()):3d}    differs {int((F[a] != F.reference_test).sum()):3d} / "
                 f"{int((R[a] != R.reference_test).sum()):3d}")
    L += ["", "Status (false claims / true claims):",
          f"  typed falsification without a usable record   {int((~F.typed_record_usable).sum())} / {int((~R.typed_record_usable).sum())}",
          f"  BioDSA agent without a verdict                {int((~F.biodsa_verdict_returned).sum())} / {int((~R.biodsa_verdict_returned).sum())}",
          f"  Data Interpreter without a verdict            {int((~F.data_interpreter_verdict_returned).sum())} / "
          f"{int((~R.data_interpreter_verdict_returned).sum())}", ""]
    o, b = F.one_shot_agent, F.biodsa_agent
    V = F[F.biodsa_verdict_returned]
    L += ["False claims supported by the one-shot agent and by the BioDSA agent:",
          f"  one-shot {int(o.sum())}, BioDSA {int(b.sum())}, both {int((o & b).sum())}, one-shot only {int((o & ~b).sum())}, "
          f"BioDSA only {int((~o & b).sum())}",
          f"  on the {len(V)} tasks with a BioDSA verdict: one-shot {int(V.one_shot_agent.sum())}, BioDSA {int(V.biodsa_agent.sum())}, "
          f"both {int((V.one_shot_agent & V.biodsa_agent).sum())}", ""]
    L.append("False claims supported by each approach, split by the reference test (both / approach only / reference only):")
    for a in arms[1:]:
        L.append(f"  {a:22s} {int((F[a] & F.reference_test).sum()):3d} / {int((F[a] & ~F.reference_test).sum()):3d} / "
                 f"{int((~F[a] & F.reference_test).sum()):3d}")
    (OUT / "S2_overlap_summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
