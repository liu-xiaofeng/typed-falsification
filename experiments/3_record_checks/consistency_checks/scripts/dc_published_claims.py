#!/usr/bin/env python3
"""The two outputs of the sequential agent on the 32 published health-survey claims, four models (exploratory; counts only).
D = sequential decision (a run that ended in an error counts as not supported, as in Supplementary Table 1);
C = conclusion of the written summary (true / false / missing). First-run view, the one used in the paper: a run that was
later repeated after an error is read from the first archive. Laboratory tree only (reads the recorded runs).
Output: experiments/3_record_checks/consistency_checks/results/DC_published_claims.csv"""
import json
from pathlib import Path

import pandas as pd

P3 = Path(__file__).resolve().parents[4]
NH = P3 / "experiments/1_sequential_agent/health_survey"
ORIG = NH / "_errored_superseded_20261122"
MODELS = {"GPT 6": ("gpt_fx2", "agent_gpt"), "Gemini 4": ("gemini_nh", "agent_gemini"), "Qwen3.8-27B": ("q38", "agent_qwen"),
          "Claude 5.5": ("claude_nh", "agent_claude")}


def main():
    st = pd.read_csv(P3 / "paper/supplementary/ST1_NHANES.csv")
    papers = st[st.typed_as_written.notna()].set_index("paper_id")
    assert len(papers) == 32
    rows = []
    for name, (k, col) in MODELS.items():
        root = NH / "audit/results/nh_pp_q38" if k == "q38" else NH / "fx/results" / f"audit_pp_{k}"
        d_yes = c_yes = c_no = c_miss = dc = cd = 0
        for pid in papers.index:
            rid = f"{pid}_s1"
            first = ORIG / "results" / root.name / f"{rid}.json"
            o = json.load(open(first if first.exists() else root / f"{rid}.json"))
            d = bool(o.get("res")) and not o.get("error")
            assert d == str(papers.loc[pid, col]).startswith("supported"), (name, pid)
            c = (o.get("parsed_result") or {}).get("conclusion")
            d_yes += d
            c_yes += c is True
            c_no += c is False
            c_miss += c is None
            dc += d and c is False
            cd += (not d) and c is True
        rows.append(dict(model=name, claims=32, decision_supported=d_yes, conclusion_true=c_yes, conclusion_false=c_no,
                         conclusion_missing=c_miss, supported_but_called_false=dc, not_supported_but_called_true=cd))
    R = pd.DataFrame(rows)
    R.to_csv(P3 / "experiments/3_record_checks/consistency_checks/results/DC_published_claims.csv", index=False)
    print(R.to_string(index=False))


if __name__ == "__main__":
    main()
