#!/usr/bin/env python3
"""OM-Q4, row of Supplementary Table 5 (prespecified_OM_Q4.txt section 6): Qwen4-35B-A3B against the human typing check.
The frozen experiments/4_published_claims/literature_typing/human_round2/scripts/analyze_round2.py is read, two lines are changed in memory and the copy is run:
  F_MODELS + q4_35b (appended last, so the random draws of the nine earlier models in the primary comparison are unchanged),
  outputs to experiments/2_other_agents_and_models/open_models/results/H2Q4/ (the frozen outputs human_round2/results/H2_* are not touched).
Only the q4_35b lines of the output are used. Aggregates only.   usage: om_q4_h2_row.py"""
import sys
from pathlib import Path

OM = Path(__file__).resolve().parents[1]
SRC = OM.parents[2] / "experiments/4_published_claims/literature_typing/human_round2/scripts/analyze_round2.py"
out = OM / "results/H2Q4"; out.mkdir(parents=True, exist_ok=True)
src = SRC.read_text()
edits = [('F_MODELS = ["q38", "w30", "gemma4", "glimmer", "huatuo3", "medgemma15", "claude", "gpt", "gemini"]',
          'F_MODELS = ["q38", "w30", "gemma4", "glimmer", "huatuo3", "medgemma15", "claude", "gpt", "gemini", "q4_35b"]'),
         ('    out = H2 / "results"\n', '    out = Path(%r)\n' % str(out))]
for old, new in edits:
    assert src.count(old) == 1, old
    src = src.replace(old, new)
sys.argv = [str(SRC)]
sys.path.insert(0, str(SRC.parent))
exec(compile(src, str(SRC.parent / "analyze_round2_q4copy.py"), "exec"), {"__name__": "__main__", "__file__": str(SRC)})
import re
txt = (out / "H2_summary.txt").read_text()
print("\n".join(l for l in txt.splitlines() if "q4_35b" in l))
ref = (OM.parents[2] / "experiments/4_published_claims/literature_typing/human_round2/results/H2_summary.txt").read_text()
same = [l for l in ref.splitlines() if l.strip().startswith("A1c q38 model") and l in txt]
print("check: primary line of q38 identical to the frozen output:", bool(same))
