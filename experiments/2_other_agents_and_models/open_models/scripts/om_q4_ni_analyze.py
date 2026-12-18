#!/usr/bin/env python3
"""OM-Q4, NI part (prespecified_OM_Q4.txt sections 4-5): 'a copy of ni_analyze.py whose model list adds the key'.
The frozen experiments/2_other_agents_and_models/claims_written_by_people/scripts/ni_analyze.py is read, three lines are changed in memory and the copy is executed:
  MODELS_T + q4_35b (MODELS_G follows from it), R3_TEMPLATES['q4_35b'] = the R3 reading of experiments/2_other_agents_and_models/open_models/results/OM_q4_35b_typed_fig2.txt,
  output prefix 'niq4' (experiments/2_other_agents_and_models/claims_written_by_people/results/niq4_*; the frozen NI outputs ni_* are not touched).
Everything else (units, labels, endpoints, criteria, bootstrap seed) is the frozen code. Aggregates only; never prints a claim.
usage: om_q4_ni_analyze.py"""
import re
import sys
from pathlib import Path

OM = Path(__file__).resolve().parents[1]
NI = OM.parents[2] / "experiments/2_other_agents_and_models/claims_written_by_people"
src = (NI / "scripts/ni_analyze.py").read_text()
r3 = (OM / "results/OM_q4_35b_typed_fig2.txt").read_text()
m = re.search(r"READING R3 .*?: (MET|NOT MET)", r3)
assert m, "R3 reading of q4_35b on the templates not found: run om_analyze.py first"
met = m.group(1) == "MET"
edits = [('"g4_26b", "g4_e4b", "mg2_26b", "mg2_e4b"]\n', '"g4_26b", "g4_e4b", "mg2_26b", "mg2_e4b", "q4_35b"]\n'),
         ('"g4_26b": True, "g4_e4b": True, "mg2_26b": True, "mg2_e4b": False}', '"g4_26b": True, "g4_e4b": True, "mg2_26b": True, "mg2_e4b": False, "q4_35b": %s}' % met),
         ("""    pre = f"{tag}{'_replay' if replay else ''}"\n""", '    pre = "niq4"\n'),
         ("NI = Path(__file__).resolve().parents[1]", "NI = Path(%r)" % str(NI))]
for old, new in edits:
    assert src.count(old) == 1, old
    src = src.replace(old, new)
print(f"q4_35b R3 on the templates: {'MET' if met else 'NOT MET'}; running the copy with outputs niq4_*")
sys.argv = ["ni_analyze_q4copy.py", "ni"]
exec(compile(src, str(NI / "scripts/ni_analyze_q4copy.py"), "exec"), {"__name__": "__main__", "__file__": str(NI / "scripts/ni_analyze.py")})
