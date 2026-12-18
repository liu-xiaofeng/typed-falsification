"""XO worlds and generators (experiments/3_record_checks/exclusive_claims/provenance/prespecified_XO.txt, D1). For every existing F3 true world F3t<k> of a field
(the exposure acts ONLY in the group: term X x M) a world F3u<k> is defined with the SAME exposure, sign, modifier, outcome
and R2 target and the terms  X (w = sign) + X x M (w = sign) + M (0.5, binary): the exposure is associated with the outcome
in both groups, with slope b outside the group and 2b inside it. Datasets are produced by the field's OWN generator
functions, imported from the frozen generator modules and called unchanged (same plasmode machinery, noise model,
missingness); only the world definition is new. No data are printed.
  gen(field)                  -> generator object with .make(world, seed) -> DataFrame (the agent-facing table)
  worlds(field)               -> dict name -> world for F3a-e, F3t*, F3u* of the field
"""
import copy
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

P3 = Path(__file__).resolve().parents[4]
SPEC = {"ad": P3 / "experiments/1_sequential_agent/imaging_test_beds/scripts/e2/worlds_e2.json", "soc": P3 / "experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/worlds_soc.json",
        "gen": P3 / "experiments/1_sequential_agent/social_science_and_genetics/gen/scripts/worlds_gen.json", "nh": P3 / "experiments/1_sequential_agent/health_survey/scripts/worlds_nh.json"}
HYP = {"ad": P3 / "experiments/1_sequential_agent/imaging_test_beds/scripts/e2/hypotheses_e2.json", "soc": P3 / "experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/hypotheses_soc.json",
       "gen": P3 / "experiments/1_sequential_agent/social_science_and_genetics/gen/scripts/hypotheses_gen.json", "nh": P3 / "experiments/1_sequential_agent/health_survey/scripts/hypotheses_nh.json"}
GENPY = {"ad": P3 / "experiments/1_sequential_agent/imaging_test_beds/scripts/e2/e2_generate.py", "soc": P3 / "experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/soc_generate.py",
         "gen": P3 / "experiments/1_sequential_agent/social_science_and_genetics/gen/scripts/gen_generate.py", "nh": P3 / "experiments/1_sequential_agent/health_survey/scripts/nh_generate.py"}


def worlds(field):
    W = {w["world"]: w for w in json.load(open(SPEC[field])) if w.get("family") == "F3"}
    for name in sorted(n for n in W if n.startswith("F3t")):
        t = W[name]
        inter = [x for x in t["terms"] if "times" in x]
        mod = [x for x in t["terms"] if x.get("binary")]
        assert len(t["terms"]) == 2 and len(inter) == 1 and len(mod) == 1 and inter[0]["times"] == mod[0]["var"], name
        u = copy.deepcopy(t)
        u["world"] = "F3u" + name[3:]
        u["terms"] = [dict(var=inter[0]["var"], w=inter[0]["w"]), dict(inter[0]), dict(mod[0])]
        u["seeds"] = [1, 2, 3, 4]
        u["src_world"] = name
        W[u["world"]] = u
    return W


def _mod(name, path):
    sys.path.insert(0, str(Path(path).parent))
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Gen:
    """the field's generator, called through its own functions"""

    def __init__(self, field):
        self.field = field
        g = self.g = _mod(f"xo_gen_{field}", GENPY[field])
        if field == "ad":
            self.d = pd.read_csv(g.ROOT / "data/adni_D_table.csv")
            self.M = g.moderators(self.d)
        elif field in ("soc", "nh"):
            self.real = g.load_base()
            self.M = g.moderators(self.real)
            self.P = g.pools(self.real)
        else:
            self.B = g.Base()

    def make(self, world, seed):
        g = self.g
        if self.field == "ad":
            return g.make(self.d, self.M, world, seed, self.d.copy())[0]
        if self.field in ("soc", "nh"):
            return g.make_struct(self.real, self.M, self.P, world, seed)[0]
        ph, _ = self.B.phenotypes(world, seed, world["r2"])
        return self.B.frame(ph)
