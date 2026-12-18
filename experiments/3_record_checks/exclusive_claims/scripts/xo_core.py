"""XO: load the patched typed cores (experiments/3_record_checks/exclusive_claims/scripts/cores, built by xo_make_cores.py) and the frozen originals by field.
Paths of the datasets of the four fields. No data are printed anywhere in this module."""
import importlib.util
from pathlib import Path

P3 = Path(__file__).resolve().parents[4]
XO = P3 / "experiments/3_record_checks/exclusive_claims"
ORIG = {"ad": P3 / "typed_falsification/scripts/typed_core.py", "soc": P3 / "experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/typed_core.py",
        "gen": P3 / "experiments/1_sequential_agent/social_science_and_genetics/gen/scripts/typed_core_gen.py", "nh": P3 / "experiments/1_sequential_agent/health_survey/scripts/typed_core_nh.py"}
BASE = {"ad": P3 / "experiments/1_sequential_agent/imaging_test_beds", "soc": P3 / "experiments/1_sequential_agent/social_science_and_genetics", "gen": P3 / "experiments/1_sequential_agent/social_science_and_genetics", "nh": P3 / "experiments/1_sequential_agent/health_survey"}   # units' "dataset" is relative to this
UNITS = {"ad": P3 / "typed_falsification/units/units.jsonl", "soc": P3 / "experiments/1_sequential_agent/social_science_and_genetics/typed/units/units.jsonl",
         "gen": P3 / "experiments/1_sequential_agent/social_science_and_genetics/typed/units/units.jsonl", "nh": P3 / "experiments/1_sequential_agent/health_survey/typed/units/units.jsonl"}
CSV = {"ad": "adni_pet_cohort.csv", "soc": "soc_cohort.csv", "gen": "gen_cohort.csv", "nh": "nh_cohort.csv"}
FIELDS = ("ad", "soc", "gen", "nh")
_M = {}


def _load(name, path):
    if name not in _M:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _M[name] = mod
    return _M[name]


def core(dom):
    """patched copy (exclusive type added)"""
    return _load(f"xo_core_{dom}", XO / "scripts/cores" / f"typed_core_{dom}.py")


def orig(dom):
    """frozen original core"""
    return _load(f"orig_core_{dom}", ORIG[dom])


def ds_dir(u):
    """absolute dataset directory of a unit (XO units carry ds_dir; original units a path relative to the field's base)"""
    return Path(u["ds_dir"]) if u.get("ds_dir") else BASE[u.get("dom", "ad")] / u["dataset"]


def load_units(dom):
    import json
    U = [json.loads(l) for l in open(UNITS[dom])]
    if dom == "ad":
        for u in U:
            u["dom"] = "ad"
        return U
    return [u for u in U if u["dom"] == dom]
