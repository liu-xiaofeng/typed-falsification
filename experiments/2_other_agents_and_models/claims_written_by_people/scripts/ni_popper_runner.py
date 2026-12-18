#!/usr/bin/env python3
"""NI arm S: the FROZEN sequential runner (POPPER as in Fig 1) (experiments/1_sequential_agent/imaging_test_beds/scripts/popper_runner.py, unchanged) with the hypothesis text replaced by the
written claim. Nothing else changes: same tables, data description, POPPER commit, settings, relevance checker and decision.
How: the frozen runner reads the template file (hypotheses_e2/e3.json) with json.load in main() and takes tpls[tpl_id][job["wording"]]; this
wrapper loads the runner as a module, gives it a json shim whose load() adds the key "ni_written" (= job["ni_claim"]) to
the job's template, and runs its main() on the same --job argument (job["wording"] == "ni_written").
usage: ni_popper_runner.py --job '<json>'   (called by ni_run_batch.py)"""
import argparse
import importlib.util
import json as _json
import sys
import types
from pathlib import Path

P3 = Path(__file__).resolve().parents[4]
RUNNER = P3 / "experiments/1_sequential_agent/imaging_test_beds/scripts/popper_runner.py"


def shim_for(job):
    claim, tpl = job["ni_claim"], job["tpl_id"]
    if job.get("wording") != "ni_written" or not str(claim).strip():
        raise SystemExit("NI job needs wording 'ni_written' and a non-empty ni_claim")

    def load(fp, *a, **k):
        obj = _json.load(fp, *a, **k)
        if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "tpl_id" in obj[0]:
            hits = [t for t in obj if t.get("tpl_id") == tpl]
            if len(hits) != 1:
                raise RuntimeError(f"template {tpl} found {len(hits)} times")
            hits[0]["ni_written"] = claim
        return obj

    m = types.ModuleType("json")
    m.__dict__.update({k: getattr(_json, k) for k in dir(_json) if not k.startswith("__")})
    m.load = load
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    job = _json.loads(ap.parse_known_args()[0].job)
    spec = importlib.util.spec_from_file_location("popper_runner_frozen", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # network guard is installed here, as in the frozen runner
    mod.json = shim_for(job)
    return mod.main()


if __name__ == "__main__":
    sys.exit(main())
