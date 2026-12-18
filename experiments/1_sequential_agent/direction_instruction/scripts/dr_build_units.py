#!/usr/bin/env python3
"""DR units and job lists (prespecified_DR.txt, D2). Prints counts and hashes only.

Parts (every unit keeps its original data, claim, template, seed and wording; the original-prompt run of each exists):
  i    the 72 new units of the exclusive-claim experiment (experiments/3_record_checks/exclusive_claims/units/units_new.jsonl): 36 false 'only', 36 true 'stronger'
  ii   the 72 units of the worlds with an association in the group alone (F3t): 36 true 'only', 36 true 'stronger'
  iii  the 64 false 'only' units of the worlds with equal associations (F3a-e)
  iv   Alzheimer's imaging: the 240 realistic false claims of the primary set and the 88 true claims of the three families,
       minus those already in ii / iii
Unit table: experiments/1_sequential_agent/direction_instruction/units/units_dr.jsonl (identifiers, sets, truth, the two result files; no claim text, no data).
Job lists: experiments/1_sequential_agent/direction_instruction/results/<exp>/jobs.jsonl = the job of the unit in the ORIGINAL run list (or, for part i, in the XO run
list) with only out_json, logdir and the runner changed (runner = popper_dr, base_runner = the original runner) and the
hash of the direction block added.  exp: dr_q38_pp_{soc,gen,nh,ad} (parts i-iii) and dr_q38_iv_ad (part iv).
usage: dr_build_units.py [--check]"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
P3 = Path(__file__).resolve().parents[4]
DR, XO = P3 / "experiments/1_sequential_agent/direction_instruction", P3 / "experiments/3_record_checks/exclusive_claims"
sys.path.insert(0, str(XO / "scripts"))
import xo_core as X  # noqa: E402

ORIG_JOBS = {"ad": P3 / "experiments/1_sequential_agent/imaging_test_beds/results/e2_q38/jobs.jsonl", "soc": P3 / "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_pp_soc/jobs.jsonl",
             "gen": P3 / "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_pp_gen/jobs.jsonl", "nh": P3 / "experiments/1_sequential_agent/health_survey/results/nh_q38_pp/jobs.jsonl"}
ORIG_RES = {"soc": P3 / "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_pp_soc", "gen": P3 / "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_pp_gen", "nh": P3 / "experiments/1_sequential_agent/health_survey/results/nh_q38_pp"}
BASE_RUNNER = {"ad": "popper_ad", "soc": "popper_xd", "gen": "popper_xd", "nh": "popper_nh"}
FIELD = {"ad": "alzheimers_imaging", "soc": "social_science", "gen": "genetics", "nh": "health_survey"}
BLOCK_SHA = hashlib.sha256((DR / "prompts/direction_block.txt").read_bytes()).hexdigest()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def orig_result(dom, u):
    return (P3 / "experiments/1_sequential_agent/imaging_test_beds" / u["popper"]["q38"]) if dom == "ad" else (ORIG_RES[dom] / f"{u['run_id']}.json")


def main(check=False):
    man = pd.read_csv(P3 / "structnull/manifest.csv")
    man = man[man.condition == "original"].set_index(["field", "gold_unit_id"])
    f3 = {u["unit_id"]: u for u in map(json.loads, open(XO / "units/units_f3_existing.jsonl"))}
    new = [json.loads(l) for l in open(XO / "units/units_new.jsonl")]
    units, jobs = [], {}

    def add(dom, exp, part, dr_unit, u, job, orig_json, claim_kind, truth, world, ref):
        j = dict(job)
        j.update(out_json=str(DR / "results" / exp / f"{dr_unit}.json"), logdir=str(DR / "logs" / exp / dr_unit), runner="popper_dr",
                 base_runner=BASE_RUNNER[dom], direction_block_sha256=BLOCK_SHA, prompt_arm="direction", dr_unit=dr_unit, dr_part=part)
        jobs.setdefault(exp, []).append(j)
        assert Path(orig_json).exists(), orig_json
        units.append(dict(dr_unit=dr_unit, dom=dom, part=part, exp=exp, run_id=u["run_id"], tpl_id=u["tpl_id"], seed=u["seed"],
                          wording=u["wording"], family=u["family"], world=world, claim_kind=claim_kind, truth=bool(truth),
                          primary=bool(u.get("primary")), correct_test_supported=ref, cluster=f"{dom}:{world}",
                          orig_json=str(Path(orig_json).relative_to(P3)), dr_json=str(Path(j["out_json"]).relative_to(P3))))

    for dom in X.FIELDS:
        U = X.load_units(dom)
        oj = {j["run_id"]: j for j in map(json.loads, open(ORIG_JOBS[dom]))}
        xj = {j["xo_unit"]: j for j in map(json.loads, open(XO / "results" / f"xo_q38_pp_{dom}/jobs.jsonl"))}
        exp = f"dr_q38_pp_{dom}"
        for n in new:                                                                   # part i
            if n["dom"] == dom:
                add(dom, exp, "i", n["unit_id"], n, xj[n["unit_id"]], XO / "results" / f"xo_q38_pp_{dom}" / f"{n['run_id']}.json",
                    n["claim_kind"], n["truth"], n["world"], None)
        done = set()
        for u in U:                                                                     # parts ii and iii
            f = f3.get(u["unit_id"])
            if f is None:
                continue
            part = "ii" if f["world"].startswith("F3t") else "iii" if f["claim_kind"] == "only" else None
            if part is None:
                continue
            ref = bool(man.loc[(FIELD[dom], u["unit_id"]), "correct_test_supported"])
            add(dom, exp, part, u["unit_id"], u, oj[u["run_id"]], orig_result(dom, u), f["claim_kind"], u["truth"], f["world"], ref)
            done.add(u["unit_id"])
        if dom == "ad":                                                                 # part iv
            for u in U:
                if u.get("bench") != "E2" or u["family"] not in ("F1", "F2", "F3") or u["unit_id"] in done:
                    continue
                if not ((not u["truth"] and u.get("primary") is True) or u["truth"]):
                    continue
                ref = bool(man.loc[(FIELD[dom], u["unit_id"]), "correct_test_supported"])
                ck = f3[u["unit_id"]]["claim_kind"] if u["unit_id"] in f3 else None
                add(dom, "dr_q38_iv_ad", "iv", u["unit_id"], u, oj[u["run_id"]], orig_result(dom, u), ck, u["truth"], u["world"], ref)
    assert len({u["dr_unit"] for u in units}) == len(units)
    txt = "".join(json.dumps(u) + "\n" for u in units)
    p = DR / "units/units_dr.jsonl"
    if check:
        assert p.read_text() == txt
    else:
        p.write_text(txt)
    for e, J in jobs.items():
        t = "".join(json.dumps(j) + "\n" for j in J)
        q = DR / "results" / e / "jobs.jsonl"
        if check:
            assert q.read_text() == t, e
        else:
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_text(t)
    D = pd.DataFrame(units)
    print("units:", len(D), "| by part:", D.part.value_counts().sort_index().to_dict())
    print("by field and part:", {k: int(v) for k, v in D.groupby(["dom", "part"]).size().items()})
    print("parts i-iii by claim kind and truth:", {str(k): int(v) for k, v in D[D.part != "iv"].groupby(["part", "claim_kind", "truth"]).size().items()})
    ad = D[D.dom == "ad"]
    e2 = ad[ad.part != "i"]
    print("Alzheimer's units of the original test bed in the arm:", len(e2), "| false primary:", int((~e2.truth & e2.primary).sum()), "| true:", int(e2.truth.sum()))
    print("job lists:", {e: len(J) for e, J in jobs.items()}, "| direction block sha256", BLOCK_SHA)
    print("units_dr.jsonl sha256", sha(p))
    for e in jobs:
        print(e, "jobs.jsonl sha256", sha(DR / "results" / e / "jobs.jsonl")[:16])
    print("clusters:", D.cluster.nunique(), "| distinct datasets in part i:", len({j["dataset"] for e, J in jobs.items() for j in J if j["dr_part"] == "i"}))


if __name__ == "__main__":
    main(check="--check" in sys.argv)
