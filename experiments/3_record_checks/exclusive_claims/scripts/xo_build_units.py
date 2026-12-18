#!/usr/bin/env python3
"""XO units and job lists (prespecified_XO.txt, D2). Prints counts and hashes only.

New units (experiments/3_record_checks/exclusive_claims/units/units_new.jsonl): for every existing F3t unit (the 'stronger' and the 'only' template of each F3 true
world, seeds 1-4, wording by seed as in the original test beds) one unit with the SAME claim text, template, seed and wording
on the F3u dataset of the same world number and seed. Truth: 'stronger' true, 'only' false. Reference record ("gold"):
'stronger' -> the unit's modification record (unchanged); 'only' -> {"type": "exclusive", exposure, outcome, group = the
modifier}; "gold_A1" keeps the modification record that the current grammar prescribes for both.
Comparison units (experiments/3_record_checks/exclusive_claims/units/units_f3_existing.jsonl): the existing F3 units of the four fields (F3t: both claims true;
F3a-e: all false) with claim_kind (stronger / weaker / only) and the same reference records.
All existing units (experiments/3_record_checks/exclusive_claims/units/units_all.jsonl): the 2,202 units of the four fields with dom and ds_dir (for arm A1x).
Job lists (experiments/3_record_checks/exclusive_claims/results/<exp>/jobs.jsonl): the job of the matching F3t unit in the ORIGINAL run list of its field with
only dataset (absolute path of the F3u dataset), out_json, logdir and runner changed:
  sequential  xo_q38_pp_{ad,soc,gen,nh}   from e2_q38, xd_q38_pp_soc, xd_q38_pp_gen, nh_q38_pp
  one-shot    xo_q38_os_{ad,soc,gen,nh}   from ga_q38_e2, xd_q38_os_soc, xd_q38_os_gen, nh_q38_os
usage: xo_build_units.py [--check]
"""
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xo_core as X  # noqa: E402
import xo_worlds as XW  # noqa: E402

XO, P3 = X.XO, X.P3
ORIG_PP = {"ad": P3 / "experiments/1_sequential_agent/imaging_test_beds/results/e2_q38/jobs.jsonl", "soc": P3 / "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_pp_soc/jobs.jsonl",
           "gen": P3 / "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_pp_gen/jobs.jsonl", "nh": P3 / "experiments/1_sequential_agent/health_survey/results/nh_q38_pp/jobs.jsonl"}
ORIG_OS = {"ad": P3 / "experiments/2_other_agents_and_models/one_shot_agent/results/ga_q38_e2/jobs.jsonl", "soc": P3 / "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_os_soc/jobs.jsonl",
           "gen": P3 / "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_os_gen/jobs.jsonl", "nh": P3 / "experiments/1_sequential_agent/health_survey/results/nh_q38_os/jobs.jsonl"}
RUNNER = {"ad": "ad", "soc": "xd", "gen": "xd", "nh": "nh"}
N_NEW = {"ad": 24, "soc": 16, "gen": 16, "nh": 16}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def kind_of(tpl):
    e = tpl["explicit"]
    k = "only" if " only in " in e else "weaker" if " weaker in " in e else "stronger" if " stronger in " in e else None
    assert k, tpl["tpl_id"]
    return k


def exclusive(g):
    assert g["type"] == "modification" and g["stronger_in"] == "inside", g
    return dict(type="exclusive", exposure=g["exposure"], outcome=g["outcome"], group=g["modifier"])


def keys(c, recs, cols):
    return [c.spec_key(c.compile_record(r, "A1", cols)) for r in recs]


def main(check=False):
    new, f3, allu, jobs = [], [], [], {}
    for dom in X.FIELDS:
        c = X.core(dom)
        T = {t["tpl_id"]: t for t in json.load(open(XW.HYP[dom]))}
        U = X.load_units(dom)
        pp = {j["run_id"]: j for j in map(json.loads, open(ORIG_PP[dom]))}
        os_ = {j["run_id"]: j for j in map(json.loads, open(ORIG_OS[dom]))}
        jobs[f"xo_q38_pp_{dom}"], jobs[f"xo_q38_os_{dom}"] = [], []
        n = 0
        for u in U:
            allu.append({**u, "dom": dom, "ds_dir": str(X.ds_dir(u))})
            if u["family"] != "F3" or (dom == "ad" and u.get("bench") != "E2"):
                continue
            t = T[u["tpl_id"]]
            assert u["claim"] == t[u["wording"]], u["unit_id"]
            k = kind_of(t)
            cols = c.dictionary_columns(X.ds_dir(u))
            assert len(u["gold"]) == 1 and u["gold"][0]["type"] == "modification", u["unit_id"]
            gA1 = u["gold"]
            g = [exclusive(gA1[0])] if k == "only" else gA1
            f3.append(dict(unit_id=u["unit_id"], dom=dom, tpl_id=u["tpl_id"], seed=u["seed"], wording=u["wording"], claim=u["claim"],
                           claim_kind=k, world=u["world"], truth=bool(u["truth"]), ds_dir=str(X.ds_dir(u)), dict_id=u["dict_id"],
                           gold=g, gold_keys=keys(c, g, cols), gold_A1=gA1, gold_A1_keys=keys(c, gA1, cols)))
            if not u["world"].startswith("F3t"):
                continue
            assert k in ("stronger", "only") and u["truth"] is True
            world = "F3u" + u["world"][3:]
            dd = XO / "data" / dom / f"{world}_s{u['seed']}"
            assert (dd / X.CSV[dom]).exists() and sha(dd / "metadata.json") == sha(X.ds_dir(u) / "metadata.json"), u["unit_id"]
            uid = f"XO_{dom}_{u['tpl_id']}_s{u['seed']}"
            new.append(dict(unit_id=uid, dom=dom, tpl_id=u["tpl_id"], seed=u["seed"], wording=u["wording"], claim=u["claim"],
                            claim_kind=k, family="F3", world=world, src_world=u["world"], src_unit=u["unit_id"], run_id=u["run_id"],
                            truth=(k == "stronger"), primary=True, ds_dir=str(dd), dataset=str(dd.relative_to(XO)),
                            dict_id=u["dict_id"], gold=g, gold_keys=keys(c, g, cols), gold_A1=gA1, gold_A1_keys=keys(c, gA1, cols)))
            for arm, src, tag in (("pp", pp, "popper"), ("os", os_, "oneshot")):
                e = f"xo_q38_{arm}_{dom}"
                j = dict(src[u["run_id"]])
                assert j["tpl_id"] == u["tpl_id"] and j["wording"] == u["wording"] and int(j["seed"]) == int(u["seed"]), (e, u["unit_id"])
                j.update(dataset=str(dd), runner=f"{tag}_{RUNNER[dom]}", out_json=str(XO / "results" / e / f"{u['run_id']}.json"),
                         logdir=str(XO / "logs" / e / u["run_id"]), xo_unit=uid)
                jobs[e].append(j)
            n += 1
        assert n == N_NEW[dom], (dom, n)
    files = {"units_new.jsonl": new, "units_f3_existing.jsonl": f3, "units_all.jsonl": allu}
    for fn, rows in files.items():
        txt = "".join(json.dumps(r) + "\n" for r in rows)
        p = XO / "units" / fn
        if check:
            assert p.read_text() == txt, fn
        else:
            p.write_text(txt)
    for e, J in jobs.items():
        txt = "".join(json.dumps(j) + "\n" for j in J)
        p = XO / "results" / e / "jobs.jsonl"
        if check:
            assert p.read_text() == txt, e
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt)
    from collections import Counter
    print("new units:", len(new), dict(Counter((u["dom"], u["claim_kind"]) for u in new)))
    print("  by wording:", dict(Counter((u["dom"], u["wording"]) for u in new)), "| datasets:", len({u["ds_dir"] for u in new}))
    print("existing F3 units:", len(f3), dict(Counter((u["dom"], u["world"][:3] + ("t" if u["world"].startswith("F3t") else "f"), u["claim_kind"]) for u in f3)))
    print("all existing units:", len(allu), dict(Counter(u["dom"] for u in allu)))
    print("job lists:", {e: len(J) for e, J in jobs.items()})
    for fn in files:
        print(fn, "sha256", sha(XO / "units" / fn))
    for e in jobs:
        print(e, "jobs.jsonl sha256", sha(XO / "results" / e / "jobs.jsonl")[:16])


if __name__ == "__main__":
    main(check="--check" in sys.argv)
