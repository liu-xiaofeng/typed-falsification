#!/usr/bin/env python3
"""MS (matched shuffle; experiments/1_sequential_agent/same_claims_shuffled/provenance/prespecified_MS.txt). Build the shuffled copy of every MS unit's own table and
the job lists of the sequential agent. Run ONLY after the prereg is frozen. Prints counts and hashes only (DUA: the
Alzheimer's tables derive from ADNI; no row, value or summary of a column is printed or written outside experiments/1_sequential_agent/same_claims_shuffled/data).

Units (fixed by the prereg): per field, the primary false structured-null claims (families F1-F3, truth False, primary) and
the false localizations (family T, truth False; Alzheimer's: bench E3 only, not the re-coded E3b copies), as listed in
<field units.jsonl>. Each unit gets ONE shuffled copy of its own table: the rows of the field's outcome block are permuted
jointly (one permutation, numpy default_rng seeded from the unit id), every other column stays with its row -- the
operation of the original permutation-null tables of that field. metadata.json is copied byte for byte.

Job lists: the unit's job of the ORIGINAL sequential-agent run list of its field (same run_id, task, template, wording,
seed, relevance, model ...) with only dataset (absolute path of the shuffled copy), out_json, logdir and runner changed.
  ms_q38_ad_e2 (240) + ms_q38_ad_e3 (32) | ms_q38_soc, ms_q38_gen, ms_q38_nh (152 each)
usage: ms_build.py [--check]   (--check: verify existing copies and job lists, write nothing)
"""
import ast
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P3 = Path(__file__).resolve().parents[4]
MS = P3 / "experiments/1_sequential_agent/same_claims_shuffled"
G, XD, NH = P3 / "experiments/1_sequential_agent/imaging_test_beds", P3 / "experiments/1_sequential_agent/social_science_and_genetics", P3 / "experiments/1_sequential_agent/health_survey"


def const(path, name):
    """literal value of a module-level assignment NAME = [...] (read from the frozen generator source, not imported)"""
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


OUTCOMES = {"ad": const(G / "scripts/make_null_tables.py", "OUTCOMES"),
            "soc": const(XD / "soc/scripts/soc_base.py", "OUTCOMES"),
            "gen": const(XD / "gen/scripts/gen_generate.py", "PHENO"),
            "nh": const(NH / "scripts/nh_base.py", "OUTCOMES")}
CSV = {"ad": "adni_pet_cohort.csv", "soc": "soc_cohort.csv", "gen": "gen_cohort.csv", "nh": "nh_cohort.csv"}
UNITS = {"ad": P3 / "typed_falsification/units/units.jsonl", "soc": XD / "typed/units/units.jsonl",
         "gen": XD / "typed/units/units.jsonl", "nh": NH / "typed/units/units.jsonl"}
RELEASE = {"ad": P3 / "release_repo/typed_falsification/units/units.jsonl", "soc": P3 / "release_repo/experiments/1_sequential_agent/social_science_and_genetics/typed/units/units.jsonl",
           "gen": P3 / "release_repo/experiments/1_sequential_agent/social_science_and_genetics/typed/units/units.jsonl", "nh": P3 / "release_repo/experiments/1_sequential_agent/health_survey/typed/units/units.jsonl"}
SRC_BASE = {"ad": G, "soc": XD, "gen": XD, "nh": NH}          # units' "dataset" is relative to this
ORIG_JOBS = {"ms_q38_ad_e2": G / "results/e2_q38/jobs.jsonl", "ms_q38_ad_e3": G / "results/e3_q38/jobs.jsonl",
             "ms_q38_soc": XD / "results/xd_q38_pp_soc/jobs.jsonl", "ms_q38_gen": XD / "results/xd_q38_pp_gen/jobs.jsonl",
             "ms_q38_nh": NH / "results/nh_q38_pp/jobs.jsonl"}
RUNNER = {"ad": "popper_ad", "soc": "popper_xd", "gen": "popper_xd", "nh": "popper_nh"}
N_EXPECT = {"ms_q38_ad_e2": 240, "ms_q38_ad_e3": 32, "ms_q38_soc": 152, "ms_q38_gen": 152, "ms_q38_nh": 152}


def unit_seed(unit_id: str) -> int:
    return int(hashlib.sha256(f"MS|{unit_id}".encode()).hexdigest()[:8], 16)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def select(field):
    U = [json.loads(l) for l in open(UNITS[field])]
    if field != "ad":
        U = [u for u in U if u["dom"] == field]
    pf = [u for u in U if u["family"] in ("F1", "F2", "F3") and not u["truth"] and u.get("primary") is True]
    loc = [u for u in U if u["family"] == "T" and not u["truth"] and (field != "ad" or u["bench"] == "E3")]
    # the release copies must list the same units with the same claims and datasets
    R = {u["unit_id"]: u for u in (json.loads(l) for l in open(RELEASE[field]))}
    for u in pf + loc:
        r = R[u["unit_id"]]
        assert (r["claim"], r["dataset"], r["run_id"]) == (u["claim"], u["dataset"], u["run_id"]), u["unit_id"]
    return pf, loc


def exp_of(field, u):
    if field == "ad":
        return "ms_q38_ad_e2" if u["bench"] == "E2" else "ms_q38_ad_e3"
    return f"ms_q38_{field}"


def main(check=False):
    rows, jobs = [], {e: [] for e in ORIG_JOBS}
    orig = {e: {j["run_id"]: j for j in (json.loads(l) for l in open(f))} for e, f in ORIG_JOBS.items()}
    for field in ("ad", "soc", "gen", "nh"):
        pf, loc = select(field)
        assert len(pf) == 240 if field == "ad" else len(pf) == 120, (field, len(pf))
        assert len(loc) == 32, (field, len(loc))
        cache = {}
        for u in pf + loc:
            src = SRC_BASE[field] / u["dataset"]
            dst = MS / "data" / field / u["unit_id"]
            seed = unit_seed(u["unit_id"])
            if not check:
                if str(src) not in cache:
                    cache = {str(src): pd.read_csv(src / CSV[field], low_memory=False)}
                t = cache[str(src)]
                oc = OUTCOMES[field]
                assert set(oc) <= set(t.columns), (field, u["unit_id"])
                idx = np.random.default_rng(seed).permutation(len(t))
                s = t.copy()
                for c in oc:      # amendment MS-A1: one shared index -> the block's rows permuted jointly; dtypes kept
                    s[c] = t[c].to_numpy()[idx]
                # checks (no output of values): same shape and columns, non-outcome columns unchanged, outcome columns
                # are a row permutation of the original block
                assert list(s.columns) == list(t.columns) and len(s) == len(t)
                rest = [c for c in t.columns if c not in oc]
                assert s[rest].equals(t[rest])
                assert s[oc].reset_index(drop=True).equals(t[oc].iloc[idx].reset_index(drop=True))
                dst.mkdir(parents=True, exist_ok=True)
                s.to_csv(dst / CSV[field], index=False)
                shutil.copyfile(src / "metadata.json", dst / "metadata.json")
                fixed = int((idx == np.arange(len(t))).sum())
            else:
                fixed = -1
            assert sha(dst / "metadata.json") == sha(src / "metadata.json")
            rows.append(dict(field=field, unit_id=u["unit_id"], run_id=u["run_id"], src=str(u["dataset"]), seed=seed,
                             n_rows=len(cache[str(src)]) if not check else -1, fixed_points=fixed,
                             sha256_csv=sha(dst / CSV[field]), sha256_src_csv=sha(src / CSV[field])))
            e = exp_of(field, u)
            j = dict(orig[e][u["run_id"]])
            j.update(dataset=str(dst), runner=RUNNER[field], out_json=str(MS / "results" / e / f"{u['run_id']}.json"),
                     logdir=str(MS / "logs" / e / u["run_id"]))
            jobs[e].append(j)
    for e, J in jobs.items():
        assert len(J) == N_EXPECT[e], (e, len(J))
        # keep the ORIGINAL run order of the list
        order = {rid: k for k, rid in enumerate(orig[e])}
        J.sort(key=lambda j: order[j["run_id"]])
        if not check:
            d = MS / "results" / e
            d.mkdir(parents=True, exist_ok=True)
            (d / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in J))
        else:
            old = [json.loads(l) for l in open(MS / "results" / e / "jobs.jsonl")]
            assert old == J, e
    M = pd.DataFrame(rows)
    if not check:
        M.to_csv(MS / "data/MANIFEST.tsv", sep="\t", index=False)
    else:
        old = pd.read_csv(MS / "data/MANIFEST.tsv", sep="\t")
        assert list(old.sha256_csv) == list(M.sha256_csv)
    print("units per field:", M.groupby("field").size().to_dict())
    print("job lists:", {e: len(J) for e, J in jobs.items()})
    print("source tables:", M.groupby("field").src.nunique().to_dict(), "| shuffled copies:", M.sha256_csv.nunique())
    if not check:
        print("fixed points per copy (median):", M.groupby("field").fixed_points.median().to_dict())
        print("MANIFEST sha256", sha(MS / "data/MANIFEST.tsv"))
    for e in jobs:
        f = MS / "results" / e / "jobs.jsonl"
        print(e, "jobs.jsonl sha256", sha(f))


if __name__ == "__main__":
    main(check="--check" in sys.argv)
