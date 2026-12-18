#!/usr/bin/env python3
"""XO datasets (D1): experiments/3_record_checks/exclusive_claims/data/<field>/<F3u world>_s<seed>/{<field csv>, metadata.json}, seeds 1-4. The table comes from
the field's own generator (xo_worlds.Gen); metadata.json is copied byte for byte from the F3t dataset of the same world
number and seed (the dictionary the agents saw for the same claims). Checks (asserted; counts and hashes printed only):
same columns and row count as the F3t dataset, every non-outcome column identical to it, dictionaries identical.
Also writes experiments/3_record_checks/exclusive_claims/scripts/worlds_xo.json and experiments/3_record_checks/exclusive_claims/data/MANIFEST.tsv. Prints aggregates only (DUA).
usage: xo_generate.py [--check]
"""
import ast
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xo_core as X  # noqa: E402
import xo_worlds as XW  # noqa: E402

XO = X.XO
SRCDATA = {"ad": X.P3 / "experiments/1_sequential_agent/imaging_test_beds/data/plasmode_E2", "soc": X.P3 / "experiments/1_sequential_agent/social_science_and_genetics/soc/data", "gen": X.P3 / "experiments/1_sequential_agent/social_science_and_genetics/gen/data",
           "nh": X.P3 / "experiments/1_sequential_agent/health_survey/data"}


def const(path, name):
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


OUTCOMES = {"ad": const(X.P3 / "experiments/1_sequential_agent/imaging_test_beds/scripts/make_null_tables.py", "OUTCOMES"),
            "soc": const(X.P3 / "experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/soc_base.py", "OUTCOMES"),
            "gen": const(X.P3 / "experiments/1_sequential_agent/social_science_and_genetics/gen/scripts/gen_generate.py", "PHENO"),
            "nh": const(X.P3 / "experiments/1_sequential_agent/health_survey/scripts/nh_base.py", "OUTCOMES")}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(check=False):
    rows, allw = [], {}
    for field in X.FIELDS:
        W = XW.worlds(field)
        new = {k: v for k, v in W.items() if k.startswith("F3u")}
        allw[field] = list(new.values())
        G = None if check else XW.Gen(field)
        for name, w in sorted(new.items()):
            for s in w["seeds"]:
                src = SRCDATA[field] / f"{w['src_world']}_s{s}"
                dst = XO / "data" / field / f"{name}_s{s}"
                if not check:
                    out = G.make(w, s)
                    ref = pd.read_csv(src / X.CSV[field], low_memory=False)
                    dst.mkdir(parents=True, exist_ok=True)
                    out.to_csv(dst / X.CSV[field], index=False)
                    shutil.copyfile(src / "metadata.json", dst / "metadata.json")
                    back = pd.read_csv(dst / X.CSV[field], low_memory=False)
                    assert list(back.columns) == list(ref.columns) and len(back) == len(ref), (field, name, s)
                    rest = [c for c in ref.columns if c not in OUTCOMES[field]]
                    assert back[rest].equals(ref[rest]), (field, name, s)
                    n_out = int(back[OUTCOMES[field]].notna().any(axis=1).sum())
                else:
                    n_out = -1
                assert sha(dst / "metadata.json") == sha(src / "metadata.json")
                rows.append(dict(field=field, world=name, src_world=w["src_world"], seed=s, dataset=str(dst.relative_to(XO)),
                                 n_rows_with_outcome=n_out, sha256_csv=sha(dst / X.CSV[field]), sha256_metadata=sha(dst / "metadata.json")))
    M = pd.DataFrame(rows)
    if not check:
        json.dump(allw, open(XO / "scripts/worlds_xo.json", "w"), indent=1)
        M.to_csv(XO / "data/MANIFEST.tsv", sep="\t", index=False)
    else:
        old = pd.read_csv(XO / "data/MANIFEST.tsv", sep="\t")
        assert list(old.sha256_csv) == list(M.sha256_csv)
    print("datasets per field:", M.groupby("field").size().to_dict(), "| worlds:", M.groupby("field").world.nunique().to_dict())
    print("distinct tables:", M.sha256_csv.nunique(), "| dictionaries per field:", M.groupby("field").sha256_metadata.nunique().to_dict())
    print("worlds_xo.json sha256", sha(XO / "scripts/worlds_xo.json"), "| MANIFEST sha256", sha(XO / "data/MANIFEST.tsv"))


if __name__ == "__main__":
    main(check="--check" in sys.argv)
