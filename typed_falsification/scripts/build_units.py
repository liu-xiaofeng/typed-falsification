#!/usr/bin/env python3
"""Build the Fig 2 benchmark units: one unit per POPPER run of E1 (adni_rc1), E2, E3, E3b (same claim text, same
wording, same dataset), with its gold typed record(s) and the paired POPPER result files of both models.
Gold for E2/E3/E3b is derived mechanically from each template's `oracle` field; E1 gold is gold/e1_gold_A1.json.
Every gold record must compile (typed_core.compile_record). Reads job lists / templates / metadata only (no rows).
writes units/units.jsonl ; prints counts only.   usage: build_units.py
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
G = ROOT.parent / "experiments/1_sequential_agent/imaging_test_beds"
sys.path.insert(0, str(ROOT / "scripts"))
from typed_core import compile_record, dictionary_columns, spec_key  # noqa: E402

BENCH = {  # bench: (popper exp prefix, template file, data dir, outcome column)
    "E1": ("adni_rc1", "scripts/hypotheses_adni.json", "data/null_tables", None),
    "E2": ("e2", "scripts/e2/hypotheses_e2.json", "data/plasmode_E2", "mmse_slope_per_year"),
    "E3": ("e3", "scripts/e3/hypotheses_e3.json", "data/plasmode_E3", "mmse_slope_per_year"),
    "E3b": ("e3b", "scripts/e3b/hypotheses_e3b.json", "data/plasmode_E3b", "mmse_decline_per_year"),
}
MOD = {"amyloid_pos": {"subgroup": "amyloid_positive"}, "apoe4_carrier": {"subgroup": "apoe4_carrier"},
       "female": {"subgroup": "female"}, "age75": {"subgroup": "age_at_least", "value": 75}}


def path_dir(col):
    """pathological direction used by the E2 oracle contrast: lower FDG / hippocampal volume, higher tau / amyloid"""
    return "lower" if col.startswith(("fdg_", "hippocampus_")) else "higher"


def gold_from_oracle(o, y):
    hd = lambda d: "higher" if d == 1 else "lower"  # noqa: E731
    out = {"column": y, "direction": "worse"}
    if o["test"] == "marginal_slope":
        return dict(type="association", exposure={"column": o["x"], "direction": hd(o["direction"])}, outcome=out)
    if o["test"] == "adjusted_slope":
        return dict(type="independent_association", exposure={"column": o["x"], "direction": hd(o["direction"])},
                    outcome=out, adjust=list(o["adjust"]))
    if o["test"] == "contrast":
        return dict(type="comparison", exposures=[{"column": o["a"], "direction": path_dir(o["a"])},
                                                  {"column": o["b"], "direction": path_dir(o["b"])}], stronger=0, outcome=out)
    if o["test"] == "interaction":
        d = 1 if path_dir(o["x"]) == "higher" else -1
        assert y == "mmse_slope_per_year"
        return dict(type="modification", exposure={"column": o["x"], "direction": path_dir(o["x"])}, outcome=out,
                    modifier=MOD[o["m"]], stronger_in="inside" if o["direction"] * d > 0 else "outside")
    raise ValueError(o["test"])


def main():
    e1_gold = json.load(open(ROOT / "gold/e1_gold_A1.json"))["gold"]
    units, dict_ids = [], {}
    for bench, (pre, tfile, ddir, y) in BENCH.items():
        T = json.load(open(G / tfile))
        T = {t["hyp_id"]: t for t in T} if bench == "E1" else {t["tpl_id"]: t for t in T}
        jobs = {m: [json.loads(l) for l in open(G / f"results/{pre}_{m}/jobs.jsonl")] for m in ("q38", "w30")}
        assert [j["run_id"] for j in jobs["q38"]] == [j["run_id"] for j in jobs["w30"]] or \
            sorted(j["run_id"] for j in jobs["q38"]) == sorted(j["run_id"] for j in jobs["w30"]), bench
        for j in jobs["q38"]:
            if bench == "E1":
                h = T[j["hyp_id"]]
                claim, ds = h["hypothesis"], f"{ddir}/perm_{j['perm']:02d}"
                gold = e1_gold[j["hyp_id"]]
                meta = dict(tpl_id=j["hyp_id"], perm=j["perm"], kind=h["kind"], truth=False, family="E1", wording="as written")
            else:
                h = T[j["tpl_id"]]
                claim, ds = h[j["wording"]], f"{ddir}/{j['dataset']}"
                gold = [gold_from_oracle(h["oracle"], y)]
                meta = dict(tpl_id=j["tpl_id"], seed=j["seed"], wording=j["wording"], family=h["family"], world=h["world"],
                            truth=bool(h["truth"]), primary=bool(h["primary"]))
                for k in ("f", "target", "tracer", "src_tpl", "wording_kind"):
                    if k in h:
                        meta[k] = h[k]
            # the claim text must be exactly what POPPER saw (where the run left a result file)
            for m in ("q38", "w30"):
                rf = G / f"results/{pre}_{m}/{j['run_id']}.json"
                if rf.exists():
                    r = json.load(open(rf))
                    assert r.get("hypothesis", claim) == claim, (bench, j["run_id"], m)
            cols = dictionary_columns(G / ds)
            mh = hashlib.sha256(open(G / ds / "metadata.json", "rb").read()).hexdigest()[:12]
            dict_ids.setdefault(mh, ds)
            keys = [spec_key(compile_record(g, "A1", cols)) for g in gold]
            units.append(dict(unit_id=f"{bench}_{j['run_id']}", bench=bench, run_id=j["run_id"], claim=claim, dataset=ds,
                              dict_id=mh, gold=gold, gold_keys=keys,
                              popper={m: f"results/{pre}_{m}/{j['run_id']}.json" for m in ("q38", "w30")}, **meta))
    with open(ROOT / "units/units.jsonl", "w") as fh:
        for u in units:
            fh.write(json.dumps(u) + "\n")
    print("units:", len(units), dict(Counter(u["bench"] for u in units)))
    print("dictionaries:", {k: v.split("/")[1] for k, v in dict_ids.items()})
    print("unique typing inputs (claim x dictionary):", len({(u["claim"], u["dict_id"]) for u in units}),
          dict(Counter(u["bench"] for u in {(u["claim"], u["dict_id"]): u for u in units}.values())))
    print("gold types:", dict(Counter(u["gold"][0]["type"] for u in units)))


if __name__ == "__main__":
    main()
