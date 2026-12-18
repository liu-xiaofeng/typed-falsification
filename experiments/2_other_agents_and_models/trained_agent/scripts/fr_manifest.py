#!/usr/bin/env python3
"""sha256 manifest of every source table used by the FR jobs (taken before production, verified afterwards).
usage: fr_manifest.py write | verify"""
import glob, hashlib, json, os, sys
sys.dont_write_bytecode = True
P3 = ""
OUT = f"{P3}/experiments/2_other_agents_and_models/trained_agent/provenance/source_tables.sha256"
def tables():
    seen = set()
    for f in sorted(glob.glob(f"{P3}/experiments/2_other_agents_and_models/trained_agent/results/fr_fisher14_c_*/jobs.jsonl")):
        for l in open(f):
            j = json.loads(l); t = j["task"]
            ds = j.get("dataset")
            d = {"e2": f"{P3}/experiments/1_sequential_agent/imaging_test_beds/data/plasmode_E2/{ds}", "e3": f"{P3}/experiments/1_sequential_agent/imaging_test_beds/data/plasmode_E3/{ds}",
                 "adni": f"{P3}/experiments/1_sequential_agent/imaging_test_beds/data/null_tables/perm_{int(j.get('perm') or 0):02d}",
                 "xd_soc": f"{P3}/experiments/1_sequential_agent/social_science_and_genetics/soc/data/{ds}", "xd_gen": f"{P3}/experiments/1_sequential_agent/social_science_and_genetics/gen/data/{ds}"}[t]
            seen.add(os.path.join(d, json.load(open(os.path.join(d, "metadata.json")))["datasets"][0]["name"]))
    return sorted(seen)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
cur = {p: sha(p) for p in tables()}
if sys.argv[1] == "write":
    open(OUT, "w").write("".join(f"{h}  {p}\n" for p, h in cur.items())); print("manifest written:", len(cur), "tables")
else:
    old = dict((l.split("  ", 1)[1].strip(), l.split("  ", 1)[0]) for l in open(OUT))
    bad = [p for p in old if cur.get(p) != old[p]]
    print("verify:", len(old), "tables,", len(bad), "changed"); sys.exit(1 if bad else 0)
