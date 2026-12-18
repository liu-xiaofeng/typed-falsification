#!/usr/bin/env python3
"""XG step 0 (written and run BEFORE any extended-grammar development): split the 14 DiscoveryBench REAL datasets of the
XD-C units into dev / held-out.

Rule (fixed here):
  1. Dataset families = connected components of datasets that share a hypothesis text (case-insensitive) or have a
     column-name Jaccard > 0.2 (raw / processed variants of one source). A family is never split (no text leakage).
  2. Enumerate every assignment of families to {dev, held-out}. Keep the admissible ones:
     (a) every domain with >= 2 families has at least one family on each side (stratification by domain);
     (b) held-out holds 40-60% of the 158 units.
  3. Pick one admissible assignment uniformly at random with numpy default_rng(20261119).
Writes experiments/3_record_checks/extended_grammar/split.json (prints counts only; no hypothesis text is printed)."""
import hashlib
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
XG = Path(__file__).resolve().parents[1]
COV = XG.parents[2] / "experiments/1_sequential_agent/social_science_and_genetics/coverage"
sys.path.insert(0, str(COV / "scripts"))
from cov_annotate import units  # noqa: E402

SEED = 20261119


def main():
    U = units()
    texts, cols, dom, n = defaultdict(set), {}, {}, defaultdict(int)
    for u in U:
        ds = u["dataset"]
        texts[ds].add(u["hypothesis"].strip().lower())
        cols[ds] = {c["name"] for t in u["dictionary"] for c in t["columns"]}
        dom[ds] = u["domain"]
        n[ds] += 1
    D = sorted(texts)
    parent = {d: d for d in D}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for a, b in itertools.combinations(D, 2):
        jac = len(cols[a] & cols[b]) / max(1, len(cols[a] | cols[b]))
        if texts[a] & texts[b] or jac > 0.2:
            parent[find(a)] = find(b)
    fam = defaultdict(list)
    for d in D:
        fam[find(d)].append(d)
    F = sorted((sorted(v) for v in fam.values()), key=lambda v: v[0])
    fdom = [dom[f[0]] for f in F]
    assert all(len({dom[d] for d in f}) == 1 for f in F), "a family spans two domains"
    fn = [sum(n[d] for d in f) for f in F]
    N = sum(fn)
    multi = {d for d in set(fdom) if fdom.count(d) >= 2}
    adm = []
    for bits in itertools.product((0, 1), repeat=len(F)):     # 1 = held-out
        ok = all(len({b for b, fd in zip(bits, fdom) if fd == d}) == 2 for d in multi)
        h = sum(x for x, b in zip(fn, bits) if b)
        if ok and 0.40 * N <= h <= 0.60 * N:
            adm.append(bits)
    rng = np.random.default_rng(SEED)
    pick = adm[int(rng.integers(len(adm)))]
    out = {"seed": SEED, "rule": __doc__.split("Rule (fixed here):")[1].split("Writes")[0].strip(),
           "families": [{"datasets": f, "domain": fd, "units": k, "side": "heldout" if b else "dev"}
                        for f, fd, k, b in zip(F, fdom, fn, pick)],
           "n_admissible": len(adm), "n_units": N}
    out["dev_datasets"] = sorted(d for f, b in zip(F, pick) if not b for d in f)
    out["heldout_datasets"] = sorted(d for f, b in zip(F, pick) if b for d in f)
    out["dev_units"] = sum(n[d] for d in out["dev_datasets"])
    out["heldout_units"] = sum(n[d] for d in out["heldout_datasets"])
    out["dev_unit_ids"] = sorted(u["unit_id"] for u in U if u["dataset"] in out["dev_datasets"])
    out["heldout_unit_ids"] = sorted(u["unit_id"] for u in U if u["dataset"] in out["heldout_datasets"])
    p = XG / "split.json"
    if p.exists():
        raise SystemExit("split.json exists - the split is written once")
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(f"families {len(F)}; admissible assignments {len(adm)}; units {N}")
    for f in out["families"]:
        print(f"  {f['side']:8s} {f['domain']:13s} {f['units']:3d}  {', '.join(f['datasets'])}")
    print(f"dev: {len(out['dev_datasets'])} datasets, {out['dev_units']} units | held-out: {len(out['heldout_datasets'])} datasets, "
          f"{out['heldout_units']} units")
    print("sha256", hashlib.sha256(p.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
