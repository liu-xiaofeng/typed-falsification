#!/usr/bin/env python3
"""NI arm: claim x dataset units for every arm (prespecified_NI.txt sections 3, 6).

One unit per (writer, brief, template unit of the brief). Everything but the claim is copied from the frozen template unit
(typed_falsification/units/units.jsonl: dataset, data dictionary, gold record and keys, truth, family, world, seed ...), so the gold
test, the truth and the data are those of the brief's template. Empty claims (format rule F1 after the fix) are not claims
and get no unit (they are counted in the analysis). Prints counts only, never a claim.

  all   -> units/ni_units.jsonl        from claims/claims_<W>.jsonl (all writers present)
  mock  -> mock/units_mock.jsonl       dry run of FREEZE-2: writer MOCK, claim = the template unit's own wording, so
                                       every arm must reproduce its template result on the same dataset
Unit ids: NI_<writer>_<brief>_<template run id> (mock: NIMOCK_<brief>_<template run id>).
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

NI = Path(__file__).resolve().parents[1]
P3 = NI.parents[2]
COPY = ("bench", "dataset", "dict_id", "gold", "gold_keys", "tpl_id", "seed", "perm", "family", "world", "truth",
        "primary", "f", "target", "kind")


def build(claims: list[dict], mock: bool) -> list[dict]:
    key = {b["brief_id"]: b for b in json.load(open(NI / "private/briefs_KEY.json"))}
    T = {u["unit_id"]: u for u in map(json.loads, open(P3 / "typed_falsification/units/units.jsonl"))}
    out = []
    for c in claims:
        b = key[c["brief_id"]]
        for tu in b["units"]:
            t = T[tu["template_unit_id"]]
            assert t["dataset"] == tu["dataset"] and t["run_id"] == tu["run_id"]
            claim = t["claim"] if mock else c["claim"]
            uid = (f"NIMOCK_{b['brief_id']}_{t['run_id']}" if mock else f"NI_{c['writer']}_{b['brief_id']}_{t['run_id']}")
            u = {k: t.get(k) for k in COPY if k in t}
            u.update(unit_id=uid, run_id=uid, claim=claim, wording="template" if mock else "ni_written",
                     wording_kind="template" if mock else "written", writer=c["writer"], brief_id=b["brief_id"],
                     stratum=b["stratum"], template_unit_id=t["unit_id"], template_run_id=t["run_id"],
                     template_wording=t["wording"])
            out.append(u)
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "mock":
        key = json.load(open(NI / "private/briefs_KEY.json"))
        claims = [{"writer": "MOCK", "brief_id": b["brief_id"]} for b in key]
        path = NI / "mock/units_mock.jsonl"
        U = build(claims, mock=True)
    elif mode == "all":
        claims = []
        files = sorted((NI / "claims").glob("claims_W*.jsonl"))
        for f in files:
            claims += [json.loads(l) for l in open(f)]
        n_empty = sum(not c["claim"].strip() for c in claims)
        claims = [c for c in claims if c["claim"].strip()]
        path = NI / "units/ni_units.jsonl"
        U = build(claims, mock=False)
        print(f"claims files {[f.name for f in files]}; empty claims without units: {n_empty}")
    else:
        raise SystemExit(__doc__)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(u) + "\n" for u in U))
    print(f"{len(U)} units -> {path.relative_to(P3)} (sha256 {hashlib.sha256(path.read_bytes()).hexdigest()[:16]}); "
          f"by writer {dict(Counter(u['writer'] for u in U))}; by stratum {dict(sorted(Counter(u['stratum'] for u in U).items()))}")


if __name__ == "__main__":
    main()
