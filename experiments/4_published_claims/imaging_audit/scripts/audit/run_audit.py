#!/usr/bin/env python3
"""Fig 3 executor: every reading of every claim in every eligible chunk outside the claim's source cohorts.
usage:
  run_audit.py --tables D    --arm confirmed --permute <seed>   phase C validation: claims ALWAYS outcome-permuted on D
  run_audit.py --tables D    --controls                         phase C validation: control panel on D (real)
  run_audit.py --tables CONF --arm confirmed|raw [--permute s]  phase D (C2 + E tables; needs the frozen prereg)
  run_audit.py --tables CONF --controls                         phase D N1
Per (claim, reading, chunk): eligibility (exec_core.sample), and for eligible non-source chunks the frozen test
(typed_core.execute through exec_core): one-sided p in the claim's direction, statistic, n; the mixture-LR e-value;
the flipped-direction p (1 - p) and e-value. Output is test-level aggregates only (n, statistic, p, e).
Writes results/audit/<tables>_<arm|controls>[_perm<seed>]_tests.csv."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(F3 / "scripts/harmonise"))
sys.path.insert(0, str(F3 / "scripts/stats"))
sys.path.insert(0, str(F3 / "scripts"))
import exec_core as ec  # noqa: E402
import evalues as ev  # noqa: E402

tc = ec.tc
CONTROLS = {  # textbook associations (not claims), fixed 2026-11-17 before any C2 / E data; direction = expected
    "K1 amyloid higher in Dementia than CN": {"type": "association", "exposure": {"column": "amyloid_cortical_composite_suvr", "direction": "higher"}, "outcome": {"column": "diagnosis", "level": "Dementia", "versus": ["CN"]}},
    "K2 tau higher -> worse CDR-SB": {"type": "association", "exposure": {"column": "tau_temporal_metaroi_suvr", "direction": "higher"}, "outcome": {"column": "cdr_sb", "direction": "worse"}},
    "K3 older -> lower hippocampal ratio": {"type": "association", "exposure": {"column": "age", "direction": "higher"}, "outcome": {"column": "hippocampus_icv_ratio", "direction": "lower"}},
    "K4 FDG lower in Dementia than CN": {"type": "association", "exposure": {"column": "fdg_metaroi_suvr", "direction": "lower"}, "outcome": {"column": "diagnosis", "level": "Dementia", "versus": ["CN"]}},
    "K5 more APOE e4 -> higher amyloid": {"type": "association", "exposure": {"column": "apoe4_count", "direction": "higher"}, "outcome": {"column": "amyloid_cortical_composite_suvr", "direction": "higher"}},
    "K6 amyloid-positive -> higher tau": {"type": "association", "exposure": {"group": {"subgroup": "amyloid_positive"}}, "outcome": {"column": "tau_temporal_metaroi_suvr", "direction": "higher"}},
}


def tables(which):
    if which == "D":
        files = sorted((F3 / "data/D").glob("*.csv"))
    else:
        import freeze_fig3
        freeze_fig3.verify(require_gold_final=True)
        files = sorted((F3 / "data/C2").glob("*.csv")) + sorted((F3 / "data/E").glob("*.csv"))
    frames = [pd.read_csv(f, low_memory=False) for f in files if not f.name.endswith("_key.csv")]
    return pd.concat(frames, ignore_index=True)


def items(arm):
    """[(claim_id, pmid, reading id, record, source cohorts)]"""
    src = pd.read_csv(F3 / "lit/t_claims_sources.csv", dtype=str).fillna("")
    srcmap = dict(zip(src.claim_id, src.source_cohorts.str.split(";")))
    out = []
    if arm == "confirmed":
        for l in open(F3 / "lit/t_claim_readings.jsonl"):
            c = json.loads(l)
            seen = set()
            for r in c["readings"]:
                if "spec_key" in r and r["spec_key"] not in seen:
                    seen.add(r["spec_key"])
                    out.append((c["claim_id"], c["pmid"], r["k"], r["record"], srcmap.get(c["claim_id"], [])))
    else:
        for l in open(F3 / "lit/t_claim_records.jsonl"):
            c = json.loads(l)
            seen = set()
            for k, r in enumerate(c["raw_readings"]):
                if r["spec_key"] not in seen:
                    seen.add(r["spec_key"])
                    out.append((c["claim_id"], c["pmid"], k, r["record"], srcmap.get(c["claim_id"], [])))
    return out


def permute_outcome(g, spec, rng):
    g = g.copy()
    y = spec["y"]
    ok = g[y].notna()
    vals = g.loc[ok, y].to_numpy(copy=True)
    g.loc[ok, y] = vals[rng.permutation(len(vals))]
    return g


def run(D, its, permute=None):
    rows = []
    cols = list(D.columns)
    for cid, pmid, k, rec, source in its:
        spec = tc.compile_record(rec, "A1", cols)
        lab = ec.chunk(spec, D)
        for ch, g in D.groupby(lab):
            coh = ch.split("|")[0]
            row = {"claim_id": cid, "pmid": pmid, "reading": k, "chunk": ch, "cohort": coh, "source": coh in source}
            if permute is not None:
                h = int(hashlib.sha256(f"{cid}|{k}|{ch}".encode()).hexdigest()[:8], 16)
                rng = np.random.default_rng([permute, h])
                g = permute_outcome(g, spec, rng)
            s = ec.sample(spec, g)
            row.update(n_sample=s["n"], eligible=s["eligible"], why=s["why"])
            if s["eligible"] and not row["source"]:
                try:
                    r = tc.execute(spec, g)
                    p = float(r["p"])
                    row.update(n=r["n"], stat=r["stat"], p=p, p_flip=float(1.0 - p),
                               e=float(ev.e_mixlr(np.array([p]), np.array([r["n"]]))[0]),
                               e_flip=float(ev.e_mixlr(np.array([1.0 - p]), np.array([r["n"]]))[0]))
                except Exception as e:  # noqa: BLE001  (not estimable on this chunk: recorded, treated as ineligible)
                    row.update(eligible=False, why=f"fit: {type(e).__name__}")
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", choices=["D", "CONF"], required=True)
    ap.add_argument("--arm", choices=["confirmed", "raw"], default="confirmed")
    ap.add_argument("--permute", type=int, default=None)
    ap.add_argument("--controls", action="store_true")
    a = ap.parse_args()
    if a.tables == "D" and not a.controls and a.permute is None:
        raise SystemExit("on D, claims run only outcome-permuted (no claim result is computed before the freeze)")
    D = tables(a.tables)
    if a.controls:
        its = [(k, "control", 0, r, []) for k, r in CONTROLS.items()]
        its += [(k + " [FLIPPED]", "control", 0, flip(r), []) for k, r in CONTROLS.items()]
        name = f"{a.tables}_controls"
    else:
        its = items(a.arm)
        name = f"{a.tables}_{a.arm}" + (f"_perm{a.permute}" if a.permute is not None else "")
    T = run(D, its, a.permute)
    od = F3 / "results/audit"
    od.mkdir(parents=True, exist_ok=True)
    T.to_csv(od / f"{name}_tests.csv", index=False)
    ok = T[T.eligible & ~T.source]
    print(f"{name}: items {len(its)}; (item x chunk) rows {len(T)}; eligible non-source tests {len(ok)}; "
          f"items with >= 1 test {ok.claim_id.nunique()}")


def flip(rec):
    r = json.loads(json.dumps(rec))
    e = r["exposure"]
    if "group" in e:                      # group exposure: flip the outcome direction instead
        o = r["outcome"]
        o["direction"] = {"higher": "lower", "lower": "higher", "worse": "better", "better": "worse"}[o["direction"]]
    else:
        e["direction"] = {"higher": "lower", "lower": "higher"}[e["direction"]]
    return r


if __name__ == "__main__":
    main()
