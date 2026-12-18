#!/usr/bin/env python3
"""XD-C step 4: endpoints of PLAN_coverage.md section 4 from runs/<annotator>/*.json. Prints and writes aggregate
results only (results/coverage_summary.txt, results/units_coded.csv). E5 runs compiled tests on the public
DiscoveryBench tables and reports only p-value summaries.
usage: cov_analyze.py [--a claude] [--b gpt_xd]"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

sys.dont_write_bytecode = True
COV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COV / "scripts"))
import typed_core_db as tc  # noqa: E402
from cov_annotate import units  # noqa: E402

DB = COV.parents[3] / "experiments/1_sequential_agent/imaging_test_beds/popper_bench_data/benchmark/discoverybench/discoverybench/real"
CL4 = ["T", "U-dict", "U-form", "U-vague"]


def cp(k, n):
    return (beta.ppf(0.025, k, n - k + 1) if k else 0.0, beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)


def fmt(k, n):
    lo, hi = cp(k, n)
    return f"{k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]" if n else "0/0"


def kappa(a, b, labels):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def boot(rows, f, labels, B=2000, seed=20261119):
    rng = random.Random(seed)
    by = {}
    for r in rows:
        by.setdefault(r["dataset"], []).append(r)
    keys = list(by)
    out = []
    for _ in range(B):
        s = [r for k in (rng.choice(keys) for _ in keys) for r in by[k]]
        out.append(kappa([f(r, "a") for r in s], [f(r, "b") for r in s], labels))
    return np.nanpercentile(out, [2.5, 97.5])


def code_unit(run):
    """-> dict(strict class, strict reason, lenient T, keys (tuple of spec keys if strict T), n_claims, n_T_invalid)"""
    if run is None:
        return dict(cls="missing", reason=None, lenient=False, keys=None, n=0, t_invalid=0, records=None)
    fin = run["final"]
    claims = (fin.get("parsed") or {}).get("atomic_claims") or []
    checks = fin.get("checks") or []
    if not claims or len(checks) != len(claims):
        return dict(cls="U-form", reason="unparsable", lenient=False, keys=None, n=len(claims), t_invalid=0, records=None)
    lab = []
    for c, ch in zip(claims, checks):
        if c.get("class") == "T":
            lab.append(("T", None) if ch.get("ok") else ("U-form", "T_invalid"))
        else:
            lab.append((c.get("class"), c.get("reason")))
    first_non_t = next((x for x in lab if x[0] != "T"), None)
    strict = first_non_t is None
    keys = tuple(sorted(ch["spec_key"] for ch in checks)) if strict else None
    return dict(cls="T" if strict else first_non_t[0], reason=None if strict else first_non_t[1],
                lenient=any(x[0] == "T" for x in lab), keys=keys, n=len(claims),
                t_invalid=sum(1 for x in lab if x[1] == "T_invalid"),
                records=[(c.get("table"), c.get("record")) for c in claims] if strict else None)


def execute_unit(u, records):
    """run every compiled record of the unit on its real table -> list of p or error strings"""
    split = "test" if (DB / "test" / u["dataset"]).exists() else "train"
    tabs = {t["name"]: t for t in u["dictionary"]}
    out = []
    for table, rec in records:
        try:
            cols = tc.configure(tabs[table])
            spec = tc.compile_record(rec, "A1", cols)
            df = tc.load_table(DB / split / u["dataset"] / table)
            out.append(tc.execute(spec, df)["p"])
        except Exception as e:  # noqa: BLE001
            out.append(f"{type(e).__name__}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="claude")
    ap.add_argument("--b", default="gpt_xd")
    a = ap.parse_args()
    U = units()
    rows = []
    for u in U:
        r = {"unit_id": u["unit_id"], "dataset": u["dataset"], "domain": u["domain"], "popper": u["in_popper_subset"],
             "n_items": len(u["item_ids"])}
        for side, exp in (("a", a.a), ("b", a.b)):
            f = COV / "runs" / exp / f"{u['unit_id']}.json"
            c = code_unit(json.load(open(f)) if f.exists() else None)
            for k, v in c.items():
                r[f"{side}_{k}"] = v
        rows.append(r)
    done = [r for r in rows if r["a_cls"] != "missing" and r["b_cls"] != "missing"]
    L = [f"XD-C coverage of the typed grammar on DiscoveryBench real hypotheses (PLAN_coverage.md; annotators A = {a.a}, B = {a.b})",
         f"units {len(rows)}; annotated by both {len(done)}; missing A {sum(r['a_cls'] == 'missing' for r in rows)}, "
         f"B {sum(r['b_cls'] == 'missing' for r in rows)}", ""]
    n = len(done)
    L.append("E1 share T (strict; all atomic claims T and compiled):")
    for side, nm in (("a", a.a), ("b", a.b)):
        k = sum(r[f"{side}_cls"] == "T" for r in done)
        kl = sum(r[f"{side}_lenient"] for r in done)
        ti = sum(r[f"{side}_t_invalid"] > 0 for r in done)
        L.append(f"  {nm}: strict {fmt(k, n)}; lenient (>= 1 claim T) {fmt(kl, n)}; units with a T record invalid after retry {ti}")
    S = np.mean([sum(r[f"{s}_cls"] == "T" for r in done) / n for s in "ab"]) if n else float("nan")
    both = [r for r in done if r["a_cls"] == "T" and r["b_cls"] == "T"]
    ident = [r for r in both if r["a_keys"] == r["b_keys"]]
    L += [f"  mean of the two strict shares S = {S:.3f}",
          f"E2 both T (strict): {fmt(len(both), n)}; both T with identical compiled tests: {fmt(len(ident), n)}", ""]
    L.append("E1 by domain (A strict | B strict | both T | identical):")
    for d in sorted({r["domain"] for r in done}):
        sub = [r for r in done if r["domain"] == d]
        m = len(sub)
        L.append(f"  {d:13s} n {m:3d}: A {fmt(sum(r['a_cls'] == 'T' for r in sub), m)} | B {fmt(sum(r['b_cls'] == 'T' for r in sub), m)} | "
                 f"both {sum(r['a_cls'] == 'T' and r['b_cls'] == 'T' for r in sub)} | identical "
                 f"{sum(r['a_cls'] == 'T' and r['b_cls'] == 'T' and r['a_keys'] == r['b_keys'] for r in sub)}")
    sub = [r for r in done if r["popper"]]
    m = len(sub)
    L.append(f"  POPPER subset n {m}: A {fmt(sum(r['a_cls'] == 'T' for r in sub), m)} | B {fmt(sum(r['b_cls'] == 'T' for r in sub), m)} | "
             f"both {sum(r['a_cls'] == 'T' and r['b_cls'] == 'T' for r in sub)}")
    L.append("")
    f4 = lambda r, s: r[f"{s}_cls"] if r[f"{s}_cls"] in CL4 else "U-form"  # noqa: E731
    f2 = lambda r, s: "T" if r[f"{s}_cls"] == "T" else "U"  # noqa: E731
    if n:
        k4, k2 = kappa([f4(r, "a") for r in done], [f4(r, "b") for r in done], CL4), \
            kappa([f2(r, "a") for r in done], [f2(r, "b") for r in done], ["T", "U"])
        c4, c2 = boot(done, f4, CL4), boot(done, f2, ["T", "U"])
        agree4 = sum(f4(r, "a") == f4(r, "b") for r in done)
        L += [f"E3 agreement: 4-class {agree4}/{n} = {agree4 / n:.3f}, kappa {k4:.3f} [{c4[0]:.3f}, {c4[1]:.3f}]; "
              f"T-vs-U kappa {k2:.3f} [{c2[0]:.3f}, {c2[1]:.3f}] (cluster bootstrap over {len({r['dataset'] for r in done})} datasets)", ""]
    L.append("E4 reason codes among non-T units (strict code = first non-T claim):")
    for side, nm in (("a", a.a), ("b", a.b)):
        cc = Counter(f"{r[f'{side}_cls']}:{r[f'{side}_reason']}" for r in done if r[f"{side}_cls"] != "T")
        L.append(f"  {nm}: " + ", ".join(f"{k} {v}" for k, v in cc.most_common()))
    ag = Counter(f"{r['a_cls']}:{r['a_reason']}" for r in done
                 if r["a_cls"] != "T" and (r["a_cls"], r["a_reason"]) == (r["b_cls"], r["b_reason"]))
    L.append("  same class and code from both: " + ", ".join(f"{k} {v}" for k, v in ag.most_common()))
    L.append("")
    # E5 exploratory execution
    byid = {u["unit_id"]: u for u in U}
    res = []
    for r in ident:
        ps = execute_unit(byid[r["unit_id"]], r["a_records"])
        res.append((r["unit_id"], ps))
    allnum = [(uid, ps) for uid, ps in res if all(isinstance(p, float) for p in ps)]
    sup = sum(all(p < 0.10 for p in ps) for _, ps in allnum)
    nclaims = sum(len(ps) for _, ps in allnum)
    sup_c = sum(p < 0.10 for _, ps in allnum for p in ps)
    errs = Counter(p for _, ps in res for p in ps if not isinstance(p, float))
    L += ["E5 (exploratory) units both annotators typed to identical tests, run on the real DiscoveryBench table:",
          f"  executable {len(allnum)}/{len(ident)} (errors {dict(errs)}); every claim P < 0.10 in the claimed direction: "
          f"{fmt(sup, len(allnum))}; claims {fmt(sup_c, nclaims)} (DiscoveryBench gold: all supported)", ""]
    S_txt = ("outside AD the grammar expresses most benchmark hypotheses as written" if S >= 0.5 else
             "the grammar expresses a substantial minority; the gaps are the leading reason codes (E4)" if S >= 0.2 else
             "outside AD, too, few hypotheses are testable as written; the coverage bottleneck generalises")
    L.append(f"READING (pre-written, PLAN section 5): S = {S:.3f} -> '{S_txt}'")
    (COV / "results").mkdir(exist_ok=True)
    (COV / "results/coverage_summary.txt").write_text("\n".join(L) + "\n")
    pd.DataFrame([{k: v for k, v in r.items() if not k.endswith(("_keys", "_records"))} for r in rows]).to_csv(
        COV / "results/units_coded.csv", index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
