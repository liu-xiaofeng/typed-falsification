#!/usr/bin/env python3
"""XG endpoints (experiments/3_record_checks/extended_grammar/PLAN_XG.md section 5; written before any held-out typing). Reads runs/<arm>_<key>/ and
results/exec_<arm>_<key>.csv; writes results/XG_summary.txt and results/XG_units.csv (aggregates and unit codes only).
  XG-1  held-out strict coverage, extended vs original (q38); paired difference; cluster bootstrap over datasets
        (2,000 resamples, seed 20261119); unit bootstrap secondary; Clopper-Pearson CIs for shares.
  XG-2  validity gates (results/gates.txt): every Type-I world, derive arithmetic and the compiler gate must pass; power
        gates descriptive (amendment by the analysis agent before freeze, after gate run 3, before any held-out output).
  XG-3  null-calibrated rejection of the compiled held-out tests (extended, q38), pooled by record type (<= 0.15 each).
  XG-4  q38 vs gemma4 under the extended grammar on held-out units: T-vs-U kappa (cluster bootstrap CI) and the share of
        units both type to the identical compiled tests.
  Secondary: lenient coverage; gemma4 coverage gain; support rate on DiscoveryBench gold (all claims p < 0.10);
        reason-code shift; ceiling (held-out units that stay U for reasons the grammar cannot fix); dev numbers;
        replies truncated at max_tokens; T records invalid after the retry.
usage: xg_analyze.py [--primary q38] [--second gemma4]"""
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
XG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(XG / "scripts"))
from xg_units import units  # noqa: E402

B, SEED = 2000, 20261119
CANNOT_FIX = {("U-dict", "variable_absent"), ("U-dict", "population_absent"), ("U-dict", "time_frame"), ("U-dict", "other"),
              ("U-dict", "derived")}   # derived kept: joins / reshapes / non-whitelisted computations remain outside


def cp(k, n):
    return (beta.ppf(0.025, k, n - k + 1) if k else 0.0, beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)


def fmt(k, n):
    if not n:
        return "0/0"
    lo, hi = cp(k, n)
    return f"{k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]"


def code_unit(run):
    """as XD-C cov_analyze.code_unit, plus record types and truncation"""
    if run is None:
        return dict(cls="missing", reason=None, lenient=False, keys=None, types=None, trunc=False, t_invalid=0)
    fin = run["final"]
    claims = (fin.get("parsed") or {}).get("atomic_claims") or []
    checks = fin.get("checks") or []
    trunc = any(a.get("finish") == "length" for a in run["attempts"])
    if not claims or len(checks) != len(claims):
        return dict(cls="U-form", reason="unparsable", lenient=False, keys=None, types=None, trunc=trunc, t_invalid=0)
    lab = []
    for c, ch in zip(claims, checks):
        if not isinstance(c, dict):
            lab.append(("U-form", "unparsable"))
        elif c.get("class") == "T":
            lab.append(("T", None) if ch.get("ok") else ("U-form", "T_invalid"))
        else:
            lab.append((c.get("class"), c.get("reason")))
    first = next((x for x in lab if x[0] != "T"), None)
    strict = first is None
    return dict(cls="T" if strict else first[0], reason=None if strict else first[1], lenient=any(x[0] == "T" for x in lab),
                keys=tuple(sorted(ch["spec_key"] for ch in checks)) if strict else None,
                types=tuple(sorted(str((c.get("record") or {}).get("type")) for c in claims)) if strict else None,
                trunc=trunc, t_invalid=sum(1 for x in lab if x[1] == "T_invalid"))


def load(exp, ids):
    out = {}
    for uid in ids:
        f = XG / "runs" / exp / f"{uid}.json"
        out[uid] = code_unit(json.load(open(f)) if f.exists() else None)
    return out


def boot_diff(rows, f, by_cluster=True):
    rng = random.Random(SEED)
    if by_cluster:
        g = {}
        for r in rows:
            g.setdefault(r["dataset"], []).append(r)
        keys = list(g)
        vals = []
        for _ in range(B):
            s = [r for k in (rng.choice(keys) for _ in keys) for r in g[k]]
            vals.append(np.mean([f(r) for r in s]))
    else:
        vals = [np.mean([f(rng.choice(rows)) for _ in rows]) for _ in range(B)]
    return np.percentile(vals, [2.5, 97.5])


def kappa(a, b, labels):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", default="q38")
    ap.add_argument("--second", default="gemma4")
    a = ap.parse_args()
    S = json.load(open(XG / "split.json"))
    U = {u["unit_id"]: u for u in units()}
    L = [f"XG endpoints (PLAN_XG.md; split sha256 in provenance; primary typer {a.primary}, second {a.second})", ""]
    allrows = []
    for split in ("heldout", "dev"):
        ids = S[f"{split}_unit_ids"]
        C = {(arm, key): load(f"{arm}_{key}", ids) for arm in ("original", "extended") for key in (a.primary, a.second)}
        rows = []
        for uid in ids:
            r = {"unit_id": uid, "dataset": U[uid]["dataset"], "domain": U[uid]["domain"], "split": split}
            for (arm, key), c in C.items():
                for k, v in c[uid].items():
                    r[f"{arm}_{key}_{k}"] = v
            rows.append(r)
        allrows += rows
        n = len(rows)
        P, Q = a.primary, a.second
        L.append(f"===== {split.upper()} ({n} units, {len({r['dataset'] for r in rows})} datasets)")
        miss = {f"{arm}_{key}": sum(r[f'{arm}_{key}_cls'] == 'missing' for r in rows) for arm in ("original", "extended") for key in (P, Q)}
        L.append(f"missing runs: {miss}")
        for key in (P, Q):
            done = [r for r in rows if r[f"original_{key}_cls"] != "missing" and r[f"extended_{key}_cls"] != "missing"]
            m = len(done)
            if not m:
                L.append(f"{key}: no paired runs yet")
                continue
            ko = sum(r[f"original_{key}_cls"] == "T" for r in done)
            ke = sum(r[f"extended_{key}_cls"] == "T" for r in done)
            f = lambda r, key=key: float(r[f"extended_{key}_cls"] == "T") - float(r[f"original_{key}_cls"] == "T")  # noqa: E731
            d = np.mean([f(r) for r in done])
            ci_c, ci_u = boot_diff(done, f, True), boot_diff(done, f, False)
            gained = sum(r[f"extended_{key}_cls"] == "T" and r[f"original_{key}_cls"] != "T" for r in done)
            lost = sum(r[f"extended_{key}_cls"] != "T" and r[f"original_{key}_cls"] == "T" for r in done)
            tag = "XG-1" if (split == "heldout" and key == P) else "secondary"
            L += [f"[{tag}] {key}: strict T original {fmt(ko, m)} | extended {fmt(ke, m)}",
                  f"        difference {d:+.3f}; cluster bootstrap over datasets [{ci_c[0]:+.3f}, {ci_c[1]:+.3f}]; unit bootstrap "
                  f"[{ci_u[0]:+.3f}, {ci_u[1]:+.3f}]; units gained {gained}, lost {lost}",
                  f"        lenient: original {fmt(sum(r[f'original_{key}_lenient'] for r in done), m)} | extended "
                  f"{fmt(sum(r[f'extended_{key}_lenient'] for r in done), m)}",
                  f"        replies truncated at max_tokens: original {sum(r[f'original_{key}_trunc'] for r in done)}, extended "
                  f"{sum(r[f'extended_{key}_trunc'] for r in done)}; units with a T record invalid after retry: original "
                  f"{sum(r[f'original_{key}_t_invalid'] > 0 for r in done)}, extended {sum(r[f'extended_{key}_t_invalid'] > 0 for r in done)}"]
            if tag == "XG-1":
                xg1 = (d, ci_c[0])
            ty = Counter(t for r in done if r[f"extended_{key}_cls"] == "T" for t in r[f"extended_{key}_types"])
            L.append(f"        record types in extended strict-T units: {dict(ty)}")
            for arm in ("original", "extended"):
                cc = Counter(f"{r[f'{arm}_{key}_cls']}:{r[f'{arm}_{key}_reason']}" for r in done if r[f"{arm}_{key}_cls"] != "T")
                L.append(f"        reason codes ({arm}): " + ", ".join(f"{k} {v}" for k, v in cc.most_common()))
            ceil = sum((r[f"extended_{key}_cls"], r[f"extended_{key}_reason"]) in CANNOT_FIX for r in done)
            L.append(f"        ceiling: units that stay U for reasons the grammar cannot fix (U-dict codes) {fmt(ceil, m)}")
        both = [r for r in rows if r[f"extended_{P}_cls"] not in ("missing",) and r[f"extended_{Q}_cls"] not in ("missing",)]
        if both:
            f2 = lambda r, k: "T" if r[f"extended_{k}_cls"] == "T" else "U"  # noqa: E731
            k2 = kappa([f2(r, P) for r in both], [f2(r, Q) for r in both], ["T", "U"])
            rng = random.Random(SEED)
            g = {}
            for r in both:
                g.setdefault(r["dataset"], []).append(r)
            ks = list(g)
            kb = []
            for _ in range(B):
                s = [r for k in (rng.choice(ks) for _ in ks) for r in g[k]]
                kb.append(kappa([f2(r, P) for r in s], [f2(r, Q) for r in s], ["T", "U"]))
            lo, hi = np.nanpercentile(kb, [2.5, 97.5])
            bt = [r for r in both if r[f"extended_{P}_cls"] == "T" and r[f"extended_{Q}_cls"] == "T"]
            ident = sum(r[f"extended_{P}_keys"] == r[f"extended_{Q}_keys"] for r in bt)
            tag = "XG-4" if split == "heldout" else "secondary"
            L += [f"[{tag}] extended grammar, {P} vs {Q} ({len(both)} units): T-vs-U kappa {k2:.3f} [{lo:.3f}, {hi:.3f}]; both T "
                  f"{fmt(len(bt), len(both))}; identical compiled tests {fmt(ident, len(both))} (of both-T: {ident}/{len(bt)})"]
        # execution (primary typer, extended)
        ef = XG / "results" / f"exec_extended_{P}.csv"
        if ef.exists():
            E = pd.read_csv(ef)
            E = E[E.unit_id.isin(ids)]
            if len(E):
                tag = "XG-3" if split == "heldout" else "secondary"
                L.append(f"[{tag}] null-calibrated rejection of compiled tests (extended, {P}), by record type (criterion <= 0.15):")
                worst = 0.0
                for t, g in E[E.null_reject.notna()].groupby("type"):
                    v = g.null_reject.mean()
                    worst = max(worst, v)
                    L.append(f"        {t:24s} records {len(g):3d}  mean null rejection {v:.3f}  (records with > 0.15: {(g.null_reject > 0.15).sum()})")
                L.append(f"        not executable: {int(E.p.isna().sum())} records ({dict(Counter(str(x).split(':')[0] for x in E.err.dropna()))})")
                if split == "heldout":
                    xg3 = worst
                u_ok = E.groupby("unit_id").p.apply(lambda s: s.notna().all())
                u_sup = E.groupby("unit_id").p.apply(lambda s: bool(s.notna().all() and (s < 0.10).all()))
                L.append(f"        support on DiscoveryBench gold (all claims p < 0.10; every gold hypothesis is supported): "
                         f"{fmt(int(u_sup.sum()), int(u_ok.sum()))} of executable strict-T units")
        L.append("")
    # gates + reading
    # XG-2 as amended by the analysis agent before freeze: every Type-I world + derive arithmetic + compiler gate must pass;
    # power gates are reported descriptively (results/gates.txt = gate run 3)
    gl = ((XG / "results/gates.txt").read_text() if (XG / "results/gates.txt").exists() else "").splitlines()
    ti = [l.strip() for l in gl if " Type-I " in l]
    pw = [l.strip() for l in gl if " power " in l]
    der = [l.strip() for l in gl if "derive:" in l]
    comp = [l.strip() for l in gl if l.strip()[:7] in ("PASS  X", "FAIL  X", "PASS  G", "FAIL  G")]
    g_ok = bool(ti) and bool(der) and bool(comp) and all(l.startswith("PASS") for l in ti + der + comp)
    pw_low = [l for l in pw if l.startswith("FAIL")]
    L.append(f"[XG-2] validity gates (every Type-I world, derive arithmetic, compiler gate; amended before freeze): "
             f"{'PASS' if g_ok else 'FAIL'} ({len(ti)} Type-I worlds, {len(comp)} compiler examples)")
    L.append(f"        power gates (descriptive): {len(pw) - len(pw_low)}/{len(pw)} >= 0.80" +
             (f"; below 0.80: {pw_low}" if pw_low else ""))
    try:
        d, lo = xg1
        x3 = xg3
        if d >= 0.20 and lo > 0.10 and g_ok and x3 <= 0.15:
            rd = "X-ext: the grammar is extensible - new claim forms enter with their own valid tests"
        elif d < 0.10:
            rd = "X-lim: coverage stays limited"
        else:
            rd = "X-partial: descriptive"
        L.append(f"READING (pre-written): gain {d:+.3f} (cluster CI lower {lo:+.3f}); gates {'pass' if g_ok else 'fail'}; worst XG-3 {x3:.3f} -> {rd}")
    except NameError:
        L.append("READING: not available (held-out primary endpoints incomplete)")
    (XG / "results/XG_summary.txt").write_text("\n".join(L) + "\n")
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, tuple) else v) for k, v in r.items()} for r in allrows]).to_csv(
        XG / "results/XG_units.csv", index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
