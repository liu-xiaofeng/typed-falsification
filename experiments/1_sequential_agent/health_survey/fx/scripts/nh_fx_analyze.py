#!/usr/bin/env python3
"""NH-FX analysis (experiments/1_sequential_agent/health_survey/fx/PRESPECIFIED_NH_FX_DRAFT.txt section 5), written 2026-11-21 BEFORE any frontier output.
Aggregates only; nothing individual is printed.

Bed (NHANES test bed): endpoint definitions, oracle, Clopper-Pearson CIs and the cluster bootstrap are IMPORTED from the
frozen experiments/1_sequential_agent/health_survey/scripts/nh_analyze.py (not modified; its own per-key summaries are produced by running it unchanged with the
frontier keys). Added here, per model key:
  G-fail / T-hold     exactly the frozen NH rules (recomputed from the imported endpoints, for one table);
  FX R1 / R2          the FX section 8 rule as operationalised in the FX code: R1 = sequential Type-I > 0.12 with 95% lower
                      bound > 0.10 in F2 or F3, OR false localisation > 0.12 with lower bound > 0.10; R2 = F1, F2, F3 Type-I
                      and false localisation all <= 0.12; otherwise 'between R1 and R2'. The FX text variant (T clause without
                      the lower bound) is printed alongside;
  O-dep               over ALL keys given (frontier + open): one-shot structured-null Type-I differs by >= 0.10 between two
                      models with non-overlapping 95% CIs while both meet T-hold;
  mechanism (FX)      validated sequential runs whose log directory has NO code_exec.jsonl (= verdict without any executed
                      code), by run group; exploratory, definition as experiments/1_sequential_agent/frontier_models/scripts/fx_mechanism.py.
Audit (the 32 executed NH-AUDIT papers; executed set and typed verdicts B / C read from the FROZEN
experiments/1_sequential_agent/health_survey/audit/results/NH_audit_supplement.tsv, never recomputed):
  R2-FX  P(POPPER supports AND typed spec C does not) >= 0.10 with Clopper-Pearson lower bound > 0 (the frozen R2 rule);
         also POPPER supported, POPPER - typed C (paired bootstrap 10,000, seed 20261119), kappa vs B and C, McNemar vs C,
         and paired against the Qwen3.8 POPPER result on the same papers. POPPER supported = res True and no error (frozen).
Directories: bed experiments/1_sequential_agent/health_survey/results/nh_<key>_{pp,os} (+ typed experiments/1_sequential_agent/health_survey/typed/results/exec_A1_<key>.csv); sequential logs
experiments/1_sequential_agent/health_survey/logs/nh_<key>_pp/<run_id>/; audit experiments/1_sequential_agent/health_survey/fx/results/audit_pp_<key>/ (q38: the frozen experiments/1_sequential_agent/health_survey/audit/results/nh_pp_q38/).
usage: nh_fx_analyze.py --keys claude gpt_xd gemini [--open q38 gemma4 glimmer] [--out NH_FX_summary]
       (code check on the existing open-model outputs: --keys q38 --open gemma4 glimmer --out NH_FX_CODECHECK -> experiments/1_sequential_agent/health_survey/fx/dry/)"""
import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FX = Path(__file__).resolve().parents[1]
NH = FX.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(NH / "scripts"))
import nh_analyze as na  # noqa: E402  (frozen; import only defines functions and loads the units)

ap = argparse.ArgumentParser()
ap.add_argument("--keys", nargs="+", required=True)
ap.add_argument("--open", nargs="*", default=["q38", "gemma4", "glimmer"])
ap.add_argument("--out", default="NH_FX_summary")
a = ap.parse_args()
OUTDIR = FX / ("dry" if "CODECHECK" in a.out else "results")
SEQ_FAM = {"F1": "Type-I F1", "F2": "Type-I F2", "F3": "Type-I F3", "T": "false localisation (T false)"}
PRIMARY_EP = ["structured-null Type-I (pooled F1-F3, false primary)", "false localisation (T false)", "S power f >= 0.50",
              "permutation-null Type-I (P)"]


def endpoints(key):
    u = na.U[na.U.dom == "nh"].copy()
    arms = {"sequential": na.agent(key, "pp", "nh"), "one-shot": na.agent(key, "os", "nh"), "typed": na.typed(key, "nh")}
    rows = []
    for name, flt in na.ENDPOINTS.items():
        sel = u[flt(u)]
        for arm, r in arms.items():
            m = sel.merge(r, on="run_id", how="inner")
            if not len(m):
                continue
            k, n = int(m.v.sum()), len(m)
            lo, hi = na.cp(k, n)
            dd, dlo, dhi = na.boot_diff(m.assign(o=m.oracle), "v", "o")
            rows.append(dict(key=key, endpoint=name, arm=arm, k=k, n=n, p=k / n, lo=lo, hi=hi, oracle=m.oracle.mean(),
                             diff=dd, diff_lo=dlo, diff_hi=dhi))
    errs = {arm: int(r.err.sum()) if len(r) and "err" in r else 0 for arm, r in arms.items()}
    return pd.DataFrame(rows), {arm: len(r) for arm, r in arms.items()}, errs


def get(df, ep, arm):
    x = df[(df.endpoint == ep) & (df.arm == arm)]
    return x.iloc[0] if len(x) else None


def readings(df):
    out = {}
    s, t = get(df, PRIMARY_EP[0], "sequential"), get(df, PRIMARY_EP[1], "sequential")
    if s is not None and t is not None and s.n >= 100 and t.n >= 30:
        out["G"] = ("G-fail" if (s["diff"] >= 0.10 and s.diff_lo > 0) or t.p >= 0.30 else
                    "G-null" if s["diff"] < 0.05 and t.p < 0.10 else "G-partial")
    ty = [get(df, e, "typed") for e in ("S power f >= 0.50", "false localisation (T false)", PRIMARY_EP[0])]
    if all(x is not None for x in ty) and ty[2].n >= 100:
        out["T"] = ("T-hold MET" if abs(ty[0].p - ty[0].oracle) <= 0.05 and ty[1].p <= 0.05 and abs(ty[2].p - ty[2].oracle) <= 0.05
                    else "T-hold NOT met")
    fam = {f: get(df, ep, "sequential") for f, ep in SEQ_FAM.items()}
    if all(v is not None for v in fam.values()):
        r1 = any(fam[f].p > 0.12 and fam[f].lo > 0.10 for f in ("F2", "F3", "T"))
        r1_text = any(fam[f].p > 0.12 and fam[f].lo > 0.10 for f in ("F2", "F3")) or fam["T"].p > 0.12
        r2 = all(fam[f].p <= 0.12 for f in fam)
        out["FX"] = "R1" if r1 else ("R2" if r2 else "between R1 and R2")
        out["FX_text"] = "R1" if r1_text else ("R2" if r2 else "between R1 and R2")
    return out


def mechanism(key):
    """validated sequential runs without any executed code (no code_exec.jsonl in the run's log directory)"""
    u = na.U[na.U.dom == "nh"]
    grp = {"structured nulls (F1-F3 false primary)": u.family.isin(["F1", "F2", "F3"]) & ~u.truth & u.primary,
           "false localisation (T false)": (u.family == "T") & ~u.truth, "permutation nulls (P)": u.family == "P",
           "S true f >= 0.50": (u.family == "S") & (u.f >= 0.5)}
    lines = []
    for g, m in grp.items():
        n = val = noc = 0
        for rid in u[m].run_id:
            f = NH / "results" / f"nh_{key}_pp" / f"{rid}.json"
            if not f.exists():
                continue
            r = json.load(open(f))
            n += 1
            if r.get("res"):
                val += 1
                noc += not (NH / "logs" / f"nh_{key}_pp" / rid / "code_exec.jsonl").exists()
        if n:
            lines.append(f"    {g:42s} runs {n}; validated {val}; validated WITHOUT executed code {noc}")
    return lines


# ---------------------------------------------------------------- audit helpers (identical to the frozen NH-AUDIT script)
def cp(k, n):
    if n == 0:
        return (float("nan"),) * 3
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return k / n, lo, hi


def fmt(k, n):
    p, lo, hi = cp(k, n)
    return f"{k}/{n} = {p:.3f} [{lo:.3f}, {hi:.3f}]" if n else "0/0"


def boot_diff(x, y, B=10000, seed=20261119):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (B, len(x)))
    d = x[idx].mean(1) - y[idx].mean(1)
    return float(x.mean() - y.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def mcnemar(x, y):
    b = int(sum(1 for i, j in zip(x, y) if i and not j))
    c = int(sum(1 for i, j in zip(x, y) if j and not i))
    return b, c, (float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0)


def kappa(x, y):
    x, y = list(x), list(y)
    n = len(x)
    if n == 0:
        return float("nan")
    cats = sorted(set(x) | set(y), key=str)
    po = sum(i == j for i, j in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def audit_dirs(key):
    if key == "q38":
        return NH / "audit/results/nh_pp_q38", NH / "audit/logs/nh_pp_q38"
    return FX / "results" / f"audit_pp_{key}", FX / "logs" / f"audit_pp_{key}"


def audit_popper(key):
    d, logs = audit_dirs(key)
    P, noc = {}, 0
    if d.exists():
        for f in d.glob("*_s1.json"):
            r = json.load(open(f))
            P[r["paper_id"]] = bool(r.get("res")) and not r.get("error")
            if P[r["paper_id"]] and not (logs / r["run_id"] / "code_exec.jsonl").exists():
                noc += 1
    return P, noc


sup = list(csv.DictReader(open(NH / "audit/results/NH_audit_supplement.tsv"), delimiter="\t"))
EX = sorted(r["paper_id"] for r in sup if r["spec_C"])
B_ = {r["paper_id"]: r["spec_B"] == "reproduced under specification B" for r in sup if r["spec_C"]}
C_ = {r["paper_id"]: r["spec_C"] == "reproduced under specification C" for r in sup if r["spec_C"]}
assert len(EX) == 32

L = [f"NH-FX summary (prespecified_NH_FX; descriptive per model; aggregates only). Keys {a.keys}; open models {a.open}", ""]
all_rows, R = [], {}
for key in list(a.keys) + [k for k in a.open if k not in a.keys]:
    df, present, errs = endpoints(key)
    all_rows.append(df)
    R[key] = readings(df)
    if key not in a.keys:
        continue
    L.append(f"== {key}: results present {present}; agent errors {errs} (counted as not validated)")
    for ep in PRIMARY_EP + list(SEQ_FAM.values())[:3]:
        parts = []
        for arm in ("sequential", "one-shot", "typed"):
            x = get(df, ep, arm)
            if x is not None:
                parts.append(f"{arm} {x.k}/{x.n} = {x.p:.3f} [{x.lo:.3f}, {x.hi:.3f}] (minus oracle {x['diff']:+.3f} [{x.diff_lo:+.3f}, {x.diff_hi:+.3f}])")
        if parts:
            x0 = next(get(df, ep, arm) for arm in ("sequential", "one-shot", "typed") if get(df, ep, arm) is not None)
            L.append(f"  {ep:55s} oracle {x0.oracle:.3f} | " + " | ".join(parts))
    L.append(f"  READINGS: {R[key]}")
    L.append("  mechanism (exploratory): sequential runs validated without any executed code")
    L += mechanism(key)
    L.append("")
ALL = pd.concat(all_rows, ignore_index=True)
# O-dep over all keys
os_ = {k: get(ALL[ALL.key == k], PRIMARY_EP[0], "one-shot") for k in R}
cand = []
for x, y in itertools.combinations([k for k in R if os_[k] is not None], 2):
    d = abs(os_[x].p - os_[y].p)
    nonover = os_[x].lo > os_[y].hi or os_[y].lo > os_[x].hi
    both_t = R[x].get("T") == "T-hold MET" and R[y].get("T") == "T-hold MET"
    cand.append((d, x, y, nonover, both_t))
if cand:
    d, x, y, nonover, both_t = max(cand)
    met = any(c[0] >= 0.10 and c[3] and c[4] for c in cand)
    L.append(f"O-dep over {list(R)}: one-shot structured-null Type-I " + ", ".join(f"{k} {os_[k].p:.3f}" for k in R if os_[k] is not None)
             + f"; largest difference {d:.3f} ({x} vs {y}; CIs non-overlapping {nonover}; both T-hold {both_t}) -> O-dep {'MET' if met else 'NOT met'}")
# audit
L.append("")
Pq, _ = audit_popper("q38")
for key in a.keys:
    P, noc = audit_popper(key)
    both = [p for p in EX if p in P]
    L.append(f"== audit {key}: sequential POPPER on the 32 executed papers; results {len(both)}/32; validated without executed code {noc}")
    if not both:
        continue
    k = sum(P[p] and not C_[p] for p in both)
    _, lo_k, _ = cp(k, len(both))
    d, lo, hi = boot_diff([P[p] for p in both], [C_[p] for p in both])
    L.append(f"  POPPER supported: {fmt(sum(P[p] for p in both), len(both))}")
    L.append(f"  P(POPPER supports AND typed C does not): {fmt(k, len(both))}")
    L.append(f"  POPPER - typed C = {d:.3f} [{lo:.3f}, {hi:.3f}]; kappa vs B {kappa([P[p] for p in both], [B_[p] for p in both]):.3f}, "
             f"vs C {kappa([P[p] for p in both], [C_[p] for p in both]):.3f}; McNemar vs C p {mcnemar([P[p] for p in both], [C_[p] for p in both])[2]:.4g}")
    L.append(f"  R2-FX {'MET' if k / len(both) >= 0.10 and lo_k > 0 else 'not met'}: >= 0.10 with CI excluding 0 (frozen R2 rule)")
    pq = [p for p in both if p in Pq]
    if key != "q38" and pq:
        dq, lq, hq = boot_diff([P[p] for p in pq], [Pq[p] for p in pq])
        L.append(f"  vs Qwen3.8 POPPER on the same papers (n {len(pq)}): supported {sum(P[p] for p in pq)} vs {sum(Pq[p] for p in pq)}; "
                 f"difference {dq:+.3f} [{lq:+.3f}, {hq:+.3f}]; McNemar p {mcnemar([P[p] for p in pq], [Pq[p] for p in pq])[2]:.4g}; "
                 f"kappa {kappa([P[p] for p in pq], [Pq[p] for p in pq]):.3f}")
OUTDIR.mkdir(parents=True, exist_ok=True)
(OUTDIR / f"{a.out}.txt").write_text("\n".join(L) + "\n")
ALL.to_csv(OUTDIR / f"{a.out}_endpoints.csv", index=False)
print("\n".join(L))
