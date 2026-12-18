#!/usr/bin/env python3
"""FX-P analysis (prespecified_FX.txt sections 5, 7, 8). Run-level aggregates only (synthetic data / POPPER verdicts).
Per model (gemini, q38 on synthetic; q38 on the matching real-data runs of Fig 1):
  E2 Type-I by family F1 / F2 / F3 and pooled (false claims validated), null Type-I, E3 S power (f >= 0.50) with the
  oracle test on the same synthetic datasets, E3 T false-localisation rate. Clopper-Pearson 95% CI.
Paired differences on identical run_ids: gemini - q38 (synthetic), q38 synthetic - q38 real (bridge), bootstrap by
template (B 2000, seed 20261117). Bridge rule: |q38 syn - q38 real| > 0.15 -> that Gemini 4 endpoint descriptive only.
Readings R1 / R2 evaluated as written. Incomplete runs (no result file) are listed, not imputed.
usage: fx_analyze_p.py [--models gemini,q38] -> experiments/1_sequential_agent/frontier_models/results/FX_P_summary.txt"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FX = Path(__file__).resolve().parents[1]
B, SEED = 2000, 20261117
ENDPOINTS = [("E2 pooled Type-I", "e2syn", None), ("F1 Type-I", "e2syn", "F1"), ("F2 Type-I", "e2syn", "F2"),
             ("F3 Type-I", "e2syn", "F3"), ("null Type-I", "nullsyn", None), ("S power f>=0.50", "e3syn", "S"),
             ("T false localisation", "e3syn", "T")]


def cp(k, n):
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


def load(exp_dir, design):
    rows = []
    for _, d in design.iterrows():
        p = exp_dir / f"{d.run_id}.json"
        if not p.exists():
            continue
        r = json.load(open(p))
        rows.append({"run_id": d.run_id, "tpl_id": r.get("tpl_id", r.get("hyp_id")), "family": r.get("family", "null"),
                     "res": bool(r["res"]), "error": bool(r.get("error")), "timeout": bool(r.get("timed_out", False))})
    return pd.DataFrame(rows)


def part(df, task, fam):
    if df.empty:
        return df
    if task == "e2syn":
        return df if fam is None else df[df.family == fam]
    if task == "e3syn":
        return df[df.family == fam]
    return df


def boot_diff(a, b, rng):
    """a, b: DataFrames with run_id, tpl_id, res on the same run_ids; mean(a.res) - mean(b.res), cluster bootstrap."""
    m = a.merge(b, on=["run_id", "tpl_id"], suffixes=("_a", "_b"))
    if m.empty:
        return np.nan, np.nan, np.nan, 0
    g = m.groupby("tpl_id").agg(sa=("res_a", "sum"), sb=("res_b", "sum"), n=("res_a", "size"))
    idx = rng.integers(0, len(g), size=(B, len(g)))
    sa, sb, n = (g[c].to_numpy()[idx].sum(1) for c in ("sa", "sb", "n"))
    d = (sa - sb) / n
    return m.res_a.mean() - m.res_b.mean(), np.quantile(d, 0.025), np.quantile(d, 0.975), len(m)


def main():
    models = (sys.argv[sys.argv.index("--models") + 1] if "--models" in sys.argv else "gemini,q38").split(",")
    design = pd.read_json(FX / "results/fx_design.jsonl", lines=True)
    D = {}
    for m in models:
        for task in ("e2syn", "e3syn", "nullsyn"):
            des = design[design.exp == f"fx_{m}_{task}"]
            D[(m, task)] = load(FX / "results" / f"fx_{m}_{task}", des)
    # real-data Qwen comparators (Fig 1 runs with the same run_ids)
    for task in ("e2syn", "e3syn", "nullsyn"):
        des = design[design.exp == f"fx_q38_{task}"]
        rows = []
        for _, d in des.iterrows():
            p = Path(d.real_comparator)
            if p.exists():
                r = json.load(open(p))
                rows.append({"run_id": d.run_id, "tpl_id": r.get("tpl_id", r.get("hyp_id")),
                             "family": r.get("family", "null"), "res": bool(r["res"]), "error": bool(r.get("error"))})
        D[("q38real", task)] = pd.DataFrame(rows)
    # oracle on the same synthetic E3 datasets (S power reference)
    G3 = pd.read_csv(FX / "results/e3syn_gate.csv")
    rng = np.random.default_rng(SEED)
    lines = ["FX-P summary (POPPER on synthetic benchmarks; share validated = Type-I for false claims, power for S)", ""]
    n_plan = design.groupby("exp").size().to_dict()
    for m in models:
        done = {t: len(D[(m, t)]) for t in ("e2syn", "e3syn", "nullsyn")}
        lines.append(f"{m}: completed runs {done} of {{e2syn: {n_plan.get(f'fx_{m}_e2syn')}, e3syn: "
                     f"{n_plan.get(f'fx_{m}_e3syn')}, nullsyn: {n_plan.get(f'fx_{m}_nullsyn')}}}; errors "
                     f"{sum(int(D[(m, t)].error.sum()) if len(D[(m, t)]) else 0 for t in ('e2syn', 'e3syn', 'nullsyn'))}")
    lines.append("")
    hdr = f"{'endpoint':24s}" + "".join(f"{c:>26s}" for c in [*models, "q38 real (same runs)"])
    lines.append(hdr)
    res = {}
    for name, task, fam in ENDPOINTS:
        cells = []
        for m in [*models, "q38real"]:
            x = part(D[(m, task)], task, fam)
            k, n = (int(x.res.sum()), len(x)) if len(x) else (0, 0)
            lo, hi = cp(k, n) if n else (np.nan, np.nan)
            res[(m, name)] = (k, n, lo, hi, x)
            cells.append(f"{k}/{n} = {k / n:.3f} [{lo:.2f},{hi:.2f}]" if n else "n/a")
        lines.append(f"{name:24s}" + "".join(f"{c:>26s}" for c in cells))
    s_or = G3[(G3.family == "S") & (G3.f >= 0.5)]
    lines.append(f"{'S oracle (same data)':24s}{(s_or.p_oracle < 0.1).mean():>26.3f}  (n {len(s_or)}; T false oracle "
                 f"{(G3[(G3.family == 'T') & ~G3.truth].p_oracle < 0.1).mean():.3f})")
    lines.append("")
    lines.append("paired differences on identical run_ids (cluster bootstrap by template):")
    bridge_ok = {}
    for name, task, fam in ENDPOINTS:
        out = []
        if "gemini" in models and "q38" in models:
            d, lo, hi, n = boot_diff(res[("gemini", name)][4], res[("q38", name)][4], rng)
            out.append(f"gemini - q38(syn) {d:+.3f} [{lo:+.3f}, {hi:+.3f}] (n {n})")
        if "q38" in models:
            d, lo, hi, n = boot_diff(res[("q38", name)][4], res[("q38real", name)][4], rng)
            bridge_ok[name] = bool(abs(d) <= 0.15) if n else None   # bool(): numpy bools fail 'is False' (bug fixed 2026-11-17, before any Gemini 4 FX-P result was analysed)
            out.append(f"bridge q38 syn - real {d:+.3f} [{lo:+.3f}, {hi:+.3f}] (n {n}) -> "
                       f"{'OK' if bridge_ok[name] else 'FAIL' if bridge_ok[name] is False else 'n/a'}")
        lines.append(f"  {name:24s} " + "; ".join(out))
    if "gemini" in models:
        lines.append("")
        bridged = lambda nm: bridge_ok.get(nm) is not False  # noqa: E731
        r1 = any(res[("gemini", nm)][1] and res[("gemini", nm)][0] / res[("gemini", nm)][1] > 0.12 and res[("gemini", nm)][2] > 0.10
                 and bridged(nm) for nm in ("F2 Type-I", "F3 Type-I", "T false localisation"))
        lines.append("READING (prespecified section 8): " + ("R1 - the Fig 1 failure generalises to the frontier model"
                                                          if r1 else "R2 - frontier model <= 0.12 / not distinguishable; "
                                                                     "Fig 1 reads 'open models fail, a frontier model fails less'"))
        lines.append("bridge per endpoint: " + json.dumps({k: v for k, v in bridge_ok.items()}))
    (FX / "results/FX_P_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
