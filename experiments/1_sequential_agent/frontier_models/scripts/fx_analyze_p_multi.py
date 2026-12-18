#!/usr/bin/env python3
"""FX-P analysis for several frontier models (prespecified_FX.txt sections 5, 7, 8; amendments A2, A5).
Presentation wrapper only: endpoint definitions, loading, Clopper-Pearson CI, cluster bootstrap and the R1 rule are
imported unchanged from the frozen fx_analyze_p.py (which hard-codes the gemini/q38 pair; its output for that pair is
FX_P_summary_gemini_q38.txt). Here every frontier model is compared with q38 on identical run_ids; a fresh bootstrap
generator (seed 20261117) is used per (model, endpoint) so numbers do not depend on the model list order.
Bridge (q38 synthetic vs q38 real) is model-independent; reading R1/R2 is evaluated per model with the frozen rule.
Run-level aggregates only. A13: an arm written 'a+b' pools two result directories (main: claude+claude_fx2, gpt+gpt_fx2); the
supplement runs the components separately. --out <suffix> names the output (default FX_P_multi).
usage: fx_analyze_p_multi.py [--out SUFFIX] gemini claude+claude_fx2 gpt+gpt_fx2 -> results/<SUFFIX>.txt / .csv"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fx_analyze_p as fa  # noqa: E402

FX = fa.FX
LABEL = {"gemini": "Gemini 4", "q38": "Qwen3.8 27B",
         "claude+claude_fx2": "Claude 5.5", "gpt+gpt_fx2": "GPT 6",            # main (A13)
         "claude": "Claude 5.5 (arm 1)", "claude_fx2": "Claude 5.5 (arm 2)",                    # supplement (A13)
         "gpt": "GPT 6 (arm 1)", "gpt_fx2": "GPT 6 (arm 2)"}


def load_arm(m, task, des):
    """A13: an arm 'a+b' pools the result directories fx_a_<task> and fx_b_<task> (disjoint run_ids by construction,
    fx_split_remaining.py); a duplicated run_id is an error."""
    parts = [fa.load(FX / "results" / f"fx_{x}_{task}", des) for x in m.split("+")]
    df = pd.concat([x for x in parts if len(x)], ignore_index=True) if any(len(x) for x in parts) else parts[0]
    if len(df) and df.run_id.duplicated().any():
        raise SystemExit(f"duplicated run_ids in arm {m} / {task}")
    return df


def main():
    args = sys.argv[1:]
    out_name = "FX_P_multi"
    if "--out" in args:
        i = args.index("--out")
        out_name = args[i + 1]
        args = args[:i] + args[i + 2:]
    models = args or ["gemini", "claude+claude_fx2", "gpt+gpt_fx2"]
    design = pd.read_json(FX / "results/fx_design.jsonl", lines=True)
    D = {}
    for m in [*models, "q38"]:
        for task in ("e2syn", "e3syn", "nullsyn"):
            des = design[design.exp == f"fx_q38_{task}"]   # identical run_ids across models (fx_clone_jobs.py)
            D[(m, task)] = load_arm(m, task, des)
    for task in ("e2syn", "e3syn", "nullsyn"):
        rows = []
        for _, d in design[design.exp == f"fx_q38_{task}"].iterrows():
            p = Path(d.real_comparator)
            if p.exists():
                r = json.load(open(p))
                rows.append({"run_id": d.run_id, "tpl_id": r.get("tpl_id", r.get("hyp_id")),
                             "family": r.get("family", "null"), "res": bool(r["res"]), "error": bool(r.get("error"))})
        D[("q38real", task)] = pd.DataFrame(rows)
    n_plan = design[design.exp.str.startswith("fx_q38_")].groupby("exp").size().to_dict()
    out, lines = [], ["FX-P, all frontier models vs Qwen3.8 on the same synthetic runs (share validated: Type-I for false "
                      "claims, power for S). CI: Clopper-Pearson; differences: cluster bootstrap by template, B 2000.", ""]
    for m in [*models, "q38"]:
        done = {t: len(D[(m, t)]) for t in ("e2syn", "e3syn", "nullsyn")}
        err = sum(int(D[(m, t)].error.sum()) if len(D[(m, t)]) else 0 for t in ("e2syn", "e3syn", "nullsyn"))
        lines.append(f"{LABEL.get(m, m):24s} completed {done} of {{e2syn {n_plan['fx_q38_e2syn']}, e3syn "
                     f"{n_plan['fx_q38_e3syn']}, nullsyn {n_plan['fx_q38_nullsyn']}}}; runs ending with an error {err}")
    lines.append("")
    bridge = {}
    for name, task, fam in fa.ENDPOINTS:
        x, y = fa.part(D[("q38", task)], task, fam), fa.part(D[("q38real", task)], task, fam)
        d, lo, hi, n = fa.boot_diff(x, y, np.random.default_rng(fa.SEED))
        bridge[name] = bool(abs(d) <= 0.15) if n else None
        for m in [*models, "q38", "q38real"]:
            x = fa.part(D[(m, task)], task, fam)
            k, n_ = (int(x.res.sum()), len(x)) if len(x) else (0, 0)
            lo_, hi_ = fa.cp(k, n_) if n_ else (np.nan, np.nan)
            row = dict(endpoint=name, model=m, k=k, n=n_, rate=k / n_ if n_ else np.nan, cp_lo=lo_, cp_hi=hi_,
                       bridge_ok=bridge[name])
            if m in models:
                q = fa.part(D[("q38", task)], task, fam)
                dd, dlo, dhi, nn = fa.boot_diff(x, q, np.random.default_rng(fa.SEED))
                row.update(diff_vs_q38=dd, diff_lo=dlo, diff_hi=dhi, n_paired=nn)
            out.append(row)
    T = pd.DataFrame(out)
    T.to_csv(FX / f"results/{out_name}.csv", index=False)
    cols = [*models, "q38", "q38real"]
    lines.append(f"{'endpoint':22s}" + "".join(f"{LABEL.get(c, 'Qwen3.8 REAL data'):>27s}" for c in cols) + "   bridge")
    for name, _, _ in fa.ENDPOINTS:
        cells = []
        for c in cols:
            r = T[(T.endpoint == name) & (T.model == c)].iloc[0]
            cells.append(f"{r.k}/{r.n}={r.rate:.2f} [{r.cp_lo:.2f},{r.cp_hi:.2f}]" if r.n else "n/a")
        lines.append(f"{name:22s}" + "".join(f"{c:>27s}" for c in cells) + f"   {'OK' if bridge[name] else 'FAIL' if bridge[name] is False else 'n/a'}")
    lines += ["", "paired difference model - q38 (synthetic, identical run_ids):"]
    for name, _, _ in fa.ENDPOINTS:
        parts = []
        for m in models:
            r = T[(T.endpoint == name) & (T.model == m)].iloc[0]
            parts.append(f"{m} {r.diff_vs_q38:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}] (n {int(r.n_paired)})"
                         if r.n_paired else f"{m} n/a")
        lines.append(f"  {name:22s} " + "; ".join(parts))
    lines.append("")
    for m in models:
        get = lambda nm: T[(T.endpoint == nm) & (T.model == m)].iloc[0]  # noqa: E731
        hits = [nm for nm in ("F2 Type-I", "F3 Type-I", "T false localisation")
                if get(nm).n and get(nm).rate > 0.12 and get(nm).cp_lo > 0.10 and bridge.get(nm) is not False]
        n_done = sum(len(D[(m, t)]) for t in ("e2syn", "e3syn", "nullsyn"))
        tag = "" if n_done == sum(n_plan.values()) else f"  [PARTIAL: {n_done}/{sum(n_plan.values())} runs]"
        tag += "" if "gpt6" in m else ""
        lines.append(f"READING ({LABEL.get(m, m)}): " + (f"R1 - the Fig 1 failure generalises (bridged endpoints {hits})"
                                                      if hits else "R2 - <= 0.12 / not distinguishable on bridged endpoints") + tag)
    lines.append("bridge per endpoint: " + json.dumps(bridge))
    (FX / f"results/{out_name}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
