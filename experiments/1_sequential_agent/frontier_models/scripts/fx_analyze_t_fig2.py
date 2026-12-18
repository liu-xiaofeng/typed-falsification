#!/usr/bin/env python3
"""FX-T, Fig 2 benchmark (prespecified_FX.txt section 6, reading R3): Gemini 4 typed (arm A1) vs Qwen3.8 typed
(A1_q38) and the oracle test, on the same 1,022 units. Endpoint definitions are the frozen ones of
typed_falsification/scripts/analyze_fig2.py (strata(), cp(), boot_diff() imported unchanged). Gemini 4 has no POPPER arm on these
real datasets (DUA), so the comparison is typed-vs-oracle and Gemini 4-vs-Qwen (paired by unit, bootstrap clustered by
typing input). Inputs: typed_falsification/results/exec_A1_gemini.csv and typing_A1_gemini.csv, produced by the frozen
score_typing.py / execute_runs.py from runs/A1_gemini (= runs/fx_gemini_A1). -> experiments/1_sequential_agent/frontier_models/results/FX_T_fig2.txt"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
P3 = Path(__file__).resolve().parents[4]
FT = P3 / "typed_falsification"
sys.path.insert(0, str(FT / "scripts"))
import analyze_fig2 as af  # noqa: E402


def table(m):
    U = pd.DataFrame([json.loads(l) for l in open(FT / "units/units.jsonl")]).drop(columns=["popper", "gold", "gold_keys"])
    U["input"] = U.claim + "||" + U.dict_id
    gate = pd.read_csv(FT / "results/compiler_gate.csv")[["unit_id", "p_gold"]]
    e = pd.read_csv(FT / f"results/exec_A1_{m}.csv").merge(U[["unit_id", "input", "run_id"]], on="unit_id")
    e = e.merge(pd.read_csv(FT / f"results/typing_A1_{m}.csv")[["unit_id", "verdict", "error"]], on="unit_id")
    e = e.merge(gate, on="unit_id")
    e["gold"] = e.p_gold < af.ALPHA
    e["truth"] = e.truth.astype(bool)
    e["primary"] = e.primary.fillna(True).astype(bool)
    e["correct"] = e.verdict.isin(["exact", "adjust_superset", "untypable_correct"])
    return e


def main():
    mname = sys.argv[1] if len(sys.argv) > 1 else "gemini"
    A, Q = table(mname), table("q38")
    rng = np.random.default_rng(af.SEED)
    lines = [f"FX-T Fig 2 benchmark: typed decisions (p < 0.10), {mname} vs Qwen3.8 (both arm A1) and the oracle test", "",
             f"typing correct (unit level): {mname} {A.correct.mean():.3f} ({int(A.correct.sum())}/{len(A)}; inputs "
             f"{A[A.correct].input.nunique()}/{A.input.nunique()}), q38 {Q.correct.mean():.3f}; not typed: {mname} "
             f"{int((A.status != 'ok').sum())}, q38 {int((Q.status != 'ok').sum())}; {mname} errors by field "
             f"{A.error.value_counts().to_dict()}", ""]
    M = A.merge(Q[["unit_id", "reject"]], on="unit_id", suffixes=("", "_q38"))
    for ep, st, mask in af.strata(M):
        g = M[mask]
        if not len(g):
            continue
        k, n = int(g.reject.sum()), len(g)
        lo, hi = af.cp(k, n)
        dlo, dhi = af.boot_diff(g.reject, g.reject_q38, g.input, rng)
        lines.append(f"{ep:34s} {st:22s} {mname} {k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}] | q38 {g.reject_q38.mean():.3f} | "
                     f"oracle {g.gold.mean():.3f} | {mname} - q38 {g.reject.mean() - g.reject_q38.mean():+.3f} [{dlo:+.3f}, {dhi:+.3f}]")
    a3 = A[A.bench == "E3"].set_index(["tpl_id", "seed"])
    b3 = A[A.bench == "E3b"]
    same = (a3.loc[list(zip(b3.src_tpl, b3.seed))].reject.to_numpy() == b3.reject.to_numpy())
    lo, hi = af.cp(int(same.sum()), len(same))
    lines.append(f"{'P3 E3 vs E3b same verdict':34s} {'typed':22s} {mname} {int(same.sum())}/{len(same)} = {same.mean():.3f} [{lo:.3f}, {hi:.3f}]")
    get = lambda ep, st: M[[m for e_, s_, m in af.strata(M) if e_ == ep and s_ == st][0]]  # noqa: E731
    p1a, p2a, p2b = get("P1a S power", "E3 f >= 0.50"), get("P2a T Type-I (false: j stronger)", "E3 + E3b"), get("P2b E2 Type-I", "false primary, pooled")
    r3 = (abs(p1a.reject.mean() - p1a.gold.mean()) <= 0.05 and p2a.reject.mean() <= 0.05 and abs(p2b.reject.mean() - p2b.gold.mean()) <= 0.05)
    lines += ["", "READING R3 (typed model equals the oracle as q38 did: |P1a - oracle| <= 0.05, P2a <= 0.05, |P2b - oracle| <= 0.05): "
              + ("MET - Fig 2 generalises to the frontier model" if r3 else "NOT MET - see endpoints")]
    (P3 / f"experiments/1_sequential_agent/frontier_models/results/FX_T_fig2{'' if mname == 'gemini' else '_' + mname}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
