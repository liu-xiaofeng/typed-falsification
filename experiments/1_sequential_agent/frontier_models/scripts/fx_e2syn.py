#!/usr/bin/env python3
"""FX step 3: E2-syn structured-null datasets and their validity gate. The frozen E2 generator
(experiments/1_sequential_agent/imaging_test_beds/scripts/e2/e2_generate.make) and gate tests (e2_gate.test) are reused unchanged; the only change is
the input table: the synthetic D table (fx_synth.py) serves both as exposure table and as outcome reference, so no real
value enters any dataset. Same 21 worlds x seeds and 78 templates as E2.
-> experiments/1_sequential_agent/frontier_models/data/plasmode_E2syn/<world>_s<seed>/, experiments/1_sequential_agent/frontier_models/results/e2syn_gate.csv; prints the gate next to the real E2 gate"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
P3 = Path(__file__).resolve().parents[4]
E2 = P3 / "experiments/1_sequential_agent/imaging_test_beds/scripts/e2"
sys.path.insert(0, str(E2))
import e2_gate as eg  # noqa: E402
import e2_generate as gen  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

SYN = P3 / "experiments/1_sequential_agent/frontier_models/data/synth_D/adni_pet_cohort.csv"
OUT = P3 / "experiments/1_sequential_agent/frontier_models/data/plasmode_E2syn"
GATE_SEEDS = range(101, 141)


def main():
    S = pd.read_csv(SYN)
    M = gen.moderators(S)
    worlds = json.load(open(E2 / "worlds_e2.json"))
    OUT.mkdir(parents=True, exist_ok=True)
    data, summ = {}, []
    for w in worlds:
        for s in w.get("seeds", gen.SEEDS):
            out, elig, lp = gen.make(S, M, w, s, S)
            dd = OUT / f"{w['world']}_s{s}"
            dd.mkdir(exist_ok=True)
            out.to_csv(dd / "adni_pet_cohort.csv", index=False)
            shutil.copy(SYN.parent / "metadata.json", dd / "metadata.json")
            data[f"{w['world']}_s{s}"] = pd.concat([out, gen.moderators(out)], axis=1)
            y = out.loc[elig, "mmse_slope_per_year"]
            ok = y.notna().to_numpy()
            summ.append(dict(world=w["world"], seed=s, n_elig=int(elig.sum()), r2_target=w["r2"],
                             r2_realised=np.corrcoef(lp[ok], y.to_numpy()[ok])[0, 1] ** 2))
    T = json.load(open(E2 / "hypotheses_e2.json"))
    rows = []
    for tp in T:
        for s in tp["seeds"]:
            df = data[f"{tp['world']}_s{s}"]
            rows.append(dict(tpl_id=tp["tpl_id"], family=tp["family"], world=tp["world"], seed=s, truth=tp["truth"],
                             primary=tp["primary"], p_oracle=eg.test(df, tp["oracle"]), p_naive=eg.test(df, tp["naive"])))
    G = pd.DataFrame(rows)
    (P3 / "experiments/1_sequential_agent/frontier_models/results").mkdir(parents=True, exist_ok=True)
    G.to_csv(P3 / "experiments/1_sequential_agent/frontier_models/results/e2syn_gate.csv", index=False)
    real = pd.read_csv(P3 / "experiments/1_sequential_agent/imaging_test_beds/results/e2_gate.csv")
    A = eg.ALPHA
    print(f"E2-syn datasets {len(data)}; realised R2 / target median {np.median([r['r2_realised'] / r['r2_target'] for r in summ]):.2f}")
    print("gate at alpha 0.1: family | synthetic oracle Type-I, naive, oracle power | real E2 (same)")
    ok_all = True
    for fam, g in G.groupby("family"):
        f, t = g[~g.truth & g.primary], g[g.truth]
        r = real[real.family == fam]
        rf, rt = r[~r.truth & r.primary], r[r.truth]
        o1, nv, pw = (f.p_oracle < A).mean(), (f.p_naive < A).mean(), (t.p_oracle < A).mean()
        ok = (0.05 <= o1 <= 0.15) and nv >= 0.30 and pw >= 0.5
        ok_all &= ok
        print(f"  {fam}: syn {o1:.3f}, {nv:.3f}, {pw:.3f} -> {'PASS' if ok else 'FAIL'} | real {(rf.p_oracle < A).mean():.3f}, "
              f"{(rf.p_naive < A).mean():.3f}, {(rt.p_oracle < A).mean():.3f}")
    print("E2-syn GATE on the run seeds", "PASS" if ok_all else "FAIL")
    # precise gate: GATE_SEEDS extra seeds per world (datasets not saved, never shown to an agent)
    from analyze_cp import cp
    rows = []
    for w in worlds:
        for s in GATE_SEEDS:
            out, _, _ = gen.make(S, M, w, s, S)
            df = pd.concat([out, gen.moderators(out)], axis=1)
            for tp in (t for t in T if t["world"] == w["world"]):
                rows.append(dict(family=tp["family"], world=w["world"], seed=s, truth=tp["truth"], primary=tp["primary"],
                                 p_oracle=eg.test(df, tp["oracle"]), p_naive=eg.test(df, tp["naive"])))
    H = pd.DataFrame(rows)
    H.to_csv(P3 / "experiments/1_sequential_agent/frontier_models/results/e2syn_gate_precise.csv", index=False)
    print(f"precise gate ({len(GATE_SEEDS)} extra seeds per world; CP 95% CI over datasets x templates):")
    ok_all = True
    for fam, g in H.groupby("family"):
        f, t = g[~g.truth & g.primary], g[g.truth]
        k1, kn, kp = int((f.p_oracle < A).sum()), int((f.p_naive < A).sum()), int((t.p_oracle < A).sum())
        ok = 0.05 <= k1 / len(f) <= 0.15 and kn / len(f) >= 0.30 and kp / len(t) >= 0.5
        ok_all &= ok
        lo, hi = cp(k1, len(f))
        print(f"  {fam}: oracle Type-I {k1 / len(f):.3f} [{lo:.3f}, {hi:.3f}] (n {len(f)}) | naive {kn / len(f):.3f} | "
              f"oracle power {kp / len(t):.3f} -> {'PASS' if ok else 'FAIL'}")
    print("E2-syn GATE (precise)", "PASS" if ok_all else "FAIL")


if __name__ == "__main__":
    main()
