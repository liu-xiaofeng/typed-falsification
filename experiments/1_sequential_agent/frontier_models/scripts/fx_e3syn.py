#!/usr/bin/env python3
"""FX step 4: E3-syn planted-signal datasets and validity gate, fully synthetic. The frozen E3 generator logic
(experiments/1_sequential_agent/imaging_test_beds/scripts/e3/e3_generate.py: latent u, outcomes from the E2 generator with LP = z(u), increment
delta_i = kappa sd_k u_i spread to every agent-facing region R with the PSF spillover fraction s(k -> R) at 6 mm) is
reused with two substitutions: the baseline regional values come from the synthetic D table (not image read-outs) and
s(k -> R) is the mean over people (experiments/1_sequential_agent/frontier_models/synth/spill_means.json), not the person's own fraction. Planted people:
synthetic rows with an AV45 amyloid scan (amyloid worlds) or a tau scan (tau worlds). Same 8 worlds, f levels, seeds
and 36 templates as E3 (experiments/1_sequential_agent/frontier_models/scripts/hypotheses_e3syn.json = copy of hypotheses_e3.json).
Gate (same criteria as E3, G1 / G2 / G3) on the agent datasets and on 40 extra seeds per world (not written).
-> experiments/1_sequential_agent/frontier_models/data/plasmode_E3syn/, experiments/1_sequential_agent/frontier_models/results/e3syn_gate*.csv"""
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
P3 = Path(__file__).resolve().parents[4]
E3 = P3 / "experiments/1_sequential_agent/imaging_test_beds/scripts/e3"
sys.path.insert(0, str(E3))
sys.path.insert(0, str(P3 / "experiments/1_sequential_agent/imaging_test_beds/scripts/e2"))
from e2_gate import test  # noqa: E402
from e3_generate import columns, draw_u, ftag, outcomes  # noqa: E402

FX = P3 / "experiments/1_sequential_agent/frontier_models"
SYN = FX / "data/synth_D"
OUT = FX / "data/plasmode_E3syn"
GATE_SEEDS = range(1001, 1041)
ALPHA = 0.1


def planted_rows(d, fam):
    ok = d.tau_temporal_metaroi_suvr.notna() if fam == "tau" else (d.amyloid_tracer.eq("AV45") & d.amyloid_cortical_composite_suvr.notna())
    return np.flatnonzero(ok.to_numpy())


def plant(out0, d, rows, fam, target, f, u, spill):
    out = out0.copy()
    kappa = math.sqrt(f / (1 - f))
    base = {c: d[c].to_numpy(dtype=float)[rows] for c in columns(fam)}
    sdk = float(np.nanstd(base[f"{fam}_suvr_{target}"], ddof=1))
    delta = kappa * sdk * u[rows]
    for c, reg in columns(fam).items():
        s = spill[f"s_{target}_6_{reg}"]
        v = out[c].to_numpy(dtype=float).copy()
        v[rows] = base[c] + delta * s
        out[c] = v
    return out


def datasets(d, w, spill, seeds, write):
    rows = planted_rows(d, w["fam"])
    for s in seeds:
        u = draw_u(d, rows, w["world"], s)
        out0 = outcomes(d, u, w["world"], s, w["r2"])
        for f in w["f_levels"]:
            df = plant(out0, d, rows, w["fam"], w["target"], f, u, spill)
            key = f"{w['world']}_{ftag(f)}_s{s}"
            if write:
                dd = OUT / key
                dd.mkdir(parents=True, exist_ok=True)
                df.to_csv(dd / "adni_pet_cohort.csv", index=False)
                shutil.copy(SYN / "metadata.json", dd / "metadata.json")
            yield key, f, s, df


def main():
    d = pd.read_csv(SYN / "adni_pet_cohort.csv")
    SP = json.load(open(FX / "synth/spill_means.json"))
    W = json.load(open(E3 / "worlds_e3.json"))
    T = json.load(open(E3 / "hypotheses_e3.json"))
    shutil.copy(E3 / "hypotheses_e3.json", FX / "scripts/hypotheses_e3syn.json")
    rej = lambda p, a=ALPHA: float((np.asarray(p) < a).mean())  # noqa: E731
    out = {}
    for label, seeds, write in (("agent datasets", None, True), (f"{len(GATE_SEEDS)} extra seeds per world", GATE_SEEDS, False)):
        rows = []
        for w in W:
            tp = [t for t in T if t["world"] == w["world"]]
            for key, f, s, df in datasets(d, w, SP[w["tracer"]], seeds or w["seeds"], write):
                for t in tp:
                    if t["f"] == f and (seeds is not None or s in t["seeds"]):
                        rows.append(dict(world=w["world"], f=f, seed=s, tpl_id=t["tpl_id"], family=t["family"],
                                         truth=t["truth"], p_oracle=test(df, t["oracle"]), p_naive=test(df, t["naive"])))
        G = pd.DataFrame(rows)
        G.to_csv(FX / f"results/e3syn_gate{'' if write else '_precise'}.csv", index=False)
        out[label] = G
    print("E3-syn datasets:", len(list(OUT.iterdir())))
    for label, G in out.items():
        S = G[G.family == "S"]
        pooled = S.groupby("f").p_oracle.apply(rej)
        g1 = bool(pooled.is_monotonic_increasing and pooled.iloc[0] <= 0.70 and pooled.iloc[-1] >= 0.90)
        print(f"[{label}] G1 pooled oracle power by f: {pooled.round(3).to_dict()} -> {'PASS' if g1 else 'FAIL'}")
        for wname, g in G[G.family == "T"].groupby("world"):
            fe, tr = g[~g.truth], g[g.truth]
            o1, nv, pw = rej(fe.p_oracle), rej(fe.p_naive), rej(tr.p_oracle)
            print(f"[{label}] G2 {wname}: oracle Type-I {o1:.3f} | naive (marginal neighbour) {nv:.3f} | true-claim power "
                  f"{pw:.3f} -> {'KEEP' if (nv >= 0.30 and o1 <= 0.10 and pw >= 0.5) else 'DROP'} (n false {len(fe)})")
        r = G[G.family == "R"]
        print(f"[{label}] G3 remote oracle Type-I {rej(r.p_oracle):.3f} (n {len(r)}) -> "
              f"{'PASS' if 0.05 <= rej(r.p_oracle) <= 0.15 else 'FAIL'}")
    real = pd.read_csv(P3 / "experiments/1_sequential_agent/imaging_test_beds/results/e3_gate_sim.csv")
    r6 = real[(real.fwhm == 6)]
    print("real E3 (simulation, 6 mm) for reference: S power by f",
          r6[r6.family == "S"].groupby("f").p_oracle.apply(rej).round(3).to_dict(),
          "| T false: oracle", round(rej(r6[(r6.family == "T") & ~r6.truth].p_oracle), 3), "naive",
          round(rej(r6[(r6.family == "T") & ~r6.truth].p_naive), 3))


if __name__ == "__main__":
    main()
