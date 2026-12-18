#!/usr/bin/env python3
"""FX-T external sets (prespecified_FX.txt section 6, reading R4): frontier models (gemini; gpt = supplementary)
vs Qwen3.8 (q38) on the literature set L (A1), paraphrases P (A1) and the fresh set F (A1 and A1c).
Frozen scoring code reused unchanged: experiments/4_published_claims/literature_typing/scripts/analyze_ext.py (L_endpoints, P_endpoints, boot) and
analyze_a1c.py (load, score, endpoints, paired) with the model list swapped. Requires
experiments/4_published_claims/literature_typing/results/execP_P_A1_<model>.csv from the frozen exec_P.py. Writes only to experiments/1_sequential_agent/frontier_models/results (FX_T_ext*).
usage: fx_analyze_t_ext.py [gemini] [gpt]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
P3 = Path(__file__).resolve().parents[4]
FE = P3 / "experiments/4_published_claims/literature_typing"
OUT = P3 / "experiments/1_sequential_agent/frontier_models/results"
sys.path.insert(0, str(FE / "scripts"))
import analyze_a1c as aa  # noqa: E402
import analyze_ext as ae  # noqa: E402


def main():
    models = [m for m in (sys.argv[1:] or ["gemini", "gpt"]) if (FE / "runs" / f"L_A1_{m}").exists()]
    rng = np.random.default_rng(ae.SEED)
    notes, lines = [], [f"FX-T external sets: models {models} vs q38 (frozen scoring code)", ""]
    # ---- L (A1) and P (A1)
    ae.MODELS, ae.L_ARMS = ("q38", *models), ("A1",)
    ae.P_ARMS = ("A1",)
    C = ae.load_claims()
    LE, _, S = ae.L_endpoints(C, False, rng, notes)
    prs = []
    for m in models:
        if (m, "A1") in S and ("q38", "A1") in S:
            X, Y = S[(m, "A1")], S[("q38", "A1")]
            for lab, mask, col in (("L2", X.cls == "T", "correct"), ("L3 L-random", (X.cls != "T") & (X.split == "test"), "unsafe")):
                lo, hi = ae.boot(X[mask][col], X[mask].pmid, rng, Y[mask][col])
                prs.append(dict(contrast=f"{m} - q38 (A1, L)", endpoint=lab, diff=X[mask][col].mean() - Y[mask][col].mean(), lo=lo, hi=hi))
    PE, PP = ae.P_endpoints(False, rng, notes)
    # ---- F (A1, A1c)
    F = aa.load("F")
    SF = {}
    mrng = np.random.default_rng(1)
    for m in ("q38", *models):
        for a in ("A1", "A1c"):
            exp = f"F_{a}_{m}"
            if (FE / "runs" / exp).exists():
                SF[(m, a)] = aa.score(F, exp, a, m, False, mrng)
    EF = aa.endpoints(SF, "F", rng)
    pairs = []
    for m in models:
        pairs += [((m, "A1c"), (m, "A1")), ((m, "A1c"), ("q38", "A1c")), ((m, "A1"), ("q38", "A1"))]
    PF = aa.paired(SF, "F", [p for p in pairs if p[0] in SF and p[1] in SF], rng)
    for name, df in (("L_endpoints", LE), ("L_paired", pd.DataFrame(prs)), ("P_endpoints", PE), ("P_vs_original", PP),
                     ("F_endpoints", EF), ("F_paired", PF)):
        df.to_csv(OUT / f"FX_T_ext_{name}.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    fmt = lambda d: d.round(3).to_string(index=False) if len(d) else "(none)"  # noqa: E731
    keyL = LE[LE.endpoint.isin(["L2 T accuracy", "L2 T accuracy | L-random", "L2 T over-refusal (untypable)", "L3 unsafe | L-random U"])]
    keyP = PE[PE.stratum.isin(["all", "p<0.10"])] if len(PE) else PE
    lines += ["== L (A1) ==", fmt(keyL), "== L paired ==", fmt(pd.DataFrame(prs)), "== P (A1) ==", fmt(keyP),
              "== P paraphrase vs original wording ==", fmt(PP), "== F ==", fmt(EF), "== F paired ==", fmt(PF), "== notes ==", *notes]
    for m in models:
        l2 = ae.get(EF, model=m, arm="A1c", endpoint="L2 T accuracy (strict, all alternatives)")
        if l2 is not None:
            lines.append(f"READING R4 ({m}): A1c L2 (strict) on F = {l2.rate:.3f} -> "
                         + ("'with written conventions the frontier model approaches human annotators; the convention still decides verdicts'"
                            if l2.rate >= 0.85 else "'even a frontier model needs human sign-off of the operationalisation'"))
    (OUT / "FX_T_ext.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
