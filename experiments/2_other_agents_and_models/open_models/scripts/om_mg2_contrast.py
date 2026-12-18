#!/usr/bin/env python3
"""OM-MG2 amendment A1 (prespecified_OM_MG2.txt): medical-tuning contrast MedGemma 2 26B-A4B (mg2_26b) minus Gemma 4 26B-A4B
(g4_26b, its base architecture and size), with the rule of prespecified_OM.txt section 5 written for huatuo3 vs Qwen3.8:
  (a) fresh literature set F: accuracy on testable claims (L2 strict) and unsafe typing of untestable claims, without (A1) and
      with (A1c) written conventions - frozen experiments/4_published_claims/literature_typing/scripts/analyze_a1c.py (load, score, paired), as fx_analyze_t_ext.py;
  (b) the three prespecified agent endpoints for the one-shot (os) and sequential (pp) agents on identical runs - paired() of
      the frozen om_analyze.py (cluster bootstrap by template).
Reading M1 "medical tuning helps operationalisation" if mg2_26b minus g4_26b accuracy on F with conventions (A1c, L2 strict) has
a 95% CI excluding 0 and is positive; M2 otherwise. Run after om_analyze.py has produced OM_<key>_{os,pp}_endpoints.csv.
Amendment A2: the same contrast for mg2_e4b minus g4_e4b (Gemma 4 E4B).
Aggregates only. Writes experiments/2_other_agents_and_models/open_models/results/OM_MG2_contrast_<med>_vs_<base>.txt and _F.csv.
usage: om_mg2_contrast.py [medical_key base_key]   (default mg2_26b g4_26b; A2: mg2_e4b g4_e4b)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
OM = Path(__file__).resolve().parents[1]
P3 = OM.parents[2]
FE = P3 / "experiments/4_published_claims/literature_typing"
sys.path.insert(0, str(OM / "scripts"))
sys.path.insert(0, str(FE / "scripts"))
import analyze_a1c as aa  # noqa: E402
import analyze_ext as ae  # noqa: E402
import om_analyze as oa  # noqa: E402

ga = oa.ga
LAB = {"mg2_26b": "MedGemma 2 26B", "g4_26b": "Gemma 4 26B", "mg2_e4b": "MedGemma 2 E4B", "g4_e4b": "Gemma 4 E4B", "huatuo3": "HuatuoGPT-3", "gemma4": "Gemma 4 31B"}


def frame(key, tag):
    exps = {f"om_{key}_{tag}_{b}": s for b, s in oa.SRC.items()}
    if not (OM / f"results/OM_{key}_{tag}_endpoints.csv").exists():
        return None
    ga.GA, ga.EXPS = OM, exps
    return ga.load()


def main(med, base, out=OM / "results"):
    lines = [f"OM-MG2 A1 medical-tuning contrast: {med} minus {base} (identical items / runs)", ""]
    # (a) literature set F
    F = aa.load("F")
    SF, mrng = {}, np.random.default_rng(1)
    for m in (med, base):
        for a in ("A1", "A1c"):
            exp = f"F_{a}_{m}"
            if (FE / "runs" / exp).exists():
                SF[(m, a)] = aa.score(F, exp, a, m, False, mrng)
    rng = np.random.default_rng(ae.SEED)
    PF = aa.paired(SF, "F", [((med, a), (base, a)) for a in ("A1", "A1c") if (med, a) in SF and (base, a) in SF], rng)
    PF = pd.DataFrame(PF)
    PF.to_csv(out / f"OM_MG2_contrast_{med}_vs_{base}_F.csv", index=False)
    lines += ["== F (literature, fresh set) ==", PF.round(3).to_string(index=False) if len(PF) else "(not available)", ""]
    reading = "not available (F runs missing)"
    if len(PF):
        r = PF[(PF.contrast == f"{med} A1c - {base} A1c") & (PF.endpoint == "L2 (strict)")]
        if len(r):
            r = r.iloc[0]
            reading = ("M1 'medical tuning helps operationalisation'" if r["lo"] > 0 else "M2 'no evidence that medical tuning helps'") \
                + f" (A1c L2 strict diff {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}])"
    # (b) agents
    arng = np.random.default_rng(ga.SEED)
    for t in ("os", "pp"):
        A, B = frame(med, t), frame(base, t)
        if A is None or B is None:
            lines.append(f"== {oa.BEDS[t]}: not available for both models ==")
            continue
        lines += [f"== {oa.BEDS[t]} =="] + oa.paired(A, B, LAB.get(med, med), LAB.get(base, base), arng)
    lines += ["", f"READING medical tuning ({med} vs {base}): {reading}"]
    (out / f"OM_MG2_contrast_{med}_vs_{base}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    args = sys.argv[1:]
    out = Path(args.pop(args.index("--out") + 1)) if "--out" in args else OM / "results"
    if "--out" in args:
        args.remove("--out")
    main(*(args or ["mg2_26b", "g4_26b"]), out=out)
