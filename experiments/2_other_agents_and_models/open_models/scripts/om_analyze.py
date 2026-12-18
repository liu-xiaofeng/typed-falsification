#!/usr/bin/env python3
"""OM analysis (prespecified_OM.txt). Aggregates only; reuses the frozen analysis code of the paper unchanged:
  agents  experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_analyze.py (endpoint definitions, Clopper-Pearson, cluster bootstrap, rule G1/G2/G3), pointed at
          experiments/2_other_agents_and_models/open_models/results/om_<key>_{os,pp}_e{1,2,3}; its 'popper' column is the Qwen3.8 sequential agent on the same run_ids
          (the Fig 1 reference); -> OM_<key>_{os,pp}_summary.txt / _endpoints.csv
  typed   experiments/1_sequential_agent/frontier_models/scripts/fx_analyze_t_fig2.py (rule R3) and fx_analyze_t_ext.py (literature sets; output redirected to experiments/2_other_agents_and_models/open_models/results)
  paired  same-model contrast one-shot minus sequential on the three prespecified endpoints; and, for huatuo3, the medical-tuning
          contrast against Qwen3.8 (its base model) for the one-shot agent (vs experiments/2_other_agents_and_models/one_shot_agent) and the sequential agent (vs Fig 1)
usage: om_analyze.py <key> [<key> ...]"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
OM = Path(__file__).resolve().parents[1]
P3 = OM.parents[2]
sys.path.insert(0, str(P3 / "experiments/2_other_agents_and_models/one_shot_agent/scripts"))
sys.path.insert(0, str(P3 / "experiments/1_sequential_agent/frontier_models/scripts"))
import ga_analyze as ga  # noqa: E402

SRC = {"e1": "adni_rc1_q38", "e2": "e2_q38", "e3": "e3_q38"}
BEDS = {"os": "one-shot agent", "pp": "sequential agent"}


def agent(key, tag):
    exps = {f"om_{key}_{tag}_{b}": s for b, s in SRC.items()}
    if not all(any((OM / "results" / e).glob("*_*.json")) for e in exps):
        print(f"[{key} {tag}] not run or incomplete test beds: skipped")
        return None
    ga.GA, ga.EXPS = OM, exps
    out_txt, out_csv = OM / f"results/OM_{key}_{tag}_summary.txt", OM / f"results/OM_{key}_{tag}_endpoints.csv"
    w0, c0 = Path.write_text, pd.DataFrame.to_csv

    def write_text(self, data, *a, **k):
        if self.name == "GA_summary.txt":
            self = out_txt
            data = data.replace("GA (generic code agent, Qwen3.8-27B) vs POPPER (same model, same runs)",
                                f"OM {key}: {BEDS[tag]} vs the Qwen3.8 sequential agent of Fig 1 (same runs)").replace("GA ", f"{tag.upper()} ")
        return w0(self, data, *a, **k)

    def to_csv(self, path, *a, **k):
        return c0(self, out_csv if str(path).endswith("GA_endpoints.csv") else path, *a, **k)
    Path.write_text, pd.DataFrame.to_csv = write_text, to_csv
    try:
        ga.main()
        D = ga.load()
    finally:
        Path.write_text, pd.DataFrame.to_csv = w0, c0
    err = D[D.done].ga_err.fillna(False).astype(bool)
    print(f"[{key} {tag}] runs {int(D.done.sum())}/{len(D)}; ended with an error {int(err.sum())} ({err.mean():.3f}); "
          + ("ERROR RATE > 0.25: reported as not able to operate the framework" if err.mean() > 0.25 else "error-rate rule passed"))
    return D


def paired(A, B, la, lb, rng):
    """A - B on identical run_ids for the three prespecified endpoints (cluster bootstrap by template)."""
    M = A[A.done][["run_id", "task", "family", "truth", "primary", "f", "cluster", "ga"]].merge(B[B.done][["run_id", "ga"]], on="run_id", suffixes=("", "_b"))
    out = []
    for name, m in (("structured-null Type-I pooled", M.task.eq("e2") & ~M.truth.astype(bool) & M.primary.astype(bool)),
                    ("false localisation", M.task.eq("e3") & M.family.eq("T") & ~M.truth.astype(bool)),
                    ("power f >= 0.50", M.task.eq("e3") & M.family.eq("S") & (M.f >= 0.5))):
        d = M[m]
        if not len(d):
            continue
        g = d.assign(dd=d.ga.astype(float) - d.ga_b.astype(float)).groupby("cluster").dd.agg(["sum", "count"])
        ii = rng.integers(0, len(g), (ga.B, len(g)))
        bs = g["sum"].to_numpy()[ii].sum(1) / g["count"].to_numpy()[ii].sum(1)
        out.append(f"  {name:32s} {la} {d.ga.mean():.3f} | {lb} {d.ga_b.mean():.3f} | diff {d.ga.mean() - d.ga_b.mean():+.3f} "
                   f"[{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] (n {len(d)})")
    return out


def reference(kind):
    """Qwen3.8 runs as a frame with the same columns: kind 'os' = experiments/2_other_agents_and_models/one_shot_agent one-shot agent; 'pp' = Fig 1 sequential agent."""
    if kind == "os":
        ga.GA, ga.EXPS = P3 / "experiments/2_other_agents_and_models/one_shot_agent", {"ga_q38_e1": "adni_rc1_q38", "ga_q38_e2": "e2_q38", "ga_q38_e3": "e3_q38"}
        return ga.load()
    ga.GA, ga.EXPS = P3 / "experiments/2_other_agents_and_models/one_shot_agent", {"ga_q38_e1": "adni_rc1_q38", "ga_q38_e2": "e2_q38", "ga_q38_e3": "e3_q38"}
    D = ga.load()
    return D.assign(ga=D.popper, done=D.popper.notna())


def typed(keys):
    import fx_analyze_t_fig2 as t2
    done = []
    for k in keys:
        if not (P3 / f"typed_falsification/results/exec_A1_{k}.csv").exists():
            print(f"[{k} typed] no executed typed runs: skipped")
            continue
        sys.argv = ["fx_analyze_t_fig2.py", k]
        t2.main()
        shutil.copy(P3 / f"experiments/1_sequential_agent/frontier_models/results/FX_T_fig2_{k}.txt", OM / f"results/OM_{k}_typed_fig2.txt")
        done.append(k)
    ext = [k for k in done if (P3 / f"experiments/4_published_claims/literature_typing/runs/F_A1c_{k}").exists() and (P3 / f"experiments/4_published_claims/literature_typing/results/execP_P_A1_{k}.csv").exists()]
    if ext:
        import fx_analyze_t_ext as te
        te.OUT = OM / "results"
        sys.argv = ["fx_analyze_t_ext.py", *ext]
        te.main()
        for f in (OM / "results").glob("FX_T_ext*"):
            f.rename(f.with_name(f.name.replace("FX_T_ext", "OM_typed_ext")))


def main(keys):
    rng = np.random.default_rng(ga.SEED)
    lines = []
    for k in keys:
        D = {t: agent(k, t) for t in ("os", "pp")}
        if D["os"] is not None and D["pp"] is not None:
            lines += [f"{k}: one-shot minus sequential, same model, same runs"] + paired(D["os"], D["pp"], "one-shot", "sequential", rng)
        if k == "huatuo3":
            for t in ("os", "pp"):
                if D[t] is not None:
                    lines += [f"huatuo3 minus Qwen3.8 (its base model), {BEDS[t]}"] + paired(D[t], reference(t), "HuatuoGPT-3", "Qwen3.8", rng)
    if lines:
        (OM / "results/OM_paired.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
    typed(keys)


if __name__ == "__main__":
    main(sys.argv[1:])
