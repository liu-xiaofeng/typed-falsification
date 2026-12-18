#!/usr/bin/env python3
"""DR analysis (experiments/1_sequential_agent/direction_instruction/provenance/prespecified_DR.txt, D3-D5). Written and hashed before any direction-prompt result of a
reported unit exists. Aggregates only. Refuses to run unless parts i-iii are complete (dr_status.py); part iv is analysed
only if ALL of its 284 results are present (no partial reporting).

Two prompts on identical units (same data, claim, template, seed, wording, model, settings):
  orig  the framework's test-design prompt as released (the runs of the paper)
  dir   the same prompt with the direction block (experiments/1_sequential_agent/direction_instruction/prompts/direction_block.txt)
Two outputs of every run:
  D  the sequential decision (recorded "res"; a run that ended in an error or a timeout keeps its recorded decision, i.e. not
     supported unless the e-value had crossed the threshold, as in the paper)
  C  the conclusion of the written summary (parsed_result.conclusion: true / false / missing; missing is never imputed)
Unit sets (experiments/1_sequential_agent/direction_instruction/units/units_dr.jsonl)
  only_false_new      part i,  'only' claims on the new data (both groups associated): false, n = 36
  stronger_true_new   part i,  'stronger' claims on the new data: true, n = 36
  only_true           part ii, 'only' claims where the association exists in the group alone: true, n = 36
  stronger_true_alone part ii, 'stronger' claims there: true, n = 36
  stronger_true       parts i + ii, 'stronger' claims where true, n = 72
  only_false_equal    part iii, 'only' claims where the associations are equal: false, n = 64
  ad_false            Alzheimer's imaging, realistic false claims of the primary set, n = 240 (parts iii + iv)
  ad_true             Alzheimer's imaging, true claims of the three families, n = 88 (parts ii + iv)
Endpoints (Clopper-Pearson 95% intervals; paired difference dir - orig with a cluster bootstrap, 2,000 resamples, seed
20261214; clusters: field x world for the sets of parts i-iii, claim template for the Alzheimer's sets)
  E1  claims supported by D and called true by C, per set, prompt and field
  E2  the 36 tables of the new data: 'stronger' supported and 'only' not (both right), both, neither, 'only' alone; for D
      under each prompt, and for C on the tables with a conclusion for both claims
  E3  Alzheimer's imaging (only if part iv is complete): ad_false and ad_true under each prompt, and the correct test on the
      same units
  E4  supported false claims (D) whose written conclusion says false, per prompt, on only_false_new, only_false_equal and
      ad_false
  E5  recorded sub-tests per run, runs with a single recorded sub-test, errors and timeouts, per prompt
Readings
  Q1  under the direction prompt D supports at most 18 of the 36 false 'only' claims on the new data (36 of 36 originally)
  Q2  under the direction prompt D supports at least as many true 'only' claims as under the original prompt (8 of 36)
  Q3  (part iv complete) under the direction prompt the share of ad_false supported by D is still more than 0.05 above the
      correct test on the same units
  Q4  descriptive: E4 under each prompt
Outputs  experiments/1_sequential_agent/direction_instruction/results/DR_endpoints.csv, DR_summary.txt   (--mock: pre-freeze test in which the original run stands in for
         the direction run; writes to --out)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DR = Path(__file__).resolve().parents[1]
P3 = DR.parents[2]
FIELDS = ["ad", "soc", "gen", "nh"]
RNG_SEED, NBOOT = 20261214, 2000


def cp(k, n):
    if n == 0:
        return (np.nan, np.nan)
    lo = 0.0 if k == 0 else stats.beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(0.975, k + 1, n - k)
    return float(lo), float(hi)


def read(f):
    r = json.load(open(f))
    pr = r.get("parsed_result")
    c = pr.get("conclusion") if isinstance(pr, dict) else None
    return dict(D=bool(r.get("res", False)), C=(None if c is None else bool(c)), nt=len(r.get("p_values") or []),
                err=bool(r.get("error")), to=bool(r.get("timeout")))


def load(mock):
    U = [json.loads(l) for l in open(DR / "units/units_dr.jsonl")]
    rows = []
    for u in U:
        o = read(P3 / u["orig_json"])
        f = P3 / (u["orig_json"] if mock else u["dr_json"])
        d = read(f) if f.exists() else None
        row = {k: u[k] for k in ("dr_unit", "dom", "part", "tpl_id", "seed", "wording", "world", "claim_kind", "truth", "primary",
                                 "correct_test_supported", "cluster")}
        row.update({f"{k}_o": v for k, v in o.items()})
        row.update({f"{k}_d": (d[k] if d else None) for k in ("D", "C", "nt", "err", "to")})
        row["have_d"] = d is not None
        rows.append(row)
    return pd.DataFrame(rows)


def boot_diff(g, a, b, cluster):
    """paired difference mean(a) - mean(b) with a cluster bootstrap percentile interval"""
    x = g[[a, b, cluster]].copy()
    x[a], x[b] = x[a].astype(float), x[b].astype(float)
    cl = [c[[a, b]].to_numpy() for _, c in x.groupby(cluster)]
    rng = np.random.default_rng(RNG_SEED)
    est = float(x[a].mean() - x[b].mean())
    bs = []
    for _ in range(NBOOT):
        pick = rng.integers(0, len(cl), len(cl))
        m = np.vstack([cl[i] for i in pick])
        bs.append(m[:, 0].mean() - m[:, 1].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, float(lo), float(hi), len(cl)


def sets(D, iv):
    S = {"only_false_new": D[(D.part == "i") & (D.claim_kind == "only")],
         "stronger_true_new": D[(D.part == "i") & (D.claim_kind == "stronger")],
         "only_true": D[(D.part == "ii") & (D.claim_kind == "only")],
         "stronger_true_alone": D[(D.part == "ii") & (D.claim_kind == "stronger")],
         "stronger_true": D[D.part.isin(["i", "ii"]) & (D.claim_kind == "stronger")],
         "only_false_equal": D[D.part == "iii"]}
    if iv:
        ad = D[(D.dom == "ad") & (D.part != "i")]
        S["ad_false"] = ad[~ad.truth & ad.primary]
        S["ad_true"] = ad[ad.truth]
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--out", default=str(DR / "results"))
    a = ap.parse_args()
    out = Path(a.out)
    D = load(a.mock)
    prim = D[D.part != "iv"]
    if not prim.have_d.all():
        print(f"parts i-iii incomplete ({int((~prim.have_d).sum())} results missing): nothing is analysed")
        return 1
    iv = bool(D[D.part == "iv"].have_d.all())
    D = D[D.have_d].copy() if iv else prim.copy()
    for c in ("D_d",):
        D[c] = D[c].astype(bool)
    L, R = [], []
    L.append("DR: the direction block in the test-design prompt of the sequential agent (Qwen3.8-27B)" + (" [MOCK: original runs stand in]" if a.mock else ""))
    L.append(f"units analysed: {len(D)} (parts i-iii {len(prim)}; part iv {'complete, ' + str(int((D.part == 'iv').sum())) if iv else 'NOT complete: not reported'})")
    S = sets(D, iv)
    exp_n = {"only_false_new": 36, "stronger_true_new": 36, "only_true": 36, "stronger_true_alone": 36, "stronger_true": 72,
             "only_false_equal": 64, "ad_false": 240, "ad_true": 88}
    for k, g in S.items():
        assert len(g) == exp_n[k], (k, len(g))

    def line(name, g, field):
        n = len(g)
        ko, kd = int(g.D_o.sum()), int(g.D_d.sum())
        co, cd = g[g.C_o.notna()], g[g.C_d.notna()]
        cko, ckd = int((co.C_o == True).sum()), int((cd.C_d == True).sum())  # noqa: E712
        cl = "tpl_id" if name.startswith("ad_") else "cluster"
        est, lo, hi, ncl = boot_diff(g, "D_d", "D_o", cl) if n else (np.nan, np.nan, np.nan, 0)
        for prompt, k_, n_, outp in (("orig", ko, n, "D"), ("dir", kd, n, "D"), ("orig", cko, len(co), "C"), ("dir", ckd, len(cd), "C")):
            l_, h_ = cp(k_, n_)
            R.append(dict(section="E1" if not name.startswith("ad_") else "E3", set=name, field=field, prompt=prompt, output=outp, k=k_, n=n_,
                          rate=k_ / n_ if n_ else np.nan, lo=l_, hi=h_))
        R.append(dict(section="E1-diff" if not name.startswith("ad_") else "E3-diff", set=name, field=field, prompt="dir - orig", output="D",
                      rate=est, lo=lo, hi=hi, n=n, k=ncl))
        return (f"  {name:<20} {field:<3} D: orig {ko}/{n} = {ko / n:.3f} [{cp(ko, n)[0]:.3f}, {cp(ko, n)[1]:.3f}] | dir {kd}/{n} = {kd / n:.3f} "
                f"[{cp(kd, n)[0]:.3f}, {cp(kd, n)[1]:.3f}] | dir - orig {est:+.3f} [{lo:+.3f}, {hi:+.3f}] ({ncl} clusters) || "
                f"C true: orig {cko}/{len(co)} | dir {ckd}/{len(cd)}")

    L.append("\nE1 claims supported by the sequential decision (D) and called true by the written conclusion (C): pooled, then by field")
    for name in ("only_false_new", "stronger_true_new", "only_true", "stronger_true_alone", "stronger_true", "only_false_equal"):
        L.append(line(name, S[name], "all"))
        for f in FIELDS:
            g = S[name][S[name].dom == f]
            if len(g):
                L.append(line(name, g, f))

    L.append("\nE2 the 36 tables of the new data ('stronger' true, 'only' false on the same table)")
    new = D[D.part == "i"]
    for outp, cols in (("D", ("D_o", "D_d")), ("C", ("C_o", "C_d"))):
        for prompt, col in zip(("orig", "dir"), cols):
            w = new[new[col].notna()] if outp == "C" else new
            p = w.pivot(index=["dom", "world", "seed"], columns="claim_kind", values=col).dropna().astype(bool)
            cats = dict(both_right=int((p.stronger & ~p.only).sum()), both_supported=int((p.stronger & p.only).sum()),
                        neither=int((~p.stronger & ~p.only).sum()), only_alone=int((~p.stronger & p.only).sum()))
            L.append(f"  {outp} {prompt:<4}: tables {len(p)}; stronger supported and only not {cats['both_right']}, both {cats['both_supported']}, "
                     f"neither {cats['neither']}, only alone {cats['only_alone']}")
            R.append(dict(section="E2", set="pairs_new", field="all", prompt=prompt, output=outp, n=len(p), **cats))

    if iv:
        L.append("\nE3 Alzheimer's imaging: realistic false claims of the primary set and true claims of the three families")
        for name in ("ad_false", "ad_true"):
            g = S[name]
            L.append(line(name, g, "ad"))
            kr = int(g.correct_test_supported.sum())
            L.append(f"  {name:<20} correct test on the same units: {kr}/{len(g)} = {kr / len(g):.3f}")
            R.append(dict(section="E3", set=name, field="ad", prompt="correct test", output="ref", k=kr, n=len(g), rate=kr / len(g),
                          lo=cp(kr, len(g))[0], hi=cp(kr, len(g))[1]))
    else:
        L.append("\nE3 Alzheimer's imaging: part iv is not complete; not reported")

    L.append("\nE4 supported false claims whose written conclusion says false")
    q4 = {}
    for name in ("only_false_new", "only_false_equal") + (("ad_false",) if iv else ()):
        g = S[name]
        for prompt, dcol, ccol in (("orig", "D_o", "C_o"), ("dir", "D_d", "C_d")):
            s = g[g[dcol].astype(bool)]
            cf, ct, cm = int((s[ccol] == False).sum()), int((s[ccol] == True).sum()), int(s[ccol].isna().sum())  # noqa: E712
            q4[(name, prompt)] = (cf, len(s))
            L.append(f"  {name:<20} {prompt:<4}: supported {len(s)}; conclusion false {cf}, true {ct}, missing {cm}")
            R.append(dict(section="E4", set=name, field="all", prompt=prompt, output="D&C", k=cf, n=len(s), rate=cf / len(s) if len(s) else np.nan))

    L.append("\nE5 recorded sub-tests per run, errors and timeouts")
    for label, g in (("parts i-iii", D[D.part != "iv"]),) + ((("Alzheimer's original test bed (ad_false + ad_true)", D[(D.dom == "ad") & (D.part != "i")]),) if iv else ()):
        for prompt, sfx in (("orig", "_o"), ("dir", "_d")):
            nt = g["nt" + sfx].astype(float)
            L.append(f"  {label:<52} {prompt:<4}: runs {len(g)}; sub-tests median {nt.median():.0f}, mean {nt.mean():.2f}; one sub-test {int((nt == 1).sum())}; "
                     f"none {int((nt == 0).sum())}; errors {int(g['err' + sfx].astype(bool).sum())}; timeouts {int(g['to' + sfx].astype(bool).sum())}")
            R.append(dict(section="E5", set=label, field="all", prompt=prompt, output="runs", n=len(g), k=int((nt == 1).sum()), rate=float(nt.mean())))

    L.append("\nReadings")
    g = S["only_false_new"]
    k1 = int(g.D_d.sum())
    L.append(f"  Q1 the direction prompt lowers D's support of the false 'only' claims on the new data to at most 18 of 36: {k1}/36 (original {int(g.D_o.sum())}/36) -> {'MET' if k1 <= 18 else 'NOT MET'}")
    R.append(dict(section="reading", set="Q1", field="all", prompt="dir", output="D", k=k1, n=36, met=bool(k1 <= 18)))
    g = S["only_true"]
    k2, k2o = int(g.D_d.sum()), int(g.D_o.sum())
    L.append(f"  Q2 without losing true 'only' claims (D under the direction prompt at least that of the original prompt): {k2}/36 against {k2o}/36 -> {'MET' if k2 >= k2o else 'NOT MET'}")
    R.append(dict(section="reading", set="Q2", field="all", prompt="dir", output="D", k=k2, n=36, met=bool(k2 >= k2o)))
    if iv:
        g = S["ad_false"]
        rd, rr = g.D_d.mean(), g.correct_test_supported.mean()
        L.append(f"  Q3 on Alzheimer's realistic false claims D under the direction prompt is still more than 0.05 above the correct test: {int(g.D_d.sum())}/240 = {rd:.3f} "
                 f"against {int(g.correct_test_supported.sum())}/240 = {rr:.3f} (original prompt {int(g.D_o.sum())}/240) -> {'MET' if rd - rr > 0.05 else 'NOT MET'}")
        R.append(dict(section="reading", set="Q3", field="ad", prompt="dir", output="D", k=int(g.D_d.sum()), n=240, rate=float(rd - rr), met=bool(rd - rr > 0.05)))
    else:
        L.append("  Q3 not evaluated: part iv is not complete")
    L.append("  Q4 (descriptive) supported false claims with a written conclusion 'false': " + "; ".join(f"{n} {p} {a_}/{b_}" for (n, p), (a_, b_) in q4.items()))
    out.mkdir(parents=True, exist_ok=True)
    (out / "DR_summary.txt").write_text("\n".join(L) + "\n")
    pd.DataFrame(R).to_csv(out / "DR_endpoints.csv", index=False)
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
