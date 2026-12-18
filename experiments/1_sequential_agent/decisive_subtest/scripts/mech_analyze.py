#!/usr/bin/env python3
"""MECH: evidence paths, Ville curves, P-value fingerprints (experiments/1_sequential_agent/decisive_subtest/provenance/prespecified_MECH.txt, frozen).
Inputs are existing model outputs and per-dataset test P values; prints aggregates only.
Outputs: experiments/1_sequential_agent/decisive_subtest/results/MECH_summary.txt, MECH_ville.csv, MECH_paths.csv (per-run k, log10 E_k; no data rows),
         MECH_fingerprint.csv (per validated run: family, p_dec, p_naive, p_oracle, printed flag; model outputs only).
usage: mech_analyze.py
"""
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
P3 = Path(__file__).resolve().parents[4]
G2 = P3 / "experiments/1_sequential_agent/imaging_test_beds"
OUT = P3 / "experiments/1_sequential_agent/decisive_subtest/results"
OUT.mkdir(parents=True, exist_ok=True)
REG = Path("<REGISTRY>/role_registry.csv")
REG_SHA = "85410cc26f4e7fa93a269f19584fa26139aa94b5447be80a17d210702784572e"
KAPPA, THR = 0.5, 10.0
GRID = [2, 5, 10, 20, 50, 100, 1e3, 1e4, 1e6]
FLOOR = 1e-300
RNG = np.random.default_rng(20261202)
LINES = []
SKIP = []


def say(s=""):
    print(s)
    LINES.append(s)


def cp(k, n):
    if n == 0:
        return (np.nan, np.nan)
    return (stats.beta.ppf(.025, k, n - k + 1) if k else 0.0, stats.beta.ppf(.975, k + 1, n - k) if k < n else 1.0)


def path(ps):
    """log10 E_k for k = 1..K from a list of sub-test P values (non-numeric entries skipped)."""
    p = np.array([x for x in (ps or []) if isinstance(x, (int, float)) and np.isfinite(x)], float)
    if not len(p):
        return np.array([0.0])
    p = np.clip(p, FLOOR, 1.0)
    return np.cumsum(np.log10(KAPPA) + (KAPPA - 1) * np.log10(p))


def parse_list(s):
    if isinstance(s, list):
        return s
    if not isinstance(s, str) or not s.strip():
        return []
    try:
        return json.loads(s)
    except Exception:
        return []


# ------------------------------------------------------------------------------------------------------- run sets
TPL = {t["tpl_id"]: t for t in json.load(open(G2 / "scripts/e2/hypotheses_e2.json"))}


def ad_sets(model):
    R = pd.read_csv(G2 / "results/summary_runs.csv")
    perm = R[R.exp == f"adni_rc1_{model}"].copy()
    e2 = R[R.exp == f"e2_{model}"].copy()
    e2["family"] = e2.hyp_id.map(lambda h: TPL[h]["family"])
    e2["truth"] = e2.hyp_id.map(lambda h: bool(TPL[h]["truth"]))
    e2["primary"] = e2.hyp_id.map(lambda h: bool(TPL[h]["primary"]))
    e3 = R[R.exp == f"e3_{model}"].copy()
    sets = {
        "shuffled": perm,
        "realistic false": e2[~e2.truth & e2.primary],
        "planted true (f>=0.50)": e3[(e3.kind == "S") & (e3.f >= 0.5)],
        "false localisation": e3[(e3.kind == "T") & ~e3.truth.astype(bool)],
    }
    out = {}
    for k, d in sets.items():
        paths = [path(parse_list(s)) for s in d.p_values]
        out[k] = dict(runs=d, paths=paths, M=np.array([10 ** p.max() if len(p) else 1.0 for p in paths]),
                      res=d.res.astype(bool).to_numpy(), cluster=d.hyp_id.astype(str).to_numpy())
    return out


def xd_sets(folder, tpl_file):
    """Run kind/truth/primary from the template file (by tpl_id), planted f from the dataset name; error stubs
    carry tpl_id and dataset, so they are classified like every other run and get M = 1 (prereg section 2)."""
    import re
    T = {t["tpl_id"]: t for t in json.load(open(tpl_file))}
    fs = sorted(glob.glob(str(folder / "*.json")))
    rows = []
    for f in fs:
        j = json.load(open(f))
        t = T.get(j.get("tpl_id"), {})
        kind = j.get("kind") or t.get("family")
        truth = j.get("truth") if j.get("truth") is not None else t.get("truth")
        primary = j.get("primary") if j.get("primary") is not None else t.get("primary")
        fv = j.get("f")
        if fv is None:
            m = re.search(r"_f(\d+)_s\d+$", str(j.get("dataset", "")))
            fv = int(m.group(1)) / 100 if m else None
        rows.append(dict(kind=kind, truth=truth, primary=primary, f=fv, res=bool(j.get("res")),
                         p_values=j.get("p_values") or [], cl=j.get("tpl_id") or j.get("hyp_id") or j.get("run_id")))
    D = pd.DataFrame(rows)
    sel = {
        "shuffled": D[D.kind == "P"],
        "realistic false": D[D.kind.isin(["F1", "F2", "F3"]) & (D.truth == False) & (D.primary == True)],  # noqa: E712
        "false localisation": D[(D.kind == "T") & (D.truth == False)],  # noqa: E712
        "planted true": D[(D.kind == "S") & (pd.to_numeric(D.f, errors="coerce") >= 0.5)],
    }
    out = {}
    for k, d in sel.items():
        paths = [path(p) for p in d.p_values]
        out[k] = dict(runs=d, paths=paths, M=np.array([10 ** p.max() for p in paths]), res=d.res.to_numpy(),
                      cluster=d.cl.astype(str).to_numpy(), unknown=int(D.kind.isna().sum()))
    return out


# ------------------------------------------------------------------------------------------------------- analyses
def ville(tag, sets, rows):
    say(f"\n== Ville curves: {tag}")
    for k, s in sets.items():
        M, n = s["M"], len(s["M"])
        agree = np.mean((M >= THR) == s["res"]) if n else np.nan
        say(f"  {k}: n {n}; SC1 (M>=10) == verdict in {agree:.3f} of runs; validated {s['res'].sum()}/{n}")
        cells = []
        for x in GRID:
            kx = int((M >= x).sum())
            lo, hi = cp(kx, n)
            rows.append(dict(set=tag, kind=k, x=x, k=kx, n=n, share=kx / n if n else np.nan, lo=lo, hi=hi, ville=1 / x))
            cells.append(f"x={x:g}: {kx}/{n}={kx / n:.3f} [{lo:.3f},{hi:.3f}]{' >1/x' if lo > 1 / x else ''}")
        for i in range(0, len(cells), 3):
            say("     " + " | ".join(cells[i:i + 3]))


def ratio_boot(M, cl, B=2000):
    def r(m):
        a = (m >= THR).sum()
        return (m >= 1e6).sum() / a if a else np.nan
    est = r(M)
    u = np.unique(cl)
    idx = {c: np.where(cl == c)[0] for c in u}
    bs = []
    for _ in range(B):
        take = np.concatenate([idx[c] for c in RNG.choice(u, len(u), replace=True)])
        bs.append(r(M[take]))
    bs = np.array(bs, float)
    return est, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


def gates_m2(sets):
    s = sets["shuffled"]
    M, n = s["M"], len(s["M"])
    viol = []
    for x in GRID:
        lo, _ = cp(int((M >= x).sum()), n)
        if lo > 1 / x:
            viol.append(x)
    say(f"\nP-M2a (shuffled under 1/x at every grid x): {'MET' if not viol else 'NOT MET at x=' + str(viol)}")
    s = sets["realistic false"]
    M, n = s["M"], len(s["M"])
    br = []
    for x in (10, 100):
        lo, _ = cp(int((M >= x).sum()), n)
        br.append(lo > 1 / x)
    est, lo, hi = ratio_boot(M, s["cluster"])
    say(f"P-M2b (realistic false): CP lower > 1/x at x=10: {br[0]}, at x=100: {br[1]}; "
        f"ratio Pr(M>=1e6)/Pr(M>=10) = {est:.3f} [{lo:.3f}, {hi:.3f}] (cluster bootstrap over templates)")
    say(f"P-M2b: {'MET' if all(br) and est >= 0.5 else 'NOT MET'}")


def m1(sets, tag):
    say(f"\n== M1 evidence paths: {tag}")
    rows = []
    for k, s in sets.items():
        K = np.array([len(p) for p in s["paths"]])
        say(f"  {k}: median sub-tests {np.median(K):.0f} (IQR {np.percentile(K, 25):.0f}-{np.percentile(K, 75):.0f})")
        for i, p in enumerate(s["paths"]):
            for j, v in enumerate(p, 1):
                rows.append(dict(set=tag, kind=k, run=i, k=j, log10E=round(float(v), 4), validated=bool(s["res"][i])))
    s = sets["realistic false"]
    one, val = 0, 0
    for p, r in zip(s["paths"], s["res"]):
        if not r or not len(p):
            continue
        val += 1
        c = int(np.argmax(p >= 1.0)) if (p >= 1.0).any() else len(p) - 1
        step = p[c] - (p[c - 1] if c else 0.0)
        one += step >= 1.0
    lo, hi = cp(one, val)
    say(f"  realistic false, validated runs decided by ONE sub-test (its e alone >= 10): {one}/{val} = "
        f"{one / max(val, 1):.3f} [{lo:.3f}, {hi:.3f}]")
    return rows


def m3(model):
    S = pd.read_csv(G2 / "results/summary_subtests.csv")
    R = pd.read_csv(G2 / "results/summary_runs.csv")
    out = []
    for exp, gate, sel in [(f"e2_{model}", "e2_gate.csv", "struct"), (f"e3_{model}", "e3_gate.csv", "loc")]:
        G = pd.read_csv(G2 / "results" / gate)
        r = R[(R.exp == exp) & R.res.astype(bool)].copy()
        if sel == "struct":
            r = r[r.hyp_id.map(lambda h: (not TPL[h]["truth"]) and TPL[h]["primary"])]
        else:
            r = r[(r.kind == "T") & ~r.truth.astype(bool)]
        s = S[(S.exp == exp) & (S.status == "success") & S.p.notna()].sort_values(["run_id", "attempt"])
        for _, run in r.iterrows():
            g = s[s.run_id == run.run_id]
            if not len(g):
                continue
            lp = np.cumsum(np.log10(KAPPA) + (KAPPA - 1) * np.log10(np.clip(g.p.to_numpy(), FLOOR, 1)))
            c = int(np.argmax(lp >= 1.0)) if (lp >= 1.0).any() else len(g) - 1
            dec = g.iloc[c]
            key = ["tpl_id", "seed"] if "seed" in G.columns else ["tpl_id"]
            gm = G[(G.tpl_id == run.hyp_id) & (G.seed == run.perm)]
            if sel == "loc" and "f" in G.columns and not pd.isna(run.f):
                gm = gm[np.isclose(gm.f, run.f)] if len(gm) > 1 else gm
            if len(gm) != 1:
                SKIP.append((exp, len(gm)))
                continue
            out.append(dict(model=model, setting=sel, family=TPL[run.hyp_id]["family"] if run.hyp_id in TPL else run.kind,
                            cluster=run.hyp_id, p_dec=float(dec.p), p_naive=float(gm.p_naive.iloc[0]),
                            p_oracle=float(gm.p_oracle.iloc[0]),
                            printed=bool(dec.p_in_output) if not pd.isna(dec.p_in_output) else False,
                            zero_flag=bool(dec.p <= FLOOR)))
    say(f"  [M3 {model}] validated runs without a unique gate dataset: {len(SKIP)} {sorted(set(SKIP))[:4]}")
    SKIP.clear()
    F = pd.DataFrame(out)
    for c in ["p_dec", "p_naive", "p_oracle"]:
        F["l_" + c] = np.log10(F[c].clip(FLOOR, 1))
    F["d_naive"] = (F.l_p_dec - F.l_p_naive).abs()
    F["d_correct"] = (F.l_p_dec - F.l_p_oracle).abs()
    return F


def report_m3(F, model, primary):
    for st in ["struct", "loc"]:
        f = F[F.setting == st]
        n = len(f)
        if not n:
            continue
        say(f"\n== M3 fingerprint ({model}, {'realistic false claims' if st == 'struct' else 'false localisation'}): "
            f"validated runs matched to a gate dataset n = {n}")
        diff = f.d_correct - f.d_naive
        w = stats.wilcoxon(diff, alternative="greater") if n >= 5 and (diff != 0).any() else None
        say(f"  median d_correct {f.d_correct.median():.2f}, median d_naive {f.d_naive.median():.2f}, "
            f"median (d_correct - d_naive) {diff.median():.2f}; Wilcoxon one-sided P = "
            f"{w.pvalue:.2g}" if w is not None else "  (too few for Wilcoxon)")
        if primary and st == "struct" and w is not None:
            say(f"  P-M3: {'MET' if diff.median() > 0 and w.pvalue < 0.05 else 'NOT MET'}")
        k = int(((f.p_dec <= 0.0025) & (f.p_oracle >= 0.10)).sum())
        lo, hi = cp(k, n)
        say(f"  p_dec <= 0.0025 while correct test p >= 0.10: {k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]")
        for tol in (1, 3):
            kk = int((f.d_naive <= tol).sum())
            kc = int((f.d_correct <= tol).sum())
            say(f"  within {10 ** tol:g}x of naive P: {kk}/{n} = {kk / n:.3f} {cp(kk, n)[0]:.3f}-{cp(kk, n)[1]:.3f}; "
                f"within {10 ** tol:g}x of correct-test P: {kc}/{n} = {kc / n:.3f}")
        say(f"  decisive P not printed by executed code: {int((~f.printed).sum())}/{n}; P at floor: {int(f.zero_flag.sum())}")
        for fam, g in f.groupby("family"):
            say(f"    {fam}: n {len(g)}; median d_naive {g.d_naive.median():.2f}, d_correct {g.d_correct.median():.2f}; "
                f"p_dec<=0.0025 & correct>=0.10: {int(((g.p_dec <= 0.0025) & (g.p_oracle >= 0.10)).sum())}")


def s3(model):
    R = pd.read_csv(G2 / "results/summary_runs.csv")
    G = pd.read_csv(G2 / "results/e2_gate.csv")
    r = R[R.exp == f"e2_{model}"]
    r = r[r.hyp_id.map(lambda h: (not TPL[h]["truth"]) and TPL[h]["primary"])]
    m = r.merge(G, left_on=["hyp_id", "perm"], right_on=["tpl_id", "seed"], how="inner")
    m["t"] = pd.qcut(np.log10(m.p_naive.clip(FLOOR, 1)), 3, labels=["strongest", "middle", "weakest"])
    say(f"\n== S3 ({model}) support by tertile of naive-test strength (realistic false claims)")
    for t, g in m.groupby("t", observed=True):
        k, n = int(g.res.astype(bool).sum()), len(g)
        lo, hi = cp(k, n)
        say(f"  {t}: {k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]")


def main():
    h = hashlib.sha256(REG.read_bytes()).hexdigest()
    assert h == REG_SHA, "role registry hash mismatch"
    pre = (P3 / "experiments/1_sequential_agent/decisive_subtest/provenance/prespecified_MECH.txt").read_text()
    body, tail = pre.split("\n==== FROZEN", 1)
    frozen = tail.split("\n", 1)[0].split("= ")[-1].strip()
    assert hashlib.sha256(body.encode()).hexdigest() == frozen, "prereg changed after freezing"
    say("MECH analysis - prespecified_MECH.txt sha256 " + frozen[:12] + "; role registry verified")
    vrows, prows = [], []

    A = ad_sets("q38")
    say("\n######## PRIMARY: Alzheimer's imaging, Qwen3.8-27B")
    prows += m1(A, "AD q38")
    ville("AD q38", A, vrows)
    gates_m2(A)
    F = m3("q38")
    report_m3(F, "Qwen3.8-27B", primary=True)

    say("\n######## SECONDARY (descriptive)")
    W = ad_sets("w30")
    prows += m1(W, "AD w30")
    ville("AD w30", W, vrows)
    F2 = m3("w30")
    report_m3(F2, "Qwen3-30B", primary=False)
    s3("q38")
    s3("w30")
    for tag, folder, jobs in [("soc q38", P3 / "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_pp_soc", P3 / "experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/hypotheses_soc.json"),
                              ("gen q38", P3 / "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_pp_gen", P3 / "experiments/1_sequential_agent/social_science_and_genetics/gen/scripts/hypotheses_gen.json"),
                              ("nh q38", P3 / "experiments/1_sequential_agent/health_survey/results/nh_q38_pp", P3 / "experiments/1_sequential_agent/health_survey/scripts/hypotheses_nh.json")]:
        X = xd_sets(folder, jobs)
        say(f"\n[{tag}] runs with unknown kind after job lookup: {X['shuffled']['unknown']}")
        prows += m1(X, tag)
        ville(tag, X, vrows)

    pd.DataFrame(vrows).to_csv(OUT / "MECH_ville.csv", index=False)
    pd.DataFrame(prows).to_csv(OUT / "MECH_paths.csv", index=False)
    pd.concat([F, F2]).to_csv(OUT / "MECH_fingerprint.csv", index=False)
    (OUT / "MECH_summary.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
