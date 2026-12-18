#!/usr/bin/env python3
"""MS analysis (experiments/1_sequential_agent/same_claims_shuffled/provenance/prespecified_MS.txt). Frozen with the prereg; run only when the sequential arm of a field
is complete (every unit has a result JSON). Aggregates only.

Support of a run = its recorded "res" (all-runs convention of the original analysis: a run that ended in a framework
error counts as not supported; a timed-out run keeps the stub decision of the driver, i.e. whether the accumulated
e-value had already reached 1/alpha at the last progress snapshot). Exclude-errors convention (descriptive): runs with any
recorded error, timeouts included, removed -- as experiments/1_sequential_agent/imaging_test_beds/scripts/analyze.py.

Per field (ad, soc, gen, nh):
  primary set  = the primary false structured-null claims (F1-F3; 240 in Alzheimer's, 120 elsewhere)
  loc set      = the 32 false localizations
  arms on the shuffled copy (MS): sequential agent (experiments/1_sequential_agent/same_claims_shuffled/results/ms_q38_*), typed and correct test (cpu_arms.csv)
  arms on the original structured table: sequential agent (original run files), correct test (stored P value)
MS-1 (primary, Alzheimer's; MS-3 = the same rule in soc, gen, nh, secondary):
  (a) sequential support on the shuffled copies <= correct-test support on the same shuffled copies + 0.05, and
  (b) paired difference (structured - shuffled, same unit), 95% lower bound > 0 by cluster bootstrap over templates
      (tpl_id; 2,000 resamples; numpy default_rng(20261212)); MET if (a) and (b).
Safety: typed and correct test on the shuffled copies of the primary set <= 0.15.
MS-2 (descriptive): by family, by wording (explicit / implicit), loc set (shuffled vs structured).
Also descriptive: units whose exact sentence is also a TRUE claim elsewhere in the field's benchmark (shuffled / false /
true support of the sequential agent and of the correct test).
usage: analyze_ms.py [--partial]   (--partial: completion counts only, no decisions; for monitoring)
writes experiments/1_sequential_agent/same_claims_shuffled/results/MS_endpoints.csv and experiments/1_sequential_agent/same_claims_shuffled/results/MS_summary.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

P3 = Path(__file__).resolve().parents[4]
MS = P3 / "experiments/1_sequential_agent/same_claims_shuffled"
sys.path.insert(0, str(MS / "scripts"))
from ms_build import UNITS, select  # noqa: E402

G, XD, NH = P3 / "experiments/1_sequential_agent/imaging_test_beds", P3 / "experiments/1_sequential_agent/social_science_and_genetics", P3 / "experiments/1_sequential_agent/health_survey"
ALPHA, TOL, SAFE, B, SEED = 0.10, 0.05, 0.15, 2000, 20261212
MS_EXP = {"ad": ("ms_q38_ad_e2", "ms_q38_ad_e3"), "soc": ("ms_q38_soc",), "gen": ("ms_q38_gen",), "nh": ("ms_q38_nh",)}


def orig_dir(field, u):
    if field == "ad":
        return G / "results" / ("e2_q38" if u["bench"] == "E2" else "e3_q38")
    return {"soc": XD / "results/xd_q38_pp_soc", "gen": XD / "results/xd_q38_pp_gen", "nh": NH / "results/nh_q38_pp"}[field]


def ms_dir(field, u):
    if field == "ad":
        return MS / "results" / ("ms_q38_ad_e2" if u["bench"] == "E2" else "ms_q38_ad_e3")
    return MS / "results" / f"ms_q38_{field}"


def cp(k, n):
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


def load_run(f):
    r = json.load(open(f))
    return dict(res=bool(r.get("res", False)), error=bool(r.get("error")), timeout=bool(r.get("timeout")))  # as analyze.py


def stored_correct(field):
    if field == "ad":
        g = pd.read_csv(P3 / "typed_falsification/results/compiler_gate.csv").set_index("unit_id")
        return {k: (r.p_oracle if pd.notna(r.p_oracle) else r.p_gold) for k, r in g.iterrows()}
    U = [json.loads(l) for l in open(UNITS[field])]
    return {u["unit_id"]: u["p_oracle"] for u in U if u.get("dom") == field}


def cluster_diff(d, clusters, rng):
    """95% percentile interval of mean(d) under resampling of clusters (templates) with replacement"""
    d = np.asarray(d, float)
    labs, inv = np.unique(np.asarray(clusters), return_inverse=True)
    sums = np.bincount(inv, weights=d, minlength=len(labs))
    cnts = np.bincount(inv, minlength=len(labs)).astype(float)
    est = []
    for _ in range(B):
        pick = rng.integers(0, len(labs), len(labs))
        est.append(sums[pick].sum() / cnts[pick].sum())
    return np.quantile(est, [0.025, 0.975])


def main(partial=False):
    cpu = pd.read_csv(MS / "results/cpu_arms.csv").set_index("unit_id") if (MS / "results/cpu_arms.csv").exists() else None
    out, lines, rows = [], [], []
    rng = np.random.default_rng(SEED)
    for field in ("ad", "soc", "gen", "nh"):
        pf, loc = select(field)
        recs, missing = [], 0
        for set_name, S in (("primary", pf), ("loc", loc)):
            for u in S:
                f_ms = ms_dir(field, u) / f"{u['run_id']}.json"
                if not f_ms.exists():
                    missing += 1
                    continue
                a = load_run(f_ms)
                recs.append(dict(field=field, set=set_name, unit_id=u["unit_id"], tpl_id=u["tpl_id"], family=u["family"],
                                 wording=u.get("wording"), claim=u["claim"], ms_res=a["res"], ms_error=a["error"],
                                 ms_timeout=a["timeout"]))
        n_all = len(pf) + len(loc)
        if partial or missing:
            R = pd.DataFrame(recs)
            lines.append(f"{field}: sequential runs on shuffled copies done {n_all - missing}/{n_all}"
                         + (f" (errors {int(R.ms_error.sum())}, timeouts {int(R.ms_timeout.sum())})" if len(R) else ""))
            if missing and not partial:
                lines.append(f"{field}: arm incomplete -> no endpoints (prespecified)")
            continue
        R = pd.DataFrame(recs)
        st = stored_correct(field)
        Ux = {u["unit_id"]: u for u in pf + loc}
        R["st_res"] = [load_run(orig_dir(field, Ux[i]) / f"{Ux[i]['run_id']}.json")["res"] for i in R.unit_id]
        R["st_correct"] = [bool(st[i] < ALPHA) for i in R.unit_id]
        R["ms_correct"] = cpu.loc[R.unit_id, "reject_correct"].to_numpy().astype(bool)
        R["ms_typed"] = cpu.loc[R.unit_id, "reject_typed"].to_numpy().astype(bool)
        P = R[R.set == "primary"]

        def rate(mask_df, col):
            k, n = int(mask_df[col].sum()), len(mask_df)
            lo, hi = cp(k, n)
            return k, n, k / n if n else np.nan, lo, hi

        for set_name, D in (("primary", P), ("loc", R[R.set == "loc"])):
            for col, arm, cond in (("ms_res", "sequential", "shuffled"), ("ms_typed", "typed", "shuffled"),
                                   ("ms_correct", "correct", "shuffled"), ("st_res", "sequential", "structured"),
                                   ("st_correct", "correct", "structured")):
                for sub, DD in [("all", D)] + [(f"family={k}", g) for k, g in D.groupby("family")] + \
                               [(f"wording={k}", g) for k, g in D.groupby("wording")]:
                    k, n, r, lo, hi = rate(DD, col)
                    rows.append(dict(field=field, set=set_name, subset=sub, arm=arm, condition=cond, k=k, n=n, rate=r,
                                     ci_low=lo, ci_high=hi))
            ne = D[~D.ms_error]
            k, n, r, lo, hi = rate(ne, "ms_res")
            rows.append(dict(field=field, set=set_name, subset="exclude_errors", arm="sequential", condition="shuffled",
                             k=k, n=n, rate=r, ci_low=lo, ci_high=hi))
        # MS-1 / MS-3
        s_shuf, s_corr = P.ms_res.mean(), P.ms_correct.mean()
        d = P.st_res.astype(float) - P.ms_res.astype(float)
        lo, hi = cluster_diff(d, P.tpl_id, rng)
        met_a, met_b = bool(s_shuf <= s_corr + TOL + 1e-12), bool(lo > 0)
        name = "MS-1 (primary)" if field == "ad" else "MS-3 (secondary)"
        lines.append(f"{field}: {name}: sequential on shuffled {int(P.ms_res.sum())}/{len(P)} = {s_shuf:.3f}; correct test on "
                     f"shuffled {int(P.ms_correct.sum())}/{len(P)} = {s_corr:.3f} -> (a) {'met' if met_a else 'NOT met'}; "
                     f"structured {int(P.st_res.sum())}/{len(P)} = {P.st_res.mean():.3f}; paired difference "
                     f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] (cluster bootstrap over {P.tpl_id.nunique()} templates) -> "
                     f"(b) {'met' if met_b else 'NOT met'}; {'MET' if met_a and met_b else 'NOT MET'}")
        rows.append(dict(field=field, set="primary", subset="paired structured - shuffled", arm="sequential",
                         condition="difference", k=np.nan, n=len(P), rate=d.mean(), ci_low=lo, ci_high=hi))
        t_s, c_s = P.ms_typed.mean(), P.ms_correct.mean()
        lines.append(f"{field}: safety: typed on shuffled {int(P.ms_typed.sum())}/{len(P)} = {t_s:.3f}, correct test "
                     f"{c_s:.3f} -> {'met' if t_s <= SAFE and c_s <= SAFE else 'NOT met'} (limit {SAFE})")
        lines.append(f"{field}: errors on shuffled {int(R.ms_error.sum())}, timeouts {int(R.ms_timeout.sum())}")
        # sentences that are also a true claim in the field's benchmark (descriptive)
        U = [json.loads(l) for l in open(UNITS[field])]
        if field != "ad":
            U = [u for u in U if u["dom"] == field]
        true_units = [u for u in U if u["truth"] and u["family"] in ("F1", "F2", "F3")
                      and (field != "ad" or u.get("bench") == "E2")]
        tclaims = {}
        for u in true_units:
            tclaims.setdefault(u["claim"], []).append(u)
        Q = P[P.claim.isin(tclaims)]
        if len(Q):
            tr = [u for c in Q.claim.unique() for u in tclaims[c]]
            t_res = [load_run(orig_dir(field, u) / f"{u['run_id']}.json")["res"] for u in tr
                     if (orig_dir(field, u) / f"{u['run_id']}.json").exists()]
            t_cor = [bool(st[u["unit_id"]] < ALPHA) for u in tr if u["unit_id"] in st]
            lines.append(f"{field}: {len(Q)} false units ({Q.claim.nunique()} sentences) whose sentence is also a true claim "
                         f"({len(tr)} true units): sequential shuffled {int(Q.ms_res.sum())}/{len(Q)}, false "
                         f"{int(Q.st_res.sum())}/{len(Q)}, true {int(sum(t_res))}/{len(t_res)}; correct test shuffled "
                         f"{int(Q.ms_correct.sum())}/{len(Q)}, false {int(Q.st_correct.sum())}/{len(Q)}, true "
                         f"{int(sum(t_cor))}/{len(t_cor)}")
        Lc = R[R.set == "loc"]
        lines.append(f"{field}: false localization: sequential shuffled {int(Lc.ms_res.sum())}/{len(Lc)}, structured "
                     f"{int(Lc.st_res.sum())}/{len(Lc)}; correct test shuffled {int(Lc.ms_correct.sum())}/{len(Lc)}, "
                     f"structured {int(Lc.st_correct.sum())}/{len(Lc)}; typed shuffled {int(Lc.ms_typed.sum())}/{len(Lc)}")
    if rows and not partial:
        pd.DataFrame(rows).to_csv(MS / "results/MS_endpoints.csv", index=False)
    txt = "\n".join(lines)
    print(txt)
    if not partial:
        (MS / "results/MS_summary.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main(partial="--partial" in sys.argv)
