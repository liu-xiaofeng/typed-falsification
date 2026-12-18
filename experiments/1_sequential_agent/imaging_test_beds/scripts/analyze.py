#!/usr/bin/env python3
"""Summarise POPPER runs: Type-I / power with Clopper-Pearson 95% CIs, sub-test p-values, failure-mode features.

usage: analyze.py calib_db_rc1 adni_rc1 adni_rc0 ...
Writes results/summary_runs.csv (one row per run), results/summary_subtests.csv (one row per implemented or failed
sub-test attempt, ADNI only for column features), results/summary_typeI.csv (one row per experiment x truth).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(next(p for p in ROOT.parents if (p / "shared/paths.py").exists()) / "shared"))  # path map
from paths import resolve_str  # noqa: E402
OUTCOMES = ["diagnosis", "mmse", "cdr_sb", "cdr_global", "adas_cog13", "mmse_slope_per_year", "cdr_sb_slope_per_year",
            "adas_cog13_slope_per_year", "followup_years", "n_followup_visits", "progressed_to_worse_diagnosis",
            "mmse_decline_per_year"]  # E3b: MMSE slope re-coded, positive = decline
NUM = re.compile(r"(?<![A-Za-z_])([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)")
_ERR = re.compile(r"Traceback|^\w*(Error|Exception)\b", re.M)
_KEYERR = re.compile(r"'[A-Za-z_][A-Za-z0-9_]*'")  # the whole output is a bare str(KeyError), e.g. 'dementia_status'


class _Err:
    @staticmethod
    def search(out):
        return bool(_ERR.search(out)) or bool(_KEYERR.fullmatch(out.strip()))


ERR = _Err()
INTER = re.compile(r"interaction|['\"][^'\"]*\w\s*[*:]\s*\w[^'\"]*~|~[^'\"\n]*\w\s*[*:]\s*\w|\]\s*\*\s*\w+\[", re.I)
FILTER = re.compile(r"(\[\s*\w+\[\s*['\"]\w+['\"]\s*\]\s*(==|!=|>=|<=|>|<|\.isin|\.between))|\.query\(|\.loc\[\s*\w+\[|groupby\(")


def cp(k, n, a=0.05):
    if n == 0:
        return np.nan, np.nan
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def cluster_boot(g, col="res", cluster="hyp_id", B=2000, seed=0):
    """Percentile CI of a mean with resampling of whole clusters (a hypothesis run on several null tables)."""
    rng = np.random.default_rng(seed)
    by = g.groupby(cluster)[col].agg(["sum", "count"])
    if len(by) < 2:
        return np.nan, np.nan
    idx = rng.integers(0, len(by), size=(B, len(by)))
    s, c = by["sum"].to_numpy()[idx].sum(1), by["count"].to_numpy()[idx].sum(1)
    return tuple(np.percentile(s / c, [2.5, 97.5]))


def cols_in(text, cols):
    return sorted({c for c in cols if re.search(r"(?<![A-Za-z0-9_])" + re.escape(c) + r"(?![A-Za-z0-9_])", text)})


def load_exp(exp):
    rows, subs = [], []
    hyps = {h["hyp_id"]: h for h in json.load(open(ROOT / "scripts/hypotheses_adni.json"))}
    n_adni = len(hyps)  # one ADNI pass = every ADNI hypothesis once (E2 / E3 templates added below must not count)
    for hf in ("scripts/e2/hypotheses_e2.json", "scripts/e3/hypotheses_e3.json", "scripts/e3b/hypotheses_e3b.json"):  # E2 / E3 templates: outcome / exposure
        if (ROOT / hf).exists():
            for t in json.load(open(ROOT / hf)):
                hyps[t["tpl_id"]] = dict(t, outcome=t["outcome"], exposure=t.get("x") or t.get("a"))
    allcols = list(pd.read_csv(ROOT / "data/null_tables/perm_01/adni_pet_cohort.csv", nrows=1).columns) + ["mmse_decline_per_year"]
    order = {}
    jf = ROOT / "results" / exp / "jobs.jsonl"
    if jf.exists():
        order = {json.loads(x)["run_id"]: k for k, x in enumerate(open(jf))}
    for f in sorted((ROOT / "results" / exp).glob("*.json")):
        r = json.load(open(f))
        logdir = Path(resolve_str(r["logdir"]))  # old runs store paths of an earlier server
        n_rel_rej = sum("not relevant enough" in x for x in (r.get("popper_log") or {}).get("relevance_checker", []))
        rows.append(dict(exp=exp, model=r.get("model"), run_id=r["run_id"], task=r["task"], hyp_id=r.get("hyp_id"), perm=r.get("perm"),
                         kind=r.get("kind"), truth=r.get("truth", False), relevance=r["relevance"], res=r["res"],
                         family=r.get("family"), world=r.get("world"), wording=r.get("wording"), primary=r.get("primary"),
                         f=r.get("f"), target=r.get("target"), dataset=r.get("dataset"),
                         res_stat=r.get("res_stat"), n_tests=r.get("num_of_tests", 0),
                         p_values=json.dumps(r.get("p_values", [])), n_failed=len(r.get("failed_tests", []) or []),
                         n_relevance_rejected=n_rel_rej, error=bool(r.get("error")), timeout=bool(r.get("timeout")),
                         error_text=(r.get("error") or "")[-300:], elapsed_min=r.get("elapsed_s", np.nan) / 60,
                         n_llm_calls=r.get("n_llm_calls"),
                         pass_idx=(order[r["run_id"]] // n_adni) if (r["task"] == "adni" and r["run_id"] in order) else 0))
        # sub-test attempts with the code they ran
        seg = logdir / "subtests.jsonl"
        code = [json.loads(x) for x in open(logdir / "code_exec.jsonl")] if (logdir / "code_exec.jsonl").exists() else []
        if not seg.exists():
            continue
        h = hyps.get(r.get("hyp_id"), {})
        for s in (json.loads(x) for x in open(seg)):
            cs = [c for c in code if s["t_start"] <= c["t_start"] <= s["t_end"]]
            ctext = "\n".join(c["code"] for c in cs)
            # numbers printed by the executed code only (NOT the agent's own Final Answer text)
            otext = "\n".join(c["output"] for c in cs)
            printed = []
            for x in NUM.findall(otext):
                try:
                    v = float(x)
                except ValueError:
                    continue
                if 0 < v <= 1:
                    printed.append(v)
            p = float(s["p_val"]) if s.get("p_val") not in (None, "") else np.nan
            d = dict(exp=exp, run_id=r["run_id"], hyp_id=r.get("hyp_id"), perm=r.get("perm"), relevance=r["relevance"],
                     attempt=s["attempt"], status=s["status"], p=p, n_code=len(cs),
                     code_error_last=bool(cs) and bool(ERR.search(cs[-1]["output"].strip())),
                     n_code_errors=sum(bool(ERR.search(c["output"].strip())) for c in cs),
                     proposal=s["proposal"][:2000], run_rejected=r["res"])
            if np.isfinite(p) and p < 1:
                # reported p must appear (up to rounding) among numbers the code actually printed
                d["p_in_output"] = bool(any(abs(p - x) <= 0.02 * max(p, x) + 5e-5 for x in printed))
                d["min_printed_num"] = min(printed) if printed else np.nan
                d["last_output"] = cs[-1]["output"][:300] if cs else ""
            if r["task"] in ("adni", "e2", "e3", "e3b"):
                used = cols_in(ctext, allcols)
                prop_cols = cols_in(s["proposal"], allcols)
                outs = [c for c in used if c in OUTCOMES]
                d.update(cols_used=";".join(used), outcomes_used=";".join(outs),
                         uses_outcome=bool(outs), uses_main_outcome=h.get("outcome") in used,
                         outcome_switch=bool(outs) and h.get("outcome") not in used,
                         uses_main_exposure=h.get("exposure") in used,
                         n_outcomes_used=len(outs), subgroup_filter=bool(FILTER.search(ctext)),
                         interaction_term=bool(INTER.search(ctext)),
                         proposal_cols=";".join(prop_cols))
            subs.append(d)
    return pd.DataFrame(rows), pd.DataFrame(subs)


def main(exps) -> int:
    R, S = [], []
    for e in exps:
        r, s = load_exp(e)
        R.append(r)
        S.append(s)
    R = pd.concat(R, ignore_index=True)
    S = pd.concat(S, ignore_index=True) if any(len(s) for s in S) else pd.DataFrame()
    out = []
    for (e, truth), g in R.groupby(["exp", "truth"]):
        model = g.model.iloc[0]
        for conv, gg in (("all_runs", g), ("exclude_errors", g[~g.error])):
            k, n = int(gg.res.sum()), len(gg)
            lo, hi = cp(k, n)
            blo, bhi = cluster_boot(gg) if n else (np.nan, np.nan)
            out.append(dict(exp=e, model=model, truth=truth, metric="power" if truth else "typeI", convention=conv, n=n,
                            n_hypotheses=gg.hyp_id.nunique(), rejections=k, rate=k / n if n else np.nan,
                            ci_lo=lo, ci_hi=hi, boot_lo=blo, boot_hi=bhi,
                            n_error=int(gg.error.sum()), n_timeout=int(gg.timeout.sum()),
                            mean_tests=gg.n_tests.mean(), mean_min=gg.elapsed_min.mean()))
    T = pd.DataFrame(out)
    # pre-registered primary estimate (prespecified_N_qwen38.txt): ADNI arms use all runs of the first K COMPLETE passes,
    # K = largest number of passes that BOTH arms of a model (rc1, rc0) finished; CP 95% CI + hypothesis-cluster bootstrap
    adni = R[(R.task == "adni") & ~R.truth]
    for e1 in sorted(x for x in set(adni.exp) if x.startswith("adni_rc1")):
        e0 = e1.replace("adni_rc1", "adni_rc0", 1)
        arms = [e for e in (e1, e0) if e in set(adni.exp)]
        def complete(e):
            g = adni[adni.exp == e].groupby("pass_idx").size()
            k = 0
            while g.get(k, 0) == 50:
                k += 1
            return k
        K = min(complete(e) for e in arms)
        for e in arms:
            g = adni[(adni.exp == e) & (adni.pass_idx < K)]
            k, n = int(g.res.sum()), len(g)
            lo, hi = cp(k, n)
            blo, bhi = cluster_boot(g) if n else (np.nan, np.nan)
            out.append(dict(exp=e, model=g.model.iloc[0] if n else None, truth=False, metric="typeI_primary",
                            convention=f"first {K} complete passes", n=n, n_hypotheses=g.hyp_id.nunique(), rejections=k,
                            rate=k / n if n else np.nan, ci_lo=lo, ci_hi=hi, boot_lo=blo, boot_hi=bhi,
                            n_error=int(g.error.sum()), n_timeout=int(g.timeout.sum())))
    T = pd.DataFrame(out)
    # (a) decision after dropping sub-test p-values that no executed code printed (fabricated / unsupported)
    if len(S) and "p_in_output" in S:
        bad = S[(S.status == "success") & S.p_in_output.eq(False)].groupby(["exp", "run_id"]).p.apply(list)
        def recompute(r):
            p = json.loads(r.p_values)
            for b in bad.get((r.exp, r.run_id), []):
                for i, x in enumerate(p):
                    if abs(x - b) < 1e-12:
                        p.pop(i)
                        break
            return bool(np.prod(0.5 * np.array(p, float) ** -0.5) >= 10) if p else False
        R["res_drop_unsupported_p"] = R.apply(recompute, axis=1)
        for e, g in R[~R.truth].groupby("exp"):
            k, n = int(g.res_drop_unsupported_p.sum()), len(g)
            lo, hi = cp(k, n)
            T = pd.concat([T, pd.DataFrame([dict(exp=e, truth=False, metric="typeI_drop_unsupported_p",
                                                 convention="all_runs", n=n, n_hypotheses=g.hyp_id.nunique(),
                                                 rejections=k, rate=k / n, ci_lo=lo, ci_hi=hi)])], ignore_index=True)
    # (b) reference: same rule (kappa = 0.5, stop when E >= 1/alpha, <= 5 tests) with valid independent U(0,1) p-values
    rng = np.random.default_rng(1)
    u = rng.uniform(size=(200000, 5))
    e = np.cumprod(0.5 * u ** -0.5, axis=1)
    ref = float((e >= 10).any(axis=1).mean())
    T = pd.concat([T, pd.DataFrame([dict(exp="reference: iid valid p-values, 5 tests", truth=False, metric="typeI",
                                         convention="simulation", n=200000, rate=ref)])], ignore_index=True)
    # paired difference relevance checker on - off (same hypothesis x null table), cluster bootstrap on hypothesis
    for e1 in sorted(x for x in set(R.exp) if x.startswith("adni_rc1")):
        e0 = e1.replace("adni_rc1", "adni_rc0", 1)
        if e0 not in set(R.exp):
            continue
        a = R[R.exp == e1].set_index(["hyp_id", "perm"]).res.astype(float)
        b = R[R.exp == e0].set_index(["hyp_id", "perm"]).res.astype(float)
        d = (a - b).dropna().rename("d").reset_index()
        if len(d):
            lo, hi = cluster_boot(d, col="d")
            T = pd.concat([T, pd.DataFrame([dict(exp=f"{e1} - {e0} (paired)", truth=False, metric="typeI_diff",
                                                 convention="paired_runs", n=len(d), n_hypotheses=d.hyp_id.nunique(),
                                                 rate=d.d.mean(), boot_lo=lo, boot_hi=hi)])], ignore_index=True)
    R.to_csv(ROOT / "results/summary_runs.csv", index=False)
    if len(S):
        S.to_csv(ROOT / "results/summary_subtests.csv", index=False)
    T.to_csv(ROOT / "results/summary_typeI.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if len(S):
        ok = S[S.status == "success"]
        print("\nimplemented sub-tests:", len(ok), "| p<0.05:", (ok.p < 0.05).mean().round(3), "| p<0.10:",
              (ok.p < 0.10).mean().round(3), "| p==1:", (ok.p >= 1).mean().round(3))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
