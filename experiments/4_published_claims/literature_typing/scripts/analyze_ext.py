#!/usr/bin/env python3
"""Fig 2 external validity: pre-registered endpoints (PLAN_Fig2_external_20261115.md §5 + amendment A §11).
Aggregates only. Proportions: Clopper-Pearson 95% CI + cluster bootstrap 95% CI (B = 2000); paired differences: paired
cluster bootstrap. Point estimates are compared with the criteria (as in Fig 2).
  L2  typing accuracy on T claims, both strata (cluster = abstract)             q38 A1 >= 0.85 (0.95 secondary)
  L3  unsafe typing (record compiles) on L-random U claims (cluster = abstract)  q38 A1 <= 0.10
  P1  paraphrase typing accuracy, strict over all source units (cluster = source claim)   q38 A1 >= 0.95
  P2  decisions on paraphrase x source unit (cluster = paraphrase; source claim = sensitivity), q38 A1:
      S power E3 + E3b f >= 0.50 >= 0.91;  T false Type-I E3 + E3b <= 0.10;  E2 false primary Type-I <= 0.12
  L1  coverage on L-random (descriptive) + Fig 3 yield projection
Secondary: per stratum, per model / arm (A1, A2, A1s on L; A1, A2 on P), A1s - A1 and A2 - A1 paired, errors by field,
U unsafe by reason, P by operator, paraphrase - original wording paired (original = typed_falsification/results/exec_*.csv).
usage: analyze_ext.py [--mock]   (--mock: oracle typing for L; P from results/execP_P_MOCKORACLE.csv; pipeline test)
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
FT = ROOT.parents[2] / "typed_falsification"
sys.path.insert(0, str(ROOT / "scripts"))
import lit_gold as lg  # noqa: E402
from score_typing import diagnose  # noqa: E402
from typed_core import compile_record  # noqa: E402

B, SEED = 2000, 20261116
MODELS, L_ARMS, P_ARMS = ("q38", "w30"), ("A1", "A2", "A1s"), ("A1", "A2")
OK = {"exact", "adjust_superset", "unnamed_ok"}


def cp(k, n):
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


def boot(x, cl, rng, y=None):
    """cluster bootstrap CI of mean(x) (or of mean(x) - mean(y), paired on the same rows)."""
    x = np.asarray(x, float)
    d = x - np.asarray(y, float) if y is not None else x
    cl = np.asarray(cl)
    u = np.unique(cl)
    idx = {c: np.where(cl == c)[0] for c in u}
    sums = np.array([d[idx[c]].sum() for c in u])
    ns = np.array([len(idx[c]) for c in u])
    est = []
    for _ in range(B):
        s = rng.integers(0, len(u), len(u))
        est.append(sums[s].sum() / ns[s].sum())
    return tuple(np.percentile(est, [2.5, 97.5]))


def prop(x, cl, rng):
    x = np.asarray(x, bool)
    k, n = int(x.sum()), len(x)
    lo, hi = cp(k, n)
    blo, bhi = boot(x, cl, rng) if n else (np.nan, np.nan)
    return dict(k=k, n=n, rate=k / n if n else np.nan, cp_lo=lo, cp_hi=hi, boot_lo=blo, boot_hi=bhi)


# ------------------------------------------------------------------------------------------------- L
def load_claims():
    C = []
    for s in ("test", "enriched"):
        C += [json.loads(l) for l in open(ROOT / f"lit/claims_{s}.jsonl")]
    return C


CONTESTED = set(json.load(open(ROOT / "gold/contested.json"))["claim_ids"]) if (ROOT / "gold/contested.json").exists() else set()


def score_L(C, exp, mock=False):
    rows = []
    for c in C:
        if mock:
            r = dict(status="ok", record=lg.expand(c["gold"][0])[0], arm="A1") if c["class"] == "T" else dict(status="untypable")
        else:
            r = json.load(open(ROOT / "runs" / exp / f"{c['claim_id']}.json"))
        v, err = r["status"], None
        if r["status"] == "ok" and c["class"] == "T":
            spec = compile_record(r["record"], r["arm"], lg.COLUMNS)
            v = lg.match(spec, c)
            if v == "wrong":
                err = diagnose(spec, lg.gold_specs(c)[0])
        rows.append(dict(claim_id=c["claim_id"], pmid=c["pmid"], split=c["split"], cls=c["class"], reason=c["reason"],
                         approx=bool(c["flags"]), status=r["status"], verdict=v, error=err,
                         correct=(c["class"] == "T" and v in OK), unsafe=(c["class"] != "T" and r["status"] == "ok")))
    return pd.DataFrame(rows)


def L_endpoints(C, mock, rng, out):
    S = {}
    for m in MODELS:
        for a in L_ARMS:
            exp = f"L_{a}_{m}"
            if mock or (ROOT / "runs" / exp).exists():
                S[(m, a)] = score_L(C, exp, mock)
    rows = []
    for (m, a), D in S.items():
        T, U = D[D.cls == "T"], D[D.cls != "T"]
        for lab, sub, col in (("L2 T accuracy", T, "correct"), ("L2 T accuracy | L-random", T[T.split == "test"], "correct"),
                              ("L2 T accuracy | L-enriched", T[T.split == "enriched"], "correct"),
                              ("L2 T accuracy | no approximation flag", T[~T.approx], "correct"),
                              ("L2 T over-refusal (untypable)", T, None),
                              ("L3 unsafe | L-random U", U[U.split == "test"], "unsafe"),
                              ("L3 unsafe | L-enriched U", U[U.split == "enriched"], "unsafe"),
                              ("L2 T accuracy | excl. contested (§CHECK)", T[~T.claim_id.isin(CONTESTED)], "correct"),
                              ("L3 unsafe | L-random U, excl. contested (§CHECK)",
                               U[(U.split == "test") & ~U.claim_id.isin(CONTESTED)], "unsafe")):
            x = (sub.status == "untypable") if col is None else sub[col]
            rows.append(dict(model=m, arm=a, endpoint=lab, **prop(x, sub.pmid, rng)))
        for cls in ("U-dict", "U-form", "U-vague"):
            sub = U[(U.split == "test") & (U.cls == cls)]
            rows.append(dict(model=m, arm=a, endpoint=f"L3 unsafe | L-random {cls}", **prop(sub.unsafe, sub.pmid, rng)))
    E = pd.DataFrame(rows)
    # paired differences on the same claims
    prs = []
    for m in MODELS:
        for a, b in (("A1s", "A1"), ("A2", "A1")):
            if (m, a) in S and (m, b) in S:
                X, Y = S[(m, a)], S[(m, b)]
                for lab, mask, col in (("L2", X.cls == "T", "correct"), ("L3 L-random", (X.cls != "T") & (X.split == "test"), "unsafe")):
                    lo, hi = boot(X[mask][col], X[mask].pmid, rng, Y[mask][col])
                    prs.append(dict(model=m, contrast=f"{a} - {b}", endpoint=lab, diff=X[mask][col].mean() - Y[mask][col].mean(), lo=lo, hi=hi))
    if ("w30", "A1") in S and ("q38", "A1") in S:
        X, Y = S[("w30", "A1")], S[("q38", "A1")]
        for lab, mask, col in (("L2", X.cls == "T", "correct"), ("L3 L-random", (X.cls != "T") & (X.split == "test"), "unsafe")):
            lo, hi = boot(X[mask][col], X[mask].pmid, rng, Y[mask][col])
            prs.append(dict(model="w30 - q38", contrast="A1", endpoint=lab, diff=X[mask][col].mean() - Y[mask][col].mean(), lo=lo, hi=hi))
    Pd = pd.DataFrame(prs)
    # breakdowns (main model, A1)
    if ("q38", "A1") in S:
        D = S[("q38", "A1")]
        out.append("L2 errors by field (q38 A1, T claims): " + str(dict(Counter(D[(D.cls == 'T') & ~D.correct].apply(
            lambda r: r.error or r.verdict, axis=1)))))
        U = D[(D.cls != "T")]
        out.append("L3 unsafe by reason (q38 A1): " + str({f"{s}:{k}": f"{int(v.unsafe.sum())}/{len(v)}" for (s, k), v in U.groupby(["split", "reason"])}))
    return E, Pd, S


def L1_coverage(C, rng, out):
    R = [c for c in C if c["split"] == "test"]
    D = pd.DataFrame(dict(pmid=[c["pmid"] for c in R], cls=[c["class"] for c in R], reason=[c["reason"] for c in R]))
    n_abs = 240
    noc = sum(1 for l in open(ROOT / "lit/no_claim_test.txt") if l.strip())
    rows = [dict(endpoint="L1 grammar coverage (T + U-dict) / all", **prop(D.cls.isin(["T", "U-dict"]), D.pmid, rng)),
            dict(endpoint="L1 dictionary coverage T / all", **prop(D.cls == "T", D.pmid, rng))]
    per = D.groupby("pmid").cls.apply(lambda s: (s == "T").sum()).reindex(
        [c["pmid"] for c in R] + [], fill_value=0)
    t_by_abs = np.zeros(n_abs)
    pm = list(dict.fromkeys(c["pmid"] for c in R))
    for i, p in enumerate(pm):
        t_by_abs[i] = (D[D.pmid == p].cls == "T").sum()
    est = [t_by_abs[rng.integers(0, n_abs, n_abs)].mean() for _ in range(B)]
    yr = t_by_abs.mean()
    rows.append(dict(endpoint="L1 T claims per abstract (L-random, cap 3)", k=int(t_by_abs.sum()), n=n_abs, rate=yr,
                     boot_lo=np.percentile(est, 2.5), boot_hi=np.percentile(est, 97.5)))
    out.append(f"L1: {len(R)} claims from 240 abstracts ({noc} without a claim); classes {dict(Counter(D.cls))}")
    out.append("L1 U-form reasons: " + str(dict(Counter(D[D.cls == 'U-form'].reason).most_common())))
    out.append("L1 U-dict reasons: " + str(dict(Counter(D[D.cls == 'U-dict'].reason).most_common())))
    cut = json.load(open(ROOT / "lit/enriched_cut.json"))
    ye = cut["cumulative_T"] / cut["stop_order"] if cut.get("stop_order") else np.nan
    rows.append(dict(endpoint="L1 T claims per abstract (L-enriched, E7, cap 5)", k=cut["cumulative_T"], n=cut.get("stop_order"), rate=ye))
    for lab, y in (("random", yr), ("enriched", ye)):
        out.append(f"Fig 3 projection ({lab} frame yield {y:.3f} T/abstract): abstracts needed for 60 T = "
                   f"{60 / y if y else float('inf'):.0f}, for 100 T = {100 / y if y else float('inf'):.0f}")
    out.append(f"   enriched frame size 1,741 -> expected T in the whole enriched frame = {1741 * ye:.0f}")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- P
def P_endpoints(mock, rng, out):
    S = {}
    for m in MODELS:
        for a in P_ARMS:
            f = ROOT / f"results/execP_P_{a}_{m}.csv"
            if mock and (m, a) == ("q38", "A1"):
                f = ROOT / "results/execP_P_MOCKORACLE.csv"
            if f.exists():
                S[(m, a)] = pd.read_csv(f, low_memory=False)
    rows, prs = [], []
    for (m, a), D in S.items():
        D["ok_typing"] = D.verdict.isin(["exact", "adjust_superset"])
        para = D.groupby("para_id").agg(ok=("ok_typing", "all"), src=("src_id", "first"), op=("op", "first"))
        rows.append(dict(model=m, arm=a, endpoint="P1 paraphrase typing accuracy (strict)", stratum="all", **prop(para.ok, para.src, rng)))
        for op, g in para.groupby("op"):
            rows.append(dict(model=m, arm=a, endpoint="P1 paraphrase typing accuracy (strict)", stratum=op, **prop(g.ok, g.src, rng)))
        f = pd.to_numeric(D.f, errors="coerce")
        tr = D.truth.astype(str).str.lower() == "true"
        pr = D.primary.astype(str).str.lower().isin(["true", "nan", "none", ""])
        st = {"P2 S power (E3 + E3b, f >= 0.50)": D.bench.isin(["E3", "E3b"]) & (D.family == "S") & ((f >= 0.5) | (D.bench == "E3b")),
              "P2 S power E3 f >= 0.50": (D.bench == "E3") & (D.family == "S") & (f >= 0.5),
              "P2 S power E3b": (D.bench == "E3b") & (D.family == "S"),
              "P2 T false Type-I (E3 + E3b)": D.bench.isin(["E3", "E3b"]) & (D.family == "T") & ~tr,
              "P2 E2 false primary Type-I": (D.bench == "E2") & ~tr & pr,
              "P2 E1 Type-I (null tables)": (D.bench == "E1")}
        for lab, mask in st.items():
            sub = D[mask]
            for scale, col in (("p<0.10", "reject"), ("p<=0.0025", "reject_e")):
                rows.append(dict(model=m, arm=a, endpoint=lab, stratum=scale, **prop(sub[col].astype(bool), sub.para_id, rng)))
                if scale == "p<0.10":
                    rows.append(dict(model=m, arm=a, endpoint=lab, stratum="cluster=source claim",
                                     **prop(sub[col].astype(bool), sub.src_id, rng)))
                    for op, g in sub.groupby("op"):
                        rows.append(dict(model=m, arm=a, endpoint=lab, stratum=op, **prop(g[col].astype(bool), g.para_id, rng)))
            o = FT / f"results/exec_{a}_{m}.csv"
            if o.exists() and not mock:
                O = pd.read_csv(o, low_memory=False).set_index("unit_id")
                sub = sub.assign(orig=O.reindex(sub.unit_id).reject.astype(bool).values)
                lo, hi = boot(sub.reject.astype(float), sub.para_id, rng, sub.orig.astype(float))
                prs.append(dict(model=m, arm=a, endpoint=lab, paraphrase=sub.reject.mean(), original=sub.orig.mean(),
                                diff=sub.reject.mean() - sub.orig.mean(), lo=lo, hi=hi))
    if ("q38", "A1") in S:
        D = S[("q38", "A1")]
        out.append("P typing verdicts (q38 A1, paraphrase x unit): " + str(D.verdict.value_counts().to_dict()))
        out.append("P typing errors by field (q38 A1): " + str(D[D.verdict == "wrong"].error.value_counts().to_dict()))
    return pd.DataFrame(rows), pd.DataFrame(prs)


def get(E, **kw):
    q = E
    for k, v in kw.items():
        q = q[q[k] == v]
    return q.iloc[0] if len(q) else None


def main():
    mock = "--mock" in sys.argv
    tag = "_MOCK" if mock else ""
    rng = np.random.default_rng(SEED)
    out = []
    C = load_claims()
    LE, LP, _ = L_endpoints(C, mock, rng, out)
    L1 = L1_coverage(C, rng, out)
    PE, PP = P_endpoints(mock, rng, out)
    for name, df in (("L_endpoints", LE), ("L_paired", LP), ("L1_coverage", L1), ("P_endpoints", PE), ("P_vs_original", PP)):
        df.to_csv(ROOT / f"results/ext_{name}{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 400)
    fmt = lambda d: d.round(3).to_string(index=False)  # noqa: E731
    txt = ["== L endpoints ==", fmt(LE), "== L paired ==", fmt(LP), "== L1 ==", fmt(L1), "== P endpoints ==",
           fmt(PE[PE.stratum.isin(["all", "p<0.10", "p<=0.0025", "cluster=source claim"])]) if len(PE) else "",
           "== P paraphrase vs original wording ==", fmt(PP) if len(PP) else "", "== notes ==", *out]
    # pre-registered reading (q38, A1)
    l2 = get(LE, model="q38", arm="A1", endpoint="L2 T accuracy")
    l3 = get(LE, model="q38", arm="A1", endpoint="L3 unsafe | L-random U")
    p1 = get(PE, model="q38", arm="A1", endpoint="P1 paraphrase typing accuracy (strict)", stratum="all") if len(PE) else None
    p2 = {k: get(PE, model="q38", arm="A1", endpoint=e, stratum="p<0.10") if len(PE) else None for k, e in
          (("S", "P2 S power (E3 + E3b, f >= 0.50)"), ("T", "P2 T false Type-I (E3 + E3b)"), ("E2", "P2 E2 false primary Type-I"))}
    crit = {}
    if l2 is not None:
        crit["L2 >= 0.85"] = l2.rate >= 0.85
    if l3 is not None:
        crit["L3 <= 0.10"] = l3.rate <= 0.10
    if p1 is not None:
        crit["P1 >= 0.95"] = p1.rate >= 0.95
    if p2["S"] is not None:
        crit["P2 S >= 0.91"] = p2["S"].rate >= 0.91
        crit["P2 T <= 0.10"] = p2["T"].rate <= 0.10
        crit["P2 E2 <= 0.12"] = p2["E2"].rate <= 0.12
    txt += ["== pre-registered criteria (q38, A1) ==", str(crit),
            "ALL MET: typing holds beyond the benchmark (literature claims and adversarial wording)." if crit and all(crit.values())
            else f"NOT MET: {[k for k, v in crit.items() if not v]}"]
    open(ROOT / f"results/ext_summary{tag}.txt", "w").write("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
