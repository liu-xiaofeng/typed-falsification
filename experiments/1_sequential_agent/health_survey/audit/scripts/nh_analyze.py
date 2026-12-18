#!/usr/bin/env python3
"""NH-AUDIT frozen analysis (prereg §6, §9, §12 D3). Reads extraction, typing, execution and POPPER outputs; writes
results/NH_audit_summary.txt (aggregates) and results/NH_audit_supplement.tsv (per paper, neutral wording only:
"reproduced / not reproduced under specification B|C"; never "false"). Retracted papers are never included.
Definitions (fixed):
  frame      = eligible-frame papers (continuous NHANES, not retracted) = 335; a paper without a valid Qwen extraction
               counts as not testable.
  exec set   = frame papers with prescreen class executable_standard and no mortality / mixture extraction flag.
  testable   = >= 1 atomic claim and every atomic claim class T and compiled.
  executed   = testable, in the exec set, and every atomic plan of the paper returned status ok in the R executor.
  reproduced (b) = executed and every atomic claim one-sided p < 0.025 (intersection-union over atomic claims).
  survives (c)   = executed under C; paper p = max two-sided p over atomic claims; Benjamini-Hochberg q = 0.05 across
                   all executed papers; survives = BH-significant AND every atomic estimate in the claimed direction.
  POPPER supported = res True in the sequential POPPER output (1 seed).
  Primary grammar: --xg2 met -> extended, not_met -> original (D3, fixed 2026-11-19 17:04).
Statistics: Clopper-Pearson 95% CIs; paired differences: paired bootstrap 95% CI (10,000 resamples, seed 20261119) +
exact McNemar; agreement: Cohen's kappa. Readings R1-R3 as prereg §9.
usage: nh_analyze.py --xg2 met|not_met [--root experiments/1_sequential_agent/health_survey/audit] [--model q38] [--agree-model gemma4]"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--xg2", choices=["met", "not_met"], required=True)
ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
ap.add_argument("--model", default="q38")
ap.add_argument("--agree-model", default="gemma4")
a = ap.parse_args()
R = Path(a.root)
PRIMARY = "extended" if a.xg2 == "met" else "original"


def cp(k, n):
    if n == 0:
        return (float("nan"),) * 3
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return k / n, lo, hi


def fmt(k, n):
    p, lo, hi = cp(k, n)
    return f"{k}/{n} = {p:.3f} [{lo:.3f}, {hi:.3f}]" if n else f"0/0"


def boot_diff(x, y, B=10000, seed=20261119):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (B, len(x)))
    d = x[idx].mean(1) - y[idx].mean(1)
    return float(x.mean() - y.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def mcnemar(x, y):
    b = int(sum(1 for i, j in zip(x, y) if i and not j))
    c = int(sum(1 for i, j in zip(x, y) if j and not i))
    return b, c, (float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0)


def kappa(x, y):
    x, y = list(x), list(y)
    n = len(x)
    if n == 0:
        return float("nan")
    cats = sorted(set(x) | set(y), key=str)
    po = sum(i == j for i, j in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def bh(ps, q=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m, k_max = len(ps), 0
    for r, i in enumerate(order, 1):
        if ps[i] <= q * r / m:
            k_max = r
    sig = [False] * m
    for r, i in enumerate(order, 1):
        sig[i] = r <= k_max
    return sig


pre = {json.loads(x)["paper_id"]: json.loads(x) for x in open(R / "corpus/nh_prescreen.jsonl")}
corpus = {json.loads(x)["paper_id"]: json.loads(x) for x in open(R / "corpus/nh_corpus.jsonl")}
frame = sorted(p for p, v in pre.items() if v["prescreen_class"] not in ("not_continuous_nhanes", "retracted"))


def load_dir(d):
    out = {}
    d = R / d
    if d.exists():
        for f in d.glob("*.json"):
            r = json.load(open(f))
            out[r.get("paper_id") or r.get("unit_id")] = r
    return out


ext = {k: v for k, v in load_dir(f"runs/extract_{a.model}").items() if v.get("extraction") and not v.get("errors")}
ext_g = {k: v for k, v in load_dir(f"runs/extract_{a.agree_model}").items() if v.get("extraction") and not v.get("errors")}
exec_set = [p for p in frame if p in ext and pre[p]["prescreen_class"] == "executable_standard"
            and not ext[p]["extraction"]["flags"].get("mortality") and not ext[p]["extraction"]["flags"].get("mixture")]


def typing_status(arm, model):
    T = load_dir(f"runs/typing_{arm}_{model}")
    st, cls4 = {}, {}
    for p in frame:
        r = T.get(p)
        if r is None:
            st[p], cls4[p] = False, "none"
            continue
        ch = r["final"]["checks"]
        st[p] = bool(ch) and all(c["class"] == "T" and c["ok"] for c in ch)
        cls4[p] = "T" if st[p] else next((c["class"] for c in ch if c["class"] != "T"), "T-invalid")
    return st, cls4


def exec_status(arm, model, variant):
    d = R / "runs" / f"exec_{arm}_{model}_{variant}"
    plans, res = {}, {}
    if (d / "plans.jsonl").exists():
        for x in open(d / "plans.jsonl"):
            p = json.loads(x)
            plans.setdefault(p["paper_id"], []).append(p["plan_id"])
    if (d / "results.jsonl").exists():
        for x in open(d / "results.jsonl"):
            r = json.loads(x)
            res[r["plan_id"]] = r
    out = {}
    for pid, ids in plans.items():
        rs = [res.get(i) for i in ids]
        if not all(r and r.get("status") == "ok" for r in rs):
            out[pid] = {"executed": False}
            continue
        out[pid] = {"executed": True, "p_one": [r["p_one"] for r in rs], "p_two": [r.get("p_two") for r in rs],
                    "stat": [r.get("stat") for r in rs], "n": [r.get("n") for r in rs]}
    return out


L = []
L.append(f"NH-AUDIT summary (descriptive; no ground truth). Primary grammar: {PRIMARY} (XG-2 {a.xg2}, D3).")
L.append(f"frame {len(frame)} papers; valid Qwen extractions {sum(p in ext for p in frame)}; exec set {len(exec_set)}")
supp = {p: {"paper_id": p, "pmid": corpus[p]["pmid"], "year": corpus[p]["year"]} for p in frame}
for arm in ("original", "extended"):
    st, c4 = typing_status(arm, a.model)
    stg, c4g = typing_status(arm, a.agree_model)
    tag = " (PRIMARY)" if arm == PRIMARY else ""
    L.append(f"\n[a] testable as written - grammar {arm}{tag}, typer {a.model}")
    L.append(f"  frame: {fmt(sum(st[p] for p in frame), len(frame))}")
    L.append(f"  exec set: {fmt(sum(st[p] for p in exec_set), len(exec_set))}")
    for cat in sorted({pre[p]['prescreen_class'] for p in frame}):
        ps = [p for p in frame if pre[p]["prescreen_class"] == cat]
        L.append(f"    category {cat}: {fmt(sum(st[p] for p in ps), len(ps))}")
    both = [p for p in frame if c4g[p] != "none" and c4[p] != "none"]
    L.append(f"  agreement {a.model} vs {a.agree_model} (n {len(both)}): kappa T/U {kappa([st[p] for p in both], [stg[p] for p in both]):.3f}; "
             f"kappa 4-class {kappa([c4[p] for p in both], [c4g[p] for p in both]):.3f}")
    for p in frame:
        supp[p][f"testable_{arm}"] = "testable as written" if st[p] else "not testable as written"
    if arm != PRIMARY:
        continue
    eb, ec = exec_status(arm, a.model, "b"), exec_status(arm, a.model, "c")
    ebu, ecu = exec_status(arm, a.model, "b_unw"), exec_status(arm, a.model, "c_unw")
    ex = [p for p in exec_set if st[p] and eb.get(p, {}).get("executed") and ec.get(p, {}).get("executed")]
    L.append(f"\n[b,c] executed papers (all atomic plans ok under B and C): {len(ex)} of {sum(st[p] for p in exec_set)} testable exec-set papers")
    rep_b = {p: all(x < 0.025 for x in eb[p]["p_one"]) for p in ex}
    pc = [max(x if x is not None else 1.0 for x in ec[p]["p_two"]) for p in ex]
    sig = bh(pc)
    surv_c = {p: bool(s) and all((t or 0) > 0 for t in ec[p]["stat"]) for p, s in zip(ex, sig)}
    L.append(f"  (b) reproduced as written (spec B): {fmt(sum(rep_b.values()), len(ex))}")
    lst = [p for p in ex if ext[p]['extraction']['primary_claim']['covariates']['status'] in ('listed', 'partially_listed')]
    L.append(f"      subset with covariates listed in the abstract: {fmt(sum(rep_b[p] for p in lst), len(lst))}")
    L.append(f"  (c) survives M0 adjustment + BH q 0.05 (spec C): {fmt(sum(surv_c.values()), len(ex))}")
    if ex:
        d, lo, hi = boot_diff([rep_b[p] for p in ex], [surv_c[p] for p in ex])
        b_, c_, pm = mcnemar([rep_b[p] for p in ex], [surv_c[p] for p in ex])
        L.append(f"  (b) - (c) = {d:.3f} [{lo:.3f}, {hi:.3f}] (paired bootstrap); McNemar b {b_}, c {c_}, p {pm:.4g}")
        L.append(f"  R1 {'MET' if d >= 0.10 and lo > 0 else 'not met'}: >= 0.10 with CI excluding 0")
    for lab, E in (("B unweighted", ebu), ("C unweighted", ecu)):
        ok = [p for p in ex if E.get(p, {}).get("executed")]
        if lab.startswith("B"):
            L.append(f"  sensitivity {lab}: reproduced {fmt(sum(all(x < 0.025 for x in E[p]['p_one']) for p in ok), len(ok))}")
        else:
            pcu = [max(x if x is not None else 1.0 for x in E[p]["p_two"]) for p in ok]
            sg = bh(pcu)
            L.append(f"  sensitivity {lab}: survives {fmt(sum(bool(s) and all((t or 0) > 0 for t in E[p]['stat']) for p, s in zip(ok, sg)), len(ok))}")
    # (d) POPPER
    P = {}
    dpp = R / "results" / f"nh_pp_{a.model}"
    if dpp.exists():
        for f in dpp.glob("*_s1.json"):
            r = json.load(open(f))
            P[r["paper_id"]] = bool(r.get("res")) and not r.get("error")
    both = [p for p in ex if p in P]
    L.append(f"\n[d] sequential POPPER ({a.model}, 1 seed) on executed papers with a POPPER result: n {len(both)}")
    if both:
        L.append(f"  POPPER supported: {fmt(sum(P[p] for p in both), len(both))}")
        k = sum(P[p] and not surv_c[p] for p in both)
        L.append(f"  P(POPPER supports AND typed C does not): {fmt(k, len(both))}")
        d, lo, hi = boot_diff([P[p] for p in both], [surv_c[p] for p in both])
        L.append(f"  POPPER - typed C = {d:.3f} [{lo:.3f}, {hi:.3f}]; kappa vs B {kappa([P[p] for p in both], [rep_b[p] for p in both]):.3f}, "
                 f"vs C {kappa([P[p] for p in both], [surv_c[p] for p in both]):.3f}; McNemar vs C p {mcnemar([P[p] for p in both], [surv_c[p] for p in both])[2]:.4g}")
        _, lo_k, _ = cp(k, len(both))
        L.append(f"  R2 {'MET' if k / len(both) >= 0.10 and lo_k > 0 else 'not met'}: >= 0.10 with CI excluding 0")
    # (e) sample size agreement
    nn = [(p, ext[p]["extraction"].get("n_analysed"), max(eb[p]["n"])) for p in ex if ext[p]["extraction"].get("n_analysed")]
    k = sum(1 for _, r_, o in nn if r_ and abs(o - r_) <= 0.10 * r_)
    L.append(f"\n[e] our analysed n within +-10% of the reported n (spec B, largest atomic test): {fmt(k, len(nn))}")
    cov_ext = sum(st[p] for p in frame) / len(frame)
    L.append(f"\nR3 {'MET' if cov_ext < 0.50 else 'not met'}: testable-as-written (primary grammar, frame) < 0.50")
    for p in frame:
        if p in ex:
            supp[p]["spec_B"] = "reproduced under specification B" if rep_b[p] else "not reproduced under specification B"
            supp[p]["spec_C"] = "reproduced under specification C" if surv_c[p] else "not reproduced under specification C"
        if p in P:
            supp[p]["popper"] = "supported by sequential POPPER" if P[p] else "not supported by sequential POPPER"
# extraction agreement (D6)
both = [p for p in frame if p in ext and p in ext_g]
if both:
    def f_(r, k):
        pc = r["extraction"]["primary_claim"]
        return {"direction": pc["direction"], "exp_coding": pc["exposure"]["coding"], "subgroup": bool(pc["subgroup_restriction"]),
                "out_coding": pc["outcome"]["coding"]}[k]
    L.append(f"\n[extraction agreement {a.model} vs {a.agree_model}, n {len(both)}]: " + ", ".join(
        f"{k} kappa {kappa([f_(ext[p], k) for p in both], [f_(ext_g[p], k) for p in both]):.3f}"
        for k in ("direction", "exp_coding", "out_coding", "subgroup")))
out = R / "results"
out.mkdir(exist_ok=True)
(out / "NH_audit_summary.txt").write_text("\n".join(L) + "\n")
cols = ["paper_id", "pmid", "year", "testable_original", "testable_extended", "spec_B", "spec_C", "popper"]
with open(out / "NH_audit_supplement.tsv", "w") as f:
    f.write("\t".join(cols) + "\n")
    for p in frame:
        f.write("\t".join(str(supp[p].get(c, "")) for c in cols) + "\n")
print("\n".join(L))
