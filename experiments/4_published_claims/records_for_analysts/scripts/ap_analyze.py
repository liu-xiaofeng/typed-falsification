#!/usr/bin/env python3
"""experiments/4_published_claims/records_for_analysts (A+) analysis (PLAN.md measures 1-4). Inputs: analyst results (results/ap_<C>_<model>/<claim>.json: parsed final
JSON and verdict), the original analysis per claim from S1 (experiments/4_published_claims/full_text_analyses/results/gold_claims.csv consensus transcription and
experiments/4_published_claims/full_text_analyses/runs/GOLD_A1c_gemini_fw records; experiments/4_published_claims/full_text_analyses/results/retest_original_claims.csv verdicts). Aggregates only: the analysts' free
text is reduced to harmonised column names inside this script and never printed.
  1 faithfulness (executable originals): outcome variable, exposure variable (role-agnostic: both original variables named
    among the analyst's outcome/exposure columns), adjustment set (equal sets of harmonised covariate columns), population
    (original restriction level named in the analyst's population text; no restriction -> no diagnosis/amyloid level named);
    element score = mean of the three (variables, adjustment set, population; f_out is an alias of f_vars).
  2 between-analyst disagreement per claim x condition: distinct variable sets and verdict split across the six analysts.
  3 explicit limits (originals not executable with the harmonised columns): tested_as_original 'partly'/'no' versus 'yes'.
  4 verdict agreement with the original-analysis re-test (executable and testable originals).
C versus A (primary) and C versus B: per-claim means over the six analysts, paired bootstrap over claims (B 2000, seed
20261217). Writes results/ap_claims.csv, results/ap_summary.txt."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

AP = Path(__file__).resolve().parents[1]
P3 = AP.parents[2]
KEYS = ["q38", "q4_35b", "gemma4", "g4_26b", "g4_e4b", "glimmer"]
CONDS = ["A", "B", "C"]
COLS = [c["name"] for c in json.load(open(P3 / "experiments/4_published_claims/imaging_audit/grammar/fig3_columns.json"))["columns"] if c["name"] != "person_code"]
CRX = re.compile(r"\b(" + "|".join(sorted(map(re.escape, COLS), key=len, reverse=True)) + r")\b")
LEVELS = ["CN", "MCI", "Dementia", "amyloid-positive", "amyloid positive", "amyloid_positive", "amyloid-negative",
          "amyloid negative", "amyloid_negative", "APOE4 carrier", "e4 carrier", "apoe4_carrier"]


def cols(x):
    if isinstance(x, list):
        x = " ".join(map(str, x))
    return set(CRX.findall(str(x or "")))


def orig_elements(cid, keys):
    run = json.load(open(P3 / f"experiments/4_published_claims/full_text_analyses/runs/GOLD_A1c_gemini_fw/{cid}.json"))
    import sys
    sys.path.insert(0, str(P3 / "experiments/4_published_claims/literature_typing/scripts")); sys.path.insert(0, str(P3 / "typed_falsification/scripts"))
    import lit_gold as lg
    from typed_core import compile_record, spec_key
    out = []
    for a in lg.expand(run["record"]):
        if spec_key(compile_record(a, "A1", lg.COLUMNS)) not in keys:
            continue
        ex, oc, po = a.get("exposure") or {}, a.get("outcome") or {}, a.get("population") or {}
        ev = ex.get("column") or json.dumps(ex.get("group") or "")
        out.append(dict(vars={v for v in (ev, oc.get("column")) if v in COLS} | cols(json.dumps(ex.get("group") or "")),
                        adjust=set(a.get("adjust") or []), pop=po.get("level") or po.get("subgroup") or po.get("value")))
    return out


def pop_match(text, level):
    t = str(text or "").lower()
    named = [l for l in LEVELS if l.lower() in t]
    if level is None:
        return not named
    return str(level).lower().replace("_", " ") in t.replace("_", " ") or str(level).lower() in t


gc = pd.read_csv(P3 / "experiments/4_published_claims/full_text_analyses/results/gold_claims.csv")
rt = pd.read_csv(P3 / "experiments/4_published_claims/full_text_analyses/results/retest_original_claims.csv") if (P3 / "experiments/4_published_claims/full_text_analyses/results/retest_original_claims.csv").exists() else None
orig = {r.claim_id: orig_elements(r.claim_id, set(json.loads(r.orig_keys))) for r in gc[gc.consensus == "executable"].itertuples()}
rows = []
for k in KEYS:
    for c in CONDS:
        for l in open(AP / f"results/ap_{c}_{k}/jobs.jsonl"):
            j = json.loads(l)
            f = Path(j["out_json"])
            if not f.exists():
                continue
            d = json.load(open(f))
            p = d.get("parsed") or {}
            cid = j["claim_id"]
            row = dict(claim_id=cid, model=k, cond=c, parsed=bool(d.get("parsed")), res=bool(d.get("res")),
                       tao=str(p.get("tested_as_original", "")).strip().lower()[:6])
            av = cols(p.get("outcome")) | cols(p.get("exposure_or_groups"))
            row["varset"] = ",".join(sorted(av))
            if cid in orig and orig[cid] and row["parsed"]:
                best = None
                for o in orig[cid]:
                    s = dict(f_vars=o["vars"] <= av and bool(o["vars"]), f_adj=o["adjust"] == cols(p.get("covariates")),
                             f_pop=pop_match(p.get("population"), o["pop"]))
                    s["f_out"] = s["f_vars"]
                    s["score"] = np.mean([s["f_vars"], s["f_adj"], s["f_pop"]])
                    best = s if best is None or s["score"] > best["score"] else best
                row.update(best)
            rows.append(row)
R = pd.DataFrame(rows)
R.to_csv(AP / "results/ap_runs.csv", index=False)
rng = np.random.default_rng(20261217)


def paired(a, b, name, L):
    m = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if not len(m):
        L.append(f"  {name}: no paired claims"); return
    d = (m.a - m.b).to_numpy()
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    L.append(f"  {name}: {m.a.mean():.3f} vs {m.b.mean():.3f}, difference {d.mean():+.3f} "
             f"[{np.quantile(bs, .025):+.3f}, {np.quantile(bs, .975):+.3f}] over {len(m)} claims")


L = [f"A+ runs {len(R)}; parsed {int(R.parsed.sum())}; per condition {R.groupby('cond').size().to_dict()}"]
ex = R[R.claim_id.isin(orig) & R.parsed]
L.append("1 faithfulness (executable originals; per-claim mean over analysts):")
for m in ("score", "f_vars", "f_adj", "f_pop"):
    per = ex.groupby(["claim_id", "cond"])[m].mean().unstack()
    L.append(f" {m}: " + ", ".join(f"{c} {per[c].mean():.3f}" for c in CONDS if c in per))
    if "C" in per:
        paired(per["C"], per["A"], f"{m} C vs A", L); paired(per["C"], per["B"], f"{m} C vs B", L)
L.append("2 between-analyst disagreement (per claim x condition over six analysts):")
g = R[R.parsed].groupby(["claim_id", "cond"])
nv = g.varset.nunique().unstack(); vs = g.res.agg(lambda x: 0 < x.mean() < 1).unstack().astype(float)
L.append(" distinct variable sets: " + ", ".join(f"{c} {nv[c].mean():.2f}" for c in CONDS if c in nv))
L.append(" verdict split: " + ", ".join(f"{c} {vs[c].mean():.3f}" for c in CONDS if c in vs))
if "C" in nv:
    paired(nv["C"], nv["A"], "distinct variable sets C vs A", L); paired(nv["C"], nv["B"], "distinct variable sets C vs B", L)
    paired(vs["C"], vs["A"], "verdict split C vs A", L); paired(vs["C"], vs["B"], "verdict split C vs B", L)
ne = set(gc[gc.consensus == "not executable"].claim_id)
L.append(f"3 explicit limits ({len(ne)} originals not executable with the harmonised columns):")
z = R[R.claim_id.isin(ne) & R.parsed].copy()
z["explicit"] = z.tao.isin(["partly", "no"]).astype(float)
per = z.groupby(["claim_id", "cond"]).explicit.mean().unstack()
L.append(" share partly/no: " + ", ".join(f"{c} {per[c].mean():.3f}" for c in CONDS if c in per))
if "C" in per:
    paired(per["C"], per["A"], "explicit C vs A", L); paired(per["C"], per["B"], "explicit C vs B", L)
if rt is not None:
    ok = rt[rt.orig_testable].set_index("claim_id").disc_orig_ebh.astype(bool)
    w = R[R.claim_id.isin(ok.index) & R.parsed].copy()
    w["agree"] = (w.res == w.claim_id.map(ok)).astype(float)
    per = w.groupby(["claim_id", "cond"]).agree.mean().unstack()
    L.append(f"4 verdict agreement with the original-analysis re-test ({len(ok)} claims): "
             + ", ".join(f"{c} {per[c].mean():.3f}" for c in CONDS if c in per))
    if "C" in per:
        paired(per["C"], per["A"], "agreement C vs A", L); paired(per["C"], per["B"], "agreement C vs B", L)
L.append("per model faithfulness score (mean over claims): " + "; ".join(
    f"{k} " + "/".join(f"{ex[(ex.model == k) & (ex.cond == c)].score.mean():.2f}" for c in CONDS) for k in KEYS))
(AP / "results/ap_summary.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
