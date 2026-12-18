#!/usr/bin/env python3
"""NH-AUDIT executor, Python side (§8b; §16 O2). For every paper of the primary execution set whose primary claim is
testable as written (all atomic claims class T and compiled), each atomic typed record is compiled again on the same
dictionary, its columns are collected, a MINIMAL analysis table is built (lib/nh_table: only the files that hold the
used variables -> the weight of the most restrictive subsample among THOSE files), converted to the typed view
(lib/nh_typedview), XG row-wise derive steps applied, and a plan + CSV are written for scripts/nh_svy_execute.R.
Variants: b = typed adjust U Z_auth (abstract covariates, lib/nh_covariates); c = b U M0 (prereg §7);
          --unweighted = sensitivity (same plan, R uses equal weights / no design).
Rules: M0 element dropped if it is the exposure / outcome / a component of a derived exposure or outcome, constant among
the analysis rows (domain with outcome and exposure observed), or > 20% missing there. Kinds without adjustment (level, trend, rank_groups, rank_columns) are run
unadjusted in every variant. Aggregate 'derive' steps (group_mean/count/proportion) are not supported under a survey
design -> status not_supported. Nothing is printed except counts.
usage: nh_execute.py --typing runs/typing_extended_q38 --variant b|c [--unweighted] [--extraction runs/extract_q38]
       [--only NH001,...] [--plans-only]    then: Rscript scripts/nh_svy_execute.R <plans.jsonl> <results.jsonl>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

AUD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUD / "typed"))
sys.path.insert(0, str(AUD / "lib"))
sys.path.insert(0, str(AUD / "scripts"))
import typed_core_db as tc_orig  # noqa: E402
import typed_core_xg as tc_xg  # noqa: E402
import nh_covariates as COV  # noqa: E402
import nh_derive as D  # noqa: E402
import nh_paper as NP  # noqa: E402
import nh_table as T  # noqa: E402
import nh_typedview as TV  # noqa: E402
from nh_type import build_units, load_extractions  # noqa: E402

M0_NUM = ["RIDAGEYR", "age_sq", "pir", "pir_missing"]
M0_CAT = ["RIAGENDR", "RIDRETH1", "education3", "smoking_status", "cycle"]
NO_ADJ_KINDS = ("level", "trend", "rank_groups", "rank_columns")
BUILDER_COLS = {"marital", "crp", "cycle"}


def components(col):
    """raw inputs of a derived column (for the M0 removal rule)"""
    if col in D.DERIVED:
        return {a for r in D.DERIVED[col][1] for a in r.split("|")}
    return {col}


def used_columns(spec):
    cols = set()
    for key in ("y", "time", "cluster"):
        if spec.get(key):
            cols.add(spec[key])
    for t in spec.get("x", []) + spec.get("focal", []) + spec.get("competitors", []):
        if isinstance(t, (list, tuple)):
            cols.add(t[1].split("=", 1)[0])
        elif isinstance(t, str):
            cols.add(t)
    for g in (spec.get("population"), spec.get("modifier")):
        if g:
            cols.add(g[0].split("=", 1)[0])
    for a in spec.get("adjust", []):
        cols.add(a)
    if spec.get("condition"):
        cols.add(spec["condition"][1])
    if spec.get("window"):
        cols.add(spec["window"][0])
    for b in spec.get("by", []) or []:
        cols.add(b)
    derived_names = set()
    for s in spec.get("derive") or []:
        derived_names.add(s["name"])
        for a in s.get("args", []) + s.get("by", []) + ([s["column"]] if s.get("column") else []):
            cols.add(a)
    return cols - derived_names


def indicator(tv, base):
    c, lv = base.split("=", 1)
    s = tv[c]
    return pd.Series(np.where(s.notna(), s.astype(str).eq(lv).astype(float), np.nan), index=tv.index)


def cond_ind(tv, cond):
    kind, col, v = cond
    x = tv[col]
    if kind == "level":
        if isinstance(v, float):
            xx = pd.to_numeric(x, errors="coerce")
            return pd.Series(np.where(xx.notna(), (xx == v).astype(float), np.nan), index=tv.index)
        return pd.Series(np.where(x.notna(), x.astype(str).eq(v).astype(float), np.nan), index=tv.index)
    xx = pd.to_numeric(x, errors="coerce")
    return pd.Series(np.where(xx.notna(), ((xx > v) if kind == "above" else (xx < v)).astype(float), np.nan),
                     index=tv.index)


def term_values(tv, term):
    return indicator(tv, term[1]) if term[0] == "grp" else pd.to_numeric(tv[term[1]], errors="coerce")


def make_plan(spec, tv, base_cols, adjust, plan_id, csv_path, unweighted):
    """-> plan dict (written as JSON) and the CSV frame; tv already holds design columns + domain 'dom'."""
    k = spec["kind"]
    out = tv[["SDMVSTRA", "SDMVPSU", "wt_final", "dom"]].copy()
    plan = {"plan_id": plan_id, "csv": str(csv_path), "kind": k, "unweighted": bool(unweighted)}
    y_mode = spec.get("y_mode", "numeric")
    if spec.get("y") and k not in ("rank_columns",):
        if y_mode == "level_vs":
            yy = tv[spec["y"]]
            keep = yy.isin([spec["level"]] + spec["versus"])
            out["y"] = np.where(keep, yy.eq(spec["level"]).astype(float), np.nan)
        else:
            out["y"] = pd.to_numeric(tv[spec["y"]], errors="coerce")
    plan["family"] = "quasibinomial" if y_mode in ("binary", "level_vs") else "gaussian"
    if k in ("slope", "contrast", "interaction", "equivalence"):
        for i, t in enumerate(spec["x"]):
            out[f"x{i}"] = term_values(tv, t)
        plan["x"] = [f"x{i}" for i in range(len(spec["x"]))]
        plan["s"] = list(spec.get("s", [1]))
        if k == "interaction":
            out["m"] = indicator(tv, spec["modifier"][0])
            plan["h1"] = spec["h1_interaction"]
        if k == "equivalence":
            plan["margin"] = spec["margin"]
    elif k == "rank_exposures":
        terms = spec["focal"] + spec["competitors"]
        for i, t in enumerate(terms):
            out[f"x{i}"] = term_values(tv, t)
        plan["x"] = [f"x{i}" for i in range(len(terms))]
        plan["s"] = list(spec["s"])
    elif k == "level":
        q = spec["quantity"]
        if q == "proportion":
            out["y"] = cond_ind(tv, spec["condition"])
            plan["reference"] = spec["reference"]
        elif q == "median":
            yy = pd.to_numeric(tv[spec["y"]], errors="coerce")
            out["y"] = np.where(yy.notna() & (yy != spec["reference"]), (yy > spec["reference"]).astype(float), np.nan)
            plan["reference"] = 0.5
        else:
            plan["reference"] = spec["reference"]
        plan["side"] = spec["side"]
        plan["family"] = "gaussian"
    elif k == "trend":
        out["x0"] = pd.to_numeric(tv[spec["time"]], errors="coerce")
        plan["x"] = ["x0"]
        plan["shape"] = spec["shape"]
    elif k == "rank_groups":
        if spec["quantity"] == "count":
            return dict(plan, status="not_supported", note="count ranking under a survey design"), None
        key = tv[spec["by"]].astype(str).agg("|".join, axis=1)
        key[tv[spec["by"]].isna().any(axis=1)] = np.nan
        out["grp"] = key
        plan["focal"] = "|".join(spec["focal"])
        plan["competitors"] = sorted(set(key.dropna()) - {plan["focal"]})
        plan["side"] = spec["side"]
        if spec["quantity"] == "proportion" or spec["quantity"] == "mean":
            out["y"] = pd.to_numeric(tv[spec["y"]], errors="coerce")
        plan["extra_cols"] = ["grp"]
        plan["family"] = "gaussian"
    elif k == "rank_columns":
        for c in spec["focal"] + spec["competitors"]:
            out[c] = pd.to_numeric(tv[c], errors="coerce")
        plan["focal"] = spec["focal"][0] if len(spec["focal"]) == 1 else spec["focal"][0]
        plan["competitors"] = spec["competitors"]
        plan["side"] = spec["side"]
        plan["extra_cols"] = spec["focal"] + spec["competitors"]
        out["y"] = 0.0
    else:
        return dict(plan, status="not_supported", note=k), None
    adj_num, adj_cat = [], []
    if k not in NO_ADJ_KINDS:
        for a in adjust:
            if a not in tv.columns:
                continue
            if not pd.api.types.is_numeric_dtype(tv[a]):  # text categories (pandas 3 str dtype or object)
                out[a] = tv[a]
                adj_cat.append(a)
            else:
                out[a] = pd.to_numeric(tv[a], errors="coerce")
                adj_num.append(a)
    plan["adjust_num"], plan["adjust_cat"] = adj_num, adj_cat
    plan["status"] = "planned"
    return plan, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--typing", required=True)
    ap.add_argument("--variant", choices=["b", "c"], required=True)
    ap.add_argument("--unweighted", action="store_true")
    ap.add_argument("--extraction", default=str(AUD / "runs/extract_q38"))
    ap.add_argument("--only", default="")
    ap.add_argument("--plans-only", action="store_true", help="dry run: build plans/CSVs, run nothing")
    a = ap.parse_args()
    typing_dir = Path(a.typing)
    arm = "extended" if "extended" in typing_dir.name else "original"
    tc = tc_xg if arm == "extended" else tc_orig
    tag = f"{typing_dir.name.replace('typing_', 'exec_')}_{a.variant}{'_unw' if a.unweighted else ''}"
    odir = AUD / "runs" / tag
    (odir / "csv").mkdir(parents=True, exist_ok=True)
    extr = load_extractions(a.extraction)
    only = set(a.only.split(",")) if a.only else None
    pre = {json.loads(x)["paper_id"]: json.loads(x) for x in open(AUD / "corpus/nh_prescreen.jsonl")}
    corpus = {json.loads(x)["paper_id"]: json.loads(x) for x in open(AUD / "corpus/nh_corpus.jsonl")}
    units = {u["unit_id"]: u for u in build_units(extr, only)}
    stat, plans = Counter(), []
    for pid, u in sorted(units.items()):
        e = extr[pid]
        flags = e.get("flags", {})
        if pre[pid]["prescreen_class"] != "executable_standard" or flags.get("mortality") or flags.get("mixture"):
            stat["not_in_execution_set"] += 1
            continue
        f = typing_dir / f"{pid}.json"
        if not f.exists():
            stat["no_typing_output"] += 1
            continue
        r = json.load(open(f))
        checks = r["final"]["checks"]
        if not checks or not all(c["class"] == "T" and c["ok"] for c in checks):
            stat["not_testable_as_written"] += 1
            continue
        claims = r["final"]["parsed"]["atomic_claims"]
        spec_p = NP.paper_spec(corpus[pid], pre[pid], e)
        tab = u["dictionary"][0]
        zauth = COV.map_covariates(e["primary_claim"]["covariates"]["list"])["columns"]
        for k, c in enumerate(claims):
            cols_d = tc.configure(tab)
            spec = tc.compile_record(c["record"], "A1", cols_d)
            used = used_columns(spec)
            xy = {t[1].split("=", 1)[0] for t in spec.get("x", []) if isinstance(t, (list, tuple))} | \
                 ({spec["y"]} if spec.get("y") else set())
            comp = set().union(*[components(v) for v in xy]) | xy
            adj = list(spec.get("adjust", []))
            adj += [z for z in zauth if z not in comp and z not in adj]
            m0 = []
            if a.variant == "c":
                m0 = [v for v in M0_NUM + M0_CAT
                      if not ({"RIDAGEYR"} & comp and v in ("RIDAGEYR", "age_sq"))
                      and not ({"INDFMPIR"} & comp and v in ("pir", "pir_missing")) and v not in comp]
            need = used | set(adj) | {"RIDAGEYR", "RIAGENDR", "RIDRETH1", "INDFMPIR", "education3", "smoking_status"}
            raw = [v for v in need if v not in D.DERIVED and v not in BUILDER_COLS and v not in ("age_sq", "pir", "pir_missing")]
            der = [v for v in need if v in D.DERIVED]
            df, meta = T.build_table({"paper_id": pid, "cycles": spec_p["cycles"], "raw_vars": raw, "derived": der,
                                      "population": spec_p["population"]})
            tv = TV.convert(df, list(need | BUILDER_COLS), [str(x) for x in spec_p["cycles"]])
            for dcol in ("SDMVSTRA", "SDMVPSU", "wt_final", "in_pop"):
                tv[dcol] = df[dcol].values
            if spec.get("derive"):
                if any(s["op"] in tc_xg.AGG_OPS for s in spec["derive"]):
                    plans.append({"plan_id": f"{pid}_{k}", "status": "not_supported", "note": "aggregate derive"})
                    stat["not_supported"] += 1
                    continue
                tv = tc_xg.apply_derive(tv, spec["derive"])
            tv["age_sq"] = pd.to_numeric(tv["RIDAGEYR"], errors="coerce") ** 2
            pir = pd.to_numeric(tv["INDFMPIR"], errors="coerce")
            tv["pir"], tv["pir_missing"] = pir.fillna(0.0), pir.isna().astype(float)
            dom = tv["in_pop"] == 1
            if spec.get("population"):
                base, v, pos = spec["population"]
                dom &= indicator(tv, base).eq(1.0 if pos else 0.0)
            if spec.get("window"):
                wc, lo, hi = spec["window"]
                w = pd.to_numeric(tv[wc], errors="coerce")
                dom &= w.notna() & (w >= lo if lo is not None else True) & (w <= hi if hi is not None else True)
            tv["dom"] = dom.astype(int)
            m0_kept = []
            arows = dom.copy()  # analysis rows: domain with the claim's outcome and exposure / time observed
            for c_ in [spec.get("y"), spec.get("time")] + [t[1].split("=", 1)[0] for t in spec.get("x", [])
                                                            if isinstance(t, (list, tuple))]:
                if c_ and c_ in tv.columns:
                    arows &= tv[c_].notna()
            for v in m0:  # >20% missing among the analysis rows, or constant there -> dropped (recorded)
                col = tv.loc[arows, v]
                if col.isna().mean() <= 0.20 and col.nunique(dropna=True) >= 2:
                    m0_kept.append(v)
            plan_id = f"{pid}_{k}"
            csv_path = odir / "csv" / f"{plan_id}.csv"
            plan, out = make_plan(spec, tv, used, adj + [v for v in m0_kept if v not in adj], plan_id, csv_path, a.unweighted)
            plan.update(paper_id=pid, k=k, variant=a.variant, weight_family=meta["weight"]["family"],
                        weight_components=[(x["label"], x["col"], x["factor"]) for x in meta["weight"]["components"]],
                        z_auth=zauth, m0_used=m0_kept, m0_dropped=[v for v in m0 if v not in m0_kept])
            if out is not None:
                out.to_csv(csv_path, index=False)
            plans.append(plan)
            stat[plan["status"]] += 1
    with open(odir / "plans.jsonl", "w") as fh:
        for p in plans:
            if p.get("status") == "planned":
                fh.write(json.dumps(p) + "\n")
    json.dump({"counts": dict(stat), "not_planned": [p for p in plans if p.get("status") != "planned"]},
              open(odir / "plan_summary.json", "w"), indent=1)
    print(f"{tag}: {dict(stat)}; plans -> {odir / 'plans.jsonl'}" + (" (plans only)" if a.plans_only else ""))


if __name__ == "__main__":
    main()
