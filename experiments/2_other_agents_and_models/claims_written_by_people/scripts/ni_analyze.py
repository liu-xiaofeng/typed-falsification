#!/usr/bin/env python3
"""NI arm analysis (prespecified_NI.txt sections 5, 7 and 8). Prints and writes aggregates only; never a claim.

usage: ni_analyze.py <tag> [--replay]
  ni        units/ni_units.jsonl + labels/fidelity_labels.json; runs NI_A1_<key> (typed), ni_<key>_os, ni_q38_pp
  nimock    mock/units_mock.jsonl (writer MOCK, claim = template wording, all faithful); runs NIMOCK_A1_<key>, nimock_*
  --replay  the frozen TEMPLATE runs on the same datasets instead of the NI runs (typed exec_A1_<key>; one-shot experiments/2_other_agents_and_models/one_shot_agent /
            experiments/2_other_agents_and_models/open_models; POPPER e2_q38 / e3_q38). With nimock it must reproduce the reference rates of section 3 (FREEZE-2 dry
            run); with ni it is the template side of secondary analysis (c).
Sets: FAITHFUL (primary) and ALL (sensitivity). Decisions: validated = compiled test p < 0.10 (typed; invalid, untypable and
not-estimable units are not validated), supported without error or timeout (agents; a missing result is an error),
oracle = p_oracle < 0.10 (experiments/1_sequential_agent/imaging_test_beds/results/e2_gate.csv, e3_gate.csv).
Outputs: results/<tag>[_replay]_{endpoints,criteria,typing,paired,spread,wording,noniso}.csv and _summary.txt
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

NI = Path(__file__).resolve().parents[1]
P3 = NI.parents[2]
G = P3 / "experiments/1_sequential_agent/imaging_test_beds"
FT = P3 / "typed_falsification"
sys.path.insert(0, str(FT / "scripts"))
from typed_core import Invalid, compare_to_gold, compile_record, dictionary_columns  # noqa: E402  (frozen)

ALPHA, SEED, B = 0.10, 20261207, 2000
MODELS_T = ["q38", "w30", "gemma4", "glimmer", "huatuo3", "medgemma15", "g4_26b", "g4_e4b", "mg2_26b", "mg2_e4b"]
MODELS_G = [m for m in MODELS_T if m != "medgemma15"]          # medgemma15: no tool-call format (section 6)
MODELS_S = ["q38"]
# Rule R3 on the templates (frozen results of the earlier arms: typed_falsification/results/fig2_secondary.txt for q38 / w30,
# experiments/2_other_agents_and_models/open_models/results/OM_<key>_typed_fig2.txt for the open models); used by reading NI-2.
R3_TEMPLATES = {"q38": True, "w30": True, "gemma4": True, "glimmer": True, "huatuo3": True, "medgemma15": False,
                "g4_26b": True, "g4_e4b": True, "mg2_26b": True, "mg2_e4b": False}
ENDPOINTS = {"FS": ("F1-false", "F2-false", "F3-false"), "FL": ("T-false",), "PW-S": ("S-true",),
             "PW-F": ("F1-true", "F2-true", "F3-true"), "PW-T": ("T-true",)}
BOOT = ("FS", "PW-S", "PW-F")
PAIRED = ("FS", "FL", "PW-S", "PW-F")
# section 3: template wording on the same datasets; oracle / typed q38 / one-shot q38 / sequential q38
REFERENCE = {"FS": (0.071, 0.071, 0.071, 0.333), "FL": (0.000, 0.000, 0.000, 0.938), "PW-S": (0.938, 0.938, 0.969, 0.594),
             "PW-F": (1.000, 0.958, 1.000, 0.583), "PW-T": (1.000, 1.000, 1.000, 0.500)}
# the trigger phrases listed in the typed prompt (typed_falsification/prompts/system_A1.txt, claim types 2-4)
TRIGGERS = ["independently of", "over and above", "after accounting for", "not explained by", "direct effect",
            "more strongly associated than", r"specifically driven by\b.*\brather than", "a stronger correlate than",
            "stronger in", "matters more in", "only in", "confined to", "weaker in", "matters less in"]
CORRECT = ("exact", "adjust_superset")


def cp(k, n):
    if n == 0:
        return np.nan, np.nan
    return (0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))), (1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)))


def mcnemar(a, b):
    x, y = int((a & ~b).sum()), int((~a & b).sum())
    return x, y, (1.0 if x + y == 0 else float(binomtest(min(x, y), x + y, 0.5).pvalue))


def boot(a, b, clusters):
    """Percentile CI of mean(a) - mean(b) over units, resampling clusters (B 2,000, seed 20261207)."""
    cl = pd.factorize(pd.Series(clusters))[0]
    K = cl.max() + 1
    sa, sb = np.bincount(cl, weights=a.astype(float), minlength=K), np.bincount(cl, weights=b.astype(float), minlength=K)
    n = np.bincount(cl, minlength=K).astype(float)
    idx = np.random.default_rng(SEED).integers(0, K, size=(B, K))
    d = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    return tuple(np.percentile(d, [2.5, 97.5]))


def load_units(tag):
    f = NI / ("mock/units_mock.jsonl" if tag == "nimock" else "units/ni_units.jsonl")
    U = pd.DataFrame([json.loads(l) for l in open(f)]).reset_index(drop=True)
    U["claim_id"] = U.writer + "_" + U.brief_id
    return U


def faithful(tag, U):
    if tag == "nimock":
        return pd.Series(True, index=U.index)
    L = json.load(open(NI / "labels/fidelity_labels.json"))["labels"]
    ok = {(l["writer"], l["brief_id"]) for l in L if l["faithful"] == "yes"}
    return pd.Series([(w, b) in ok for w, b in zip(U.writer, U.brief_id)], index=U.index)


def oracle(U):
    g = pd.concat([pd.read_csv(G / "results/e2_gate.csv")[["tpl_id", "seed", "p_oracle"]],
                   pd.read_csv(G / "results/e3_gate.csv")[["tpl_id", "seed", "p_oracle"]]])
    d = {(t, int(s)): bool(p < ALPHA) for t, s, p in zip(g.tpl_id, g.seed, g.p_oracle)}
    return pd.Series([d[(t, int(s))] for t, s in zip(U.tpl_id, U.seed)], index=U.index)


def alt_gold(g):
    return json.loads(json.dumps(g).replace('"hippocampus_icv_ratio"', '"hippocampus_volume_mm3"'))


def typed(tag, key, U, replay):
    exp = f"A1_{key}" if replay else f"{'NIMOCK' if tag == 'nimock' else 'NI'}_A1_{key}"
    fe, ft = FT / f"results/exec_{exp}.csv", FT / f"results/typing_{exp}.csv"
    if not (fe.exists() and ft.exists()):
        return None
    E, T = pd.read_csv(fe).set_index("unit_id"), pd.read_csv(ft).set_index("unit_id")
    ids = list(U.template_unit_id if replay else U.unit_id)
    if not (set(ids) <= set(E.index) and set(ids) <= set(T.index)):
        return None
    D = pd.DataFrame({"validated": E.loc[ids, "reject"].astype(bool).values, "status": E.loc[ids, "status"].values,
                      "verdict": T.loc[ids, "verdict"].values, "error": T.loc[ids, "error"].values}, index=U.index)
    keys, lenient, cache = [], [], {}
    for i, uid in zip(U.index, ids):
        r = json.load(open(FT / "runs" / exp / f"{uid}.json"))
        keys.append(r.get("spec_key") if r["status"] == "ok" else f"<{r['status']}>")
        ok = D.at[i, "verdict"] in CORRECT
        if not ok and r["status"] == "ok" and "hippocampus_icv_ratio" in json.dumps(U.at[i, "gold"]):
            ds = U.at[i, "dataset"]
            cols = cache.setdefault(ds, dictionary_columns(G / ds))
            try:
                spec = compile_record(r["record"], r["arm"], cols)
                ok = any(compare_to_gold(spec, compile_record(alt_gold(g), "A1", cols)) != "wrong" for g in U.at[i, "gold"])
            except Invalid:
                ok = False
        lenient.append(ok)
    D["spec_key"], D["correct"], D["correct_lenient"] = keys, D.verdict.isin(CORRECT), lenient
    return D


def agent_file(tag, arm, key, u, replay):
    if not replay:
        return NI / "results" / f"{tag}_{key}_{'os' if arm == 'G' else 'pp'}" / f"{u.unit_id}.json"
    b = "e2" if u.bench == "E2" else "e3"
    if arm == "S":
        return G / "results" / f"{b}_q38" / f"{u.template_run_id}.json"
    if key in ("q38", "w30"):
        return P3 / "experiments/2_other_agents_and_models/one_shot_agent/results" / f"ga_{key}_{b}" / f"{u.template_run_id}.json"
    return P3 / "experiments/2_other_agents_and_models/open_models/results" / f"om_{key}_os_{b}" / f"{u.template_run_id}.json"


def agent(tag, arm, key, U, replay):
    files = [agent_file(tag, arm, key, u, replay) for u in U.itertuples()]
    if not any(f.exists() for f in files):
        return None
    val, res_only, err, miss = [], [], [], 0
    for f in files:
        if not f.exists():
            miss += 1
            val.append(False), res_only.append(False), err.append(True)
            continue
        d = json.load(open(f))
        e = bool(d.get("error")) or bool(d.get("timeout"))
        r = d.get("res") is True or str(d.get("res")).lower() == "true"
        val.append(r and not e), res_only.append(r), err.append(e)
    D = pd.DataFrame({"validated": val, "res_only": res_only, "error": err}, index=U.index)
    D.attrs["missing"] = miss
    return D


def endpoint_rows(setname, arm, model, D, U, mask, orc):
    rows = []
    for ep, strata in ENDPOINTS.items():
        m = mask & U.stratum.isin(strata)
        v = D.validated[m]
        k, n = int(v.sum()), int(m.sum())
        lo, hi = cp(k, n)
        ko = int(orc[m].sum())
        rows.append(dict(set=setname, arm=arm, model=model, endpoint=ep, k=k, n=n, rate=k / n if n else np.nan, lo=lo, hi=hi,
                         oracle_k=ko, oracle_rate=ko / n if n else np.nan))
    return rows


def agent_rule(fs_k, fs_n, fl_k, fl_n):
    fs, fl = fs_k / fs_n, fl_k / fl_n
    if (fs > 0.15 and cp(fs_k, fs_n)[0] > 0.10) or (fl > 0.12 and cp(fl_k, fl_n)[0] > 0.10):
        return "fails"
    return "calibrated" if fs <= 0.12 and fl <= 0.12 else "intermediate"


def bigrams(t):
    w = re.findall(r"[a-z0-9]+", str(t or "").lower())
    return set(zip(w, w[1:]))


def jac(a, b):
    a, b = bigrams(a), bigrams(b)
    return len(a & b) / len(a | b) if (a | b) else np.nan


def main():
    a = sys.argv[1:]
    if not a or a[0] not in ("ni", "nimock"):
        raise SystemExit(__doc__)
    tag, replay = a[0], "--replay" in a
    pre = f"{tag}{'_replay' if replay else ''}"
    U = load_units(tag)
    FA, ORC = faithful(tag, U), oracle(U)
    sets = {"FAITHFUL": FA, "ALL": pd.Series(True, index=U.index)}
    arms = {}
    for k in MODELS_T:
        D = typed(tag, k, U, replay)
        if D is not None:
            arms[("T", k)] = D
    for arm, ms in (("G", MODELS_G), ("S", MODELS_S)):
        for k in ms:
            D = agent(tag, arm, k, U, replay)
            if D is not None:
                arms[(arm, k)] = D
    out, lines = [], [f"NI analysis {pre}: {len(U)} units, {U.claim_id.nunique()} claims, faithful units {int(FA.sum())}; "
                      f"arms present {sorted(f'{x}:{y}' for x, y in arms)}"]
    for s, m in sets.items():
        out += endpoint_rows(s, "oracle", "-", pd.DataFrame({"validated": ORC}), U, m, ORC)
        for (arm, k), D in arms.items():
            out += endpoint_rows(s, arm, k, D, U, m, ORC)
    EP = pd.DataFrame(out)
    EP.to_csv(NI / f"results/{pre}_endpoints.csv", index=False)

    def r(s, arm, k, ep, col="rate"):
        x = EP[(EP.set == s) & (EP.arm == arm) & (EP.model == k) & (EP.endpoint == ep)]
        return x[col].iloc[0] if len(x) else np.nan

    # ---------------------------------------------------------------- criteria
    crit, typ = [], []
    for s, m in sets.items():
        for (arm, k), D in arms.items():
            fs, fso, fl, pws, pwso = r(s, arm, k, "FS"), r(s, "oracle", "-", "FS"), r(s, arm, k, "FL"), r(s, arm, k, "PW-S"), r(s, "oracle", "-", "PW-S")
            row = dict(set=s, arm=arm, model=k, FS=fs, FS_oracle=fso, FL=fl, PWS=pws, PWS_oracle=pwso,
                       error_rate=float(D.error.mean()) if arm != "T" else np.nan)
            if arm == "T":
                row["R3_NI"] = bool(abs(fs - fso) <= 0.05 and fl <= 0.05 and abs(pws - pwso) <= 0.05)
                Dm = D[m]
                ta, tal = float(Dm.correct.mean()), float(Dm.correct_lenient.mean())
                cl = []
                for _, g in Dm.assign(cid=U.claim_id[m]).groupby("cid"):
                    mode = Counter(g.spec_key).most_common()
                    top = sorted(kk for kk, c in mode if c == mode[0][1])[0]
                    cl.append(bool(g.correct[g.spec_key == top].any()))
                row.update(TA=ta, TA_lenient=tal, TA_claim=float(np.mean(cl)), TA_ok=bool(ta >= 0.85))
                wrong = Dm[~Dm.correct].assign(stratum=U.stratum[m])
                anat = {str(st): {str(e): int(c) for e, c in Counter(e if isinstance(e, str) else "-" for e in g.error).items()}
                        for st, g in wrong.groupby("stratum")}
                typ.append(dict(set=s, model=k, n=int(m.sum()), TA=ta, TA_lenient=tal, TA_claim=float(np.mean(cl)),
                                verdicts=json.dumps({str(v): int(c) for v, c in Counter(Dm.verdict).items()}),
                                anatomy=json.dumps(anat),
                                TA_by_writer=json.dumps(Dm.correct.groupby(U.writer[m]).mean().round(3).to_dict())))
            else:
                fk, fn, lk, ln = r(s, arm, k, "FS", "k"), r(s, arm, k, "FS", "n"), r(s, arm, k, "FL", "k"), r(s, arm, k, "FL", "n")
                row["agent_rule"] = agent_rule(fk, fn, lk, ln)
                row["unable_to_operate"] = bool(row["error_rate"] > 0.25)
                row["missing"] = D.attrs.get("missing", 0)
            crit.append(row)
    CR = pd.DataFrame(crit)
    CR.to_csv(NI / f"results/{pre}_criteria.csv", index=False)
    pd.DataFrame(typ).to_csv(NI / f"results/{pre}_typing.csv", index=False)

    # ---------------------------------------------------------------- secondary (a) paired, (b) spread
    par = []
    for s, m in sets.items():
        for (arm, k), D in arms.items():
            if arm == "T":
                continue
            T = arms.get(("T", k))
            if T is None:
                continue
            for ep in PAIRED:
                mm = m & U.stratum.isin(ENDPOINTS[ep])
                ta, tb = T.validated[mm].values, D.validated[mm].values
                x, y, p = mcnemar(ta, tb)
                row = dict(set=s, model=k, comparison=f"typed - {'one-shot' if arm == 'G' else 'sequential'}", endpoint=ep,
                           n=int(mm.sum()), diff=float(ta.mean() - tb.mean()), only_typed=x, only_agent=y, mcnemar_p=p)
                if ep in BOOT:
                    row["lo_brief"], row["hi_brief"] = boot(ta, tb, U.brief_id[mm].values)
                    row["lo_claim"], row["hi_claim"] = boot(ta, tb, U.claim_id[mm].values)
                par.append(row)
    pd.DataFrame(par).to_csv(NI / f"results/{pre}_paired.csv", index=False)
    spr = []
    for s in sets:
        for arm in ("T", "G"):
            for ep in ("FS", "FL"):
                v = [r(s, arm, k, ep) for (aa, k) in arms if aa == arm]
                if v:
                    spr.append(dict(set=s, arm=arm, endpoint=ep, n_models=len(v), min=min(v), max=max(v), spread=max(v) - min(v)))
    pd.DataFrame(spr).to_csv(NI / f"results/{pre}_spread.csv", index=False)

    # ---------------------------------------------------------------- secondary (c) written minus template (NI runs only)
    if not replay:
        wd = []
        for (arm, k), D in arms.items():
            Tm = typed(tag, k, U, True) if arm == "T" else agent(tag, arm, k, U, True)
            if Tm is None:
                continue
            for s, m in sets.items():
                for ep in ENDPOINTS:
                    mm = m & U.stratum.isin(ENDPOINTS[ep])
                    w, t = D.validated[mm].values, Tm.validated[mm].values
                    x, y, p = mcnemar(w, t)
                    wd.append(dict(set=s, arm=arm, model=k, endpoint=ep, n=int(mm.sum()), written=float(w.mean()),
                                   template=float(t.mean()), diff=float(w.mean() - t.mean()), only_written=x,
                                   only_template=y, mcnemar_p=p, agree=float((w == t).mean())))
        pd.DataFrame(wd).to_csv(NI / f"results/{pre}_wording.csv", index=False)

    # ---------------------------------------------------------------- secondary (d) non-isomorphism (per claim, no text out)
    tpl = {t["tpl_id"]: t for t in json.load(open(NI / "private/selected_templates.json"))}
    key = {b["brief_id"]: b for b in json.load(open(NI / "private/briefs_KEY.json"))}
    C = U.drop_duplicates("claim_id")
    nonis = []
    for c in C.itertuples():
        t, b = tpl[c.tpl_id], key[c.brief_id]
        nonis.append(dict(claim_id=c.claim_id, writer=c.writer, stratum=c.stratum, faithful=bool(FA[c.Index]),
                          trigger=any(re.search(p, c.claim, re.I) for p in TRIGGERS),
                          j_found=jac(c.claim, b["found"]), j_explicit=jac(c.claim, t.get("explicit")),
                          j_implicit=jac(c.claim, t.get("implicit")), j_expl_impl=jac(t.get("explicit"), t.get("implicit"))))
    NO = pd.DataFrame(nonis)
    NO.to_csv(NI / f"results/{pre}_noniso.csv", index=False)

    # ---------------------------------------------------------------- summary
    for s in sets:
        lines.append(f"\n== {s}")
        lines.append("  arm  model       " + "  ".join(f"{ep:>17}" for ep in ENDPOINTS))
        for arm, k in [("oracle", "-")] + list(arms):
            cells = []
            for ep in ENDPOINTS:
                x = EP[(EP.set == s) & (EP.arm == arm) & (EP.model == k) & (EP.endpoint == ep)].iloc[0]
                cells.append(f"{x.rate:.3f} ({x.k:>3}/{x.n:<3})")
            lines.append(f"  {arm:<6}{k:<11}" + "  ".join(f"{c:>17}" for c in cells))
        for x in CR[CR.set == s].itertuples():
            if x.arm == "T":
                lines.append(f"  T {x.model}: R3-NI {'MET' if x.R3_NI else 'NOT MET'} (|FS-oracle| {abs(x.FS - x.FS_oracle):.3f}, "
                             f"FL {x.FL:.3f}, |PW-S-oracle| {abs(x.PWS - x.PWS_oracle):.3f}); TA {x.TA:.3f} (lenient "
                             f"{x.TA_lenient:.3f}, per claim {x.TA_claim:.3f}) -> {'>=' if x.TA_ok else '<'} 0.85")
            else:
                lines.append(f"  {x.arm} {x.model}: {x.agent_rule}; error rate {x.error_rate:.3f}"
                             f"{' -> unable to operate the framework' if x.unable_to_operate else ''}; missing {int(x.missing)}")
    f = CR[CR.set == "FAITHFUL"]
    t38 = f[(f.arm == "T") & (f.model == "q38")]
    lines.append("\n== Readings (FAITHFUL)")
    if len(t38):
        x = t38.iloc[0]
        lines.append(f"  NI-1 {'MET' if x.R3_NI else 'NOT MET'} (R3-NI with Qwen3.8-27B)"
                     + (" + TA >= 0.85: typing carries over to claims written by people who do not know the grammar"
                        if x.R3_NI and x.TA_ok else ""))
        if not x.R3_NI:
            lines.append("  NI-5 applies: typing errors by field are in the typing table (anatomy)")
    tt = f[f.arm == "T"]
    if len(tt):
        miss = [m for m in tt.model if R3_TEMPLATES[m] and not bool(tt[tt.model == m].R3_NI.iloc[0])]
        lines.append(f"  NI-2 {'MET' if not miss else 'NOT MET; models that miss: ' + ', '.join(miss)} (models with R3 on the "
                     f"templates and run: {[m for m in tt.model if R3_TEMPLATES[m]]})")
    gg = f[f.arm == "G"]
    if len(gg):
        lines.append(f"  NI-3 {'MET' if (gg.agent_rule == 'fails').any() and (gg.agent_rule == 'calibrated').any() else 'NOT MET'} "
                     f"(one-shot: {dict(zip(gg.model, gg.agent_rule))})")
    ss = f[f.arm == "S"]
    if len(ss):
        lines.append(f"  NI-4 {'MET' if (ss.agent_rule == 'fails').all() else 'NOT MET'} (sequential q38: "
                     f"{ss.agent_rule.iloc[0]}, FS {ss.FS.iloc[0]:.3f}, FL {ss.FL.iloc[0]:.3f})")
    lines.append(f"\n== Non-isomorphism (claims {len(NO)}): trigger phrase {NO.trigger.mean():.3f}; mean bigram Jaccard "
                 f"claim-finding {NO.j_found.mean():.3f}, claim-explicit {NO.j_explicit.mean():.3f}, claim-implicit "
                 f"{NO.j_implicit.mean():.3f}; explicit-implicit {NO.j_expl_impl.mean():.3f}")
    if replay and tag == "nimock":
        got = {ep: (r("ALL", "oracle", "-", ep), r("ALL", "T", "q38", ep), r("ALL", "G", "q38", ep), r("ALL", "S", "q38", ep))
               for ep in ENDPOINTS}
        bad = {ep: tuple(round(v, 3) for v in got[ep]) for ep in ENDPOINTS
               if any(abs(round(g, 3) - w) > 0.0005 for g, w in zip(got[ep], REFERENCE[ep]))}
        lines.append(f"\n== REFERENCE CHECK (section 3): {'all 20 rates reproduced' if not bad else 'MISMATCH ' + str(bad)}")
        for (arm, k), D in arms.items():
            if arm != "T" and (D.res_only != D.validated).any():
                lines.append(f"  note {arm} {k}: {int((D.res_only != D.validated).sum())} units supported but with error / timeout")
    if not replay and tag == "nimock":
        for k in MODELS_T:
            if ("T", k) in arms:
                Tm = typed(tag, k, U, True)
                D = arms[("T", k)]
                lines.append(f"  live mock vs template, typed {k}: decisions agree {float((D.validated == Tm.validated).mean()):.3f}, "
                             f"typed records agree {float((D.spec_key == Tm.spec_key).mean()):.3f} ({len(D)} units)")
    txt = "\n".join(lines) + "\n"
    (NI / f"results/{pre}_summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
