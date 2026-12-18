#!/usr/bin/env python3
"""experiments/4_published_claims/full_text_analyses (S1) model arm: abstract-only drafts (experiments/4_published_claims/literature_typing/runs/{F,L}_A1c_q38) versus full-text drafts
(experiments/4_published_claims/full_text_analyses/runs/FT_A1c_q38) for the 194 audited claims with text-minable full text.
Measures (experiments/4_published_claims/full_text_analyses/PLAN.md, primary 1 and the model part of 2-3):
  - status and number of alternative operationalisations, abstract versus full text;
  - whether the full-text alternatives are a subset of the abstract alternatives, and of the curated readings of the audit;
  - which elements the model says the paper settled;
  - for claims whose readings disagreed in the audit: the audit verdicts of the readings that the full-text draft selects.
Public text, model outputs and claim/reading-level audit results only (Supplementary Tables 5 and 6). Prints aggregates.
Writes experiments/4_published_claims/full_text_analyses/results/ft_claims.csv and experiments/4_published_claims/full_text_analyses/results/ft_summary.txt."""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
FT = Path(__file__).resolve().parents[1]
P3 = FT.parents[2]
FX = P3 / "experiments/4_published_claims/literature_typing"
sys.path.insert(0, str(FX / "scripts"))
sys.path.insert(0, str(P3 / "typed_falsification/scripts"))
import lit_gold as lg  # noqa: E402
from typed_core import compile_record, spec_key  # noqa: E402

claims = {json.loads(l)["claim_id"]: json.loads(l) for l in open(P3 / "fig3_audit_sv/lit/t_claims.jsonl")}
reads = {json.loads(l)["claim_id"]: json.loads(l) for l in open(P3 / "fig3_audit_sv/lit/t_claim_readings.jsonl")}
S6 = pd.read_csv(P3 / "paper/supplementary/ST6_readings.csv")
S5 = pd.read_csv(P3 / "paper/supplementary/ST5_claims.csv").set_index("claim_id")
units = [json.loads(l) for l in open(FT / "units/ft.jsonl")]
TAG = sys.argv[1] if len(sys.argv) > 1 else "q38"   # 12-17: model tag (q38 = Qwen3.8; gemini_fw = Gemini 4)
SUF = "" if TAG == "q38" else f"_{TAG}"


def keys_of(run):
    if run is None or run.get("status") != "ok":
        return None
    out = []
    for a in lg.expand(run["record"]):
        out.append(spec_key(compile_record(a, "A1", lg.COLUMNS)))
    return out


def elements(rec):
    """Number of alternatives per element in a record (lists of columns count as alternatives)."""
    n = {}
    if not isinstance(rec, dict):
        return n
    for el in ("exposure", "outcome"):
        v = rec.get(el)
        if isinstance(v, dict):
            n[el] = len(v["column"]) if isinstance(v.get("column"), list) else 1
    if isinstance(rec.get("exposures"), list):
        n["exposure"] = max((len(e["column"]) if isinstance(e.get("column"), list) else 1) for e in rec["exposures"] if isinstance(e, dict))
    return n


rows = []
for u in units:
    cid = u["unit_id"]
    c = claims[cid]
    ab = json.load(open(FX / "runs" / (f"F_A1c_{TAG}" if c["set"] == "F" else f"L_A1c_{TAG}") / f"{cid}.json"))
    fp = FT / f"runs/FT_A1c_{TAG}" / f"{cid}.json"
    ft = json.load(open(fp)) if fp.exists() else None
    ka, kf = keys_of(ab), keys_of(ft)
    gold = {x["spec_key"]: x["k"] for x in reads[cid]["readings"] if "spec_key" in x}
    rv = S6[S6.claim_id == cid].set_index("reading")
    sel = sorted({gold[k] for k in (kf or []) if k in gold})
    sel_testable = [k for k in sel if k in rv.index and str(rv.loc[k, "testable"]) == "yes"]
    sel_sup = [str(rv.loc[k, "discovered_reading_parametric"]) for k in sel_testable]
    sela = sorted({gold[k] for k in (ka or []) if k in gold})
    sela_testable = [k for k in sela if k in rv.index and str(rv.loc[k, "testable"]) == "yes"]
    sela_sup = [str(rv.loc[k, "discovered_reading_parametric"]) for k in sela_testable]
    ea, ef = elements(ab.get("record")), elements((ft or {}).get("record"))
    rows.append(dict(
        claim_id=cid, sample=S5.loc[cid, "sample"], testable=S5.loc[cid, "testable"], discordant=S5.loc[cid, "discordant_readings"],
        audit_supported=S5.loc[cid, "discovered_parametric"], status_abstract=ab["status"], status_fulltext=(ft or {}).get("status"),
        n_alt_abstract=len(ka) if ka else 0, n_alt_fulltext=len(kf) if kf else 0, n_readings=len(gold),
        ft_subset_of_abstract=bool(kf and ka and set(kf) <= set(ka)), ft_any_in_readings=bool(sel),
        ft_all_in_readings=bool(kf) and all(k in gold for k in kf), ft_selected_readings=len(sel),
        ft_selected_testable=len(sel_testable), ft_selected_supported=sel_sup.count("yes"), ft_selected_unsupported=sel_sup.count("no"),
        ab_any_in_readings=bool(sela), ab_all_in_readings=bool(ka) and all(k in gold for k in ka),
        ab_selected_testable=len(sela_testable), ab_selected_supported=sela_sup.count("yes"), ab_selected_unsupported=sela_sup.count("no"),
        outcome_alt_abstract=ea.get("outcome"), outcome_alt_fulltext=ef.get("outcome"),
        exposure_alt_abstract=ea.get("exposure"), exposure_alt_fulltext=ef.get("exposure"),
        resolved_by_paper=",".join((ft or {}).get("resolved_by_paper") or [])))
D = pd.DataFrame(rows)
D.to_csv(FT / f"results/ft_claims{SUF}.csv", index=False)

L = []
L.append(f"S1 model arm [{TAG}]: {len(D)} claims; full-text runs present {int(D.status_fulltext.notna().sum())}")
L.append(f"status abstract {dict(Counter(D.status_abstract))}; full text {dict(Counter(D.status_fulltext))}")
both = D[(D.status_abstract == "ok") & (D.status_fulltext == "ok")]
L.append(f"both typed: {len(both)}; alternatives abstract median {both.n_alt_abstract.median()} (mean {both.n_alt_abstract.mean():.2f}), "
         f"full text median {both.n_alt_fulltext.median()} (mean {both.n_alt_fulltext.mean():.2f})")
L.append(f"  fewer alternatives with full text {int((both.n_alt_fulltext < both.n_alt_abstract).sum())}, same {int((both.n_alt_fulltext == both.n_alt_abstract).sum())}, "
         f"more {int((both.n_alt_fulltext > both.n_alt_abstract).sum())}")
L.append(f"  full-text alternatives within the abstract alternatives {int(both.ft_subset_of_abstract.sum())}")
for el in ("outcome", "exposure"):
    b = both.dropna(subset=[f"{el}_alt_abstract", f"{el}_alt_fulltext"])
    L.append(f"  {el}: open in abstract draft (>1 alternative) {int((b[f'{el}_alt_abstract'] > 1).sum())}; of these narrowed to one by the full text "
             f"{int(((b[f'{el}_alt_abstract'] > 1) & (b[f'{el}_alt_fulltext'] == 1)).sum())}")
ft_ok = D[D.status_fulltext == "ok"]
L.append(f"full-text draft ok {len(ft_ok)}: every alternative among the curated readings {int(ft_ok.ft_all_in_readings.sum())}, "
         f"at least one {int(ft_ok.ft_any_in_readings.sum())}, none {int((~ft_ok.ft_any_in_readings).sum())}")
rb = Counter(x for s in D.resolved_by_paper.dropna() for x in s.split(",") if x)
L.append(f"elements the model says the paper settled: {dict(rb)}; claims with none {int((D.resolved_by_paper.fillna('') == '').sum())}")
dd = D[(D.discordant == "yes") & (D.status_fulltext == "ok")]
L.append(f"discordant claims with a full-text draft {len(dd)}: selected testable readings all supported {int(((dd.ft_selected_testable > 0) & (dd.ft_selected_unsupported == 0)).sum())}, "
         f"all unsupported {int(((dd.ft_selected_testable > 0) & (dd.ft_selected_supported == 0)).sum())}, both {int(((dd.ft_selected_supported > 0) & (dd.ft_selected_unsupported > 0)).sum())}, "
         f"no testable reading selected {int((dd.ft_selected_testable == 0).sum())}")
ab_ok = D[D.status_abstract == "ok"]
L.append(f"for comparison, abstract draft ok {len(ab_ok)}: every alternative among the curated readings {int(ab_ok.ab_all_in_readings.sum())}, "
         f"at least one {int(ab_ok.ab_any_in_readings.sum())}, none {int((~ab_ok.ab_any_in_readings).sum())}")
da = D[(D.discordant == "yes") & (D.status_abstract == "ok")]
L.append(f"discordant claims with an abstract draft {len(da)}: selected testable readings all supported {int(((da.ab_selected_testable > 0) & (da.ab_selected_unsupported == 0)).sum())}, "
         f"all unsupported {int(((da.ab_selected_testable > 0) & (da.ab_selected_supported == 0)).sum())}, both {int(((da.ab_selected_supported > 0) & (da.ab_selected_unsupported > 0)).sum())}, "
         f"no testable reading selected {int((da.ab_selected_testable == 0).sum())}")
nf = ft_ok[~ft_ok.ft_any_in_readings]
L.append(f"full-text drafts with no curated reading {len(nf)}: abstract draft status {dict(Counter(nf.status_abstract))}; "
         f"abstract draft had a curated reading {int(nf.ab_any_in_readings.sum())}")
(FT / f"results/ft_summary{SUF}.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
