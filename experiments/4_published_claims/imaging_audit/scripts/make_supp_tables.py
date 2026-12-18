#!/usr/bin/env python3
"""Supplementary Tables 1, 5 and 6 and Supplementary Data 1 (public claim text + aggregate results only; no individual-level data).
Numbering of 2026-12-13 (order of first citation in the main text; before that date the tables were 3, 1, 2 and 7):
  Supplementary Table 1  NH      one row per eligible NHANES paper (335)                              -> ST1_NHANES.csv
  Supplementary Table 2  CELLS   one row per model and field (56), written by typed_falsification/scripts/write_st7.py -> ST2_typed_cells.csv
  Supplementary Table 5  CLAIMS  one row per claim (266): sample, PMID, claim, readings, source cohorts, agent draft, testability,
       deciding reading, pooled effect, e-value, verdicts (parametric and permutation), reversal, discordance, verdict from the
       agent draft                                                                                    -> ST5_claims.csv
  Supplementary Table 6  READS   one row per admissible reading (851): readable record, testability, blocks, people, pooled
       effect, I2, e-values, reading-level verdicts                                                   -> ST6_readings.csv
  Supplementary Data 1   SD1     one row per executed test (3,272): claim, reading, cohort x tracer block, n, statistic, p and e
       (parametric, permutation)                                                                      -> SD1_tests.csv
  (Supplementary Tables 3, 4 and 7 are typeset in Supplementary Note 2.)
-> ../paper/supplementary/Supplementary_Tables.xlsx (+ CSVs)
2026-12-07 (author: clean the Supplementary Tables): the analysis below keeps its internal names (chunk, prereg, R1, spec B/C);
public() renames columns and values into the terms of the manuscript after every check and just before writing."""
import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[1]
A = F3 / os.environ.get("FIG3_AUDIT_SUBDIR", "results/audit_sv")  # 12-12 NOTE S-V2d: corrected audit primary; "results/audit" = frozen
OUT = F3.parents[2] / "paper/supplementary"
EXTERNAL = {"AIBL", "HABS_MK", "OASIS"}
SETNAME = {"L_random": "L-random", "L_enriched": "L-enriched", "F": "F (fresh)"}
WHY = {"n<30": "fewer than 30 people with every variable", "y constant": "outcome does not vary",
       "outcome class <10": "fewer than 10 people in an outcome class", "modifier group <10": "modifier group < 10",
       "m constant": "modifier does not vary", "x0 constant": "exposure does not vary"}
COHORT = {"A4LEARN": "A4/LEARN", "ADNI": "ADNI", "ADNI_DOD": "ADNI-DOD", "AIBL": "AIBL", "HABS": "HABS", "HABS_HD": "HABS-HD",
          "HABS_MK": "HABS (MK-6240)", "MCSA": "MCSA", "OASIS": "OASIS-3", "POINTER": "U.S. POINTER", "SCAN": "SCAN"}
TRACER = {"AV45": "florbetapir", "FBB": "florbetaben", "FMM": "flutemetamol", "PIB": "PiB", "NAV": "NAV4694",
          "AV1451": "flortaucipir", "MK6240": "MK-6240", "PI2620": "PI-2620"}
SAMPLE = {"L-random": "random", "L-enriched": "enriched", "F (fresh)": "fresh"}
SOURCE_RULE = {"abstract + full-text methods (reviewed)": "named in the abstract or the full-text Methods",
               "no full text -> abstract-named cohorts": "named in the abstract (no full text)",
               "no full text, unnamed -> ADNI": "ADNI assumed (no full text, cohort unnamed)"}
DRAFT = {"confirmed": "matches the gold standard", "narrower": "matches; the gold standard admits more readings",
         "differs": "differs from the gold standard", "refused": "no record (the agent declined)"}
GROUP = {"C2 (internal)": "internal (confirmation role)", "E (external)": "external"}
COLS1 = {"set": "sample", "binding_reading": "deciding_reading", "binding_record": "deciding_record", "n_chunks": "n_blocks",
         "n_total": "n_people", "log10_e_prereg": "log10_e_parametric", "discovered_prereg": "discovered_parametric",
         "log10_e_R1": "log10_e_permutation", "discovered_R1": "discovered_permutation",
         "raw_draft_verdict": "verdict_from_agent_draft"}
COLS2 = {"n_chunks": "n_blocks", "n_total": "n_people", "external_n": "n_people_external",
         "log10_e_prereg": "log10_e_parametric", "discovered_reading_prereg": "discovered_reading_parametric",
         "log10_e_R1": "log10_e_permutation", "discovered_reading_R1": "discovered_reading_permutation"}
COLS3 = {"spec_B": "typed_as_written", "spec_C": "typed_adjusted", "popper": "agent_qwen"}


def mapall(s, d):
    """Map every non-empty value; fail on a value without a public name."""
    bad = {v for v in s.dropna() if v != ""} - set(d)
    assert not bad, bad
    return s.map(lambda v: d[v] if isinstance(v, str) and v != "" else v)


def cohorts(v):
    return ";".join(COHORT[x] for x in v.split(";")) if isinstance(v, str) and v else v


def tracers(v):
    if not isinstance(v, str) or not v:
        return v
    out = []
    for part in v.split("|"):
        fam, _, tr = part.partition(":")
        out.append("FDG" if fam == "fdg" and not tr else {"amy": "amyloid", "tau": "tau"}[fam] + " " + TRACER[tr])
    return "; ".join(out)


def public(CLAIMS, READS, SD1, NH):
    """The four tables as published: manuscript terms for columns and values (no internal codes)."""
    CLAIMS, READS, SD1, NH = CLAIMS.copy(), READS.copy(), SD1.copy(), NH.copy()
    CLAIMS["set"] = mapall(CLAIMS["set"], SAMPLE)
    CLAIMS["source_cohorts_excluded"] = CLAIMS.source_cohorts_excluded.map(cohorts)
    CLAIMS["source_rule"] = mapall(CLAIMS.source_rule, SOURCE_RULE)
    CLAIMS["agent_draft_vs_curated"] = mapall(CLAIMS.agent_draft_vs_curated, DRAFT)
    READS["cohorts"] = READS.cohorts.map(cohorts)
    SD1["cohort"] = mapall(SD1.cohort, COHORT)
    SD1["cohort_group"] = mapall(SD1.cohort_group, GROUP)
    SD1["tracer"] = SD1.tracer.map(tracers).fillna("").replace("", "none (no PET variable in the reading)")
    for c in ("spec_B", "spec_C"):
        NH[c] = (NH[c].str.replace("under specification B", "as written", regex=False)
                  .str.replace("under specification C", "with adjustment", regex=False))
    CLAIMS, READS, NH = CLAIMS.rename(columns=COLS1), READS.rename(columns=COLS2), NH.rename(columns=COLS3)
    for df in (CLAIMS, READS, SD1, NH):
        txt = " ".join(map(str, df.columns)) + " " + " ".join(str(v) for c in df.columns if c not in ("claim", "record",
                       "deciding_record") for v in df[c].dropna().unique())
        for bad in ("prereg", "_R1", "chunk", "specification B", "specification C", "C2 (", "L-random", "AV45", "HABS_MK"):
            assert bad not in txt, bad
    return CLAIMS, READS, SD1, NH


def grp(g):
    if "subgroup" in g:
        return g["subgroup"] + (f" {g['value']}" if "value" in g else "")
    return f"{g['column']}={g['level']}"


def term(e):
    return f"[{grp(e['group'])}]" if "group" in e else f"{e['column']} {e['direction']}"


def outcome(o):
    if "level" in o:
        return f"{o['column']}={o['level']}" + (f" vs {'/'.join(o['versus'])}" if o.get("versus") else " vs rest")
    return f"{o['column']} {o['direction']}"


def describe(r):
    t = r["type"]
    if t == "comparison":
        a, b = r["exposures"]
        s = f"{term(r['exposures'][r['stronger']])} stronger than {term(r['exposures'][1 - r['stronger']])} -> {outcome(r['outcome'])}"
    else:
        s = f"{term(r['exposure'])} -> {outcome(r['outcome'])}"
    if t == "independent_association":
        s += f" | adjusted for {', '.join(r['adjust'])}"
    if t == "modification":
        s += f" | stronger {r['stronger_in']} {grp(r['modifier'])}"
    if r.get("population"):
        s += f" | in {grp(r['population'])}"
    return s


def why_untestable(rows):
    if rows.empty:
        return "required PET not available in the confirmation or external cohorts"
    if (rows.eligible & rows.source).any() and not (rows.eligible & ~rows.source).any():
        return "eligible only in the claim's source cohorts"
    w = rows.loc[~rows.source, "why"].dropna()
    if w.empty:
        return "eligible only in the claim's source cohorts"
    top = w.value_counts().index[0]
    return WHY.get(top, "model not estimable" if str(top).startswith("fit") else str(top))


def log10(x):
    return np.round(np.log10(np.clip(x.astype(float), 1e-300, 1e300)), 2)


def yn(x):
    return np.where(x.astype(bool), "yes", "no")


def main():
    claims = {json.loads(l)["claim_id"]: json.loads(l) for l in open(F3 / "lit/t_claims.jsonl")}
    reads = {json.loads(l)["claim_id"]: json.loads(l) for l in open(F3 / "lit/t_claim_readings.jsonl")}
    drafts = {json.loads(l)["claim_id"]: json.loads(l) for l in open(F3 / "lit/t_claim_records.jsonl")}
    src = pd.read_csv(F3 / "lit/t_claims_sources.csv", dtype=str).fillna("").set_index("claim_id")
    if A.name == "audit_sv":   # 12-13 (number audit): the ten paper-cohort pairs confirmed by adjudication (NOTE S-V2d) are
        for pm, coh in json.load(open(F3.parents[2] / "experiments/3_record_checks/consistency_checks/results/VAL_S_confirmed_missed.json")):   # source cohorts here too
            for cid in src.index[src.pmid == str(pm)]:
                cur = [c for c in src.at[cid, "source_cohorts"].split(";") if c]
                if coh not in cur:
                    src.at[cid, "source_cohorts"] = ";".join(cur + [coh])
    contested = set(json.load(open(F3 / "gold/contested_fig3.json"))["claim_ids"])
    T = pd.read_csv(A / "CONF_confirmed_tests.csv", dtype={"pmid": str})
    TP = pd.read_csv(A / "CONF_pperm_confirmed_tests.csv", dtype={"pmid": str})
    C, CP = (pd.read_csv(A / f"{n}_claims.csv").set_index("claim_id") for n in ("CONF_confirmed", "CONF_pperm_confirmed"))
    R, RP = (pd.read_csv(A / f"{n}_readings.csv").set_index(["claim_id", "reading"])
             for n in ("CONF_confirmed", "CONF_pperm_confirmed"))
    W = pd.read_csv(A / "CONF_raw_claims.csv").set_index("claim_id")

    # READS: readings (unique spec_key per claim, as executed)
    rows2 = []
    for cid, c in reads.items():
        seen = set()
        for r in c["readings"]:
            if "spec_key" not in r or r["spec_key"] in seen:
                continue
            seen.add(r["spec_key"])
            k = r["k"]
            key = (cid, k)
            tr = T[(T.claim_id == cid) & (T.reading == k)]
            ok = key in R.index
            row = {"claim_id": cid, "reading": k, "record": describe(r["record"]), "testable": "yes" if ok else "no",
                   "why_untestable": "" if ok else why_untestable(tr)}
            if ok:
                x, xp = R.loc[key], RP.loc[key]
                ext = tr[tr.eligible & ~tr.source & tr.p.notna()]
                row.update(n_chunks=int(x.n_chunks), n_total=int(x.n_total),
                           cohorts=";".join(sorted(ext.cohort.unique())),
                           external_n=int(ext.n[ext.cohort.isin(EXTERNAL)].sum()),
                           d_pooled=round(x.d_re, 3), d_ci_low=round(x.d_re - 1.96 * x.se_re, 3),
                           d_ci_high=round(x.d_re + 1.96 * x.se_re, 3), I2=round(x.I2, 2),
                           log10_e_prereg=float(log10(pd.Series([x.e]))[0]),
                           discovered_reading_prereg="yes" if x.disc_read else "no",
                           log10_e_R1=float(log10(pd.Series([xp.e]))[0]),
                           discovered_reading_R1="yes" if xp.disc_read else "no")
            rows2.append(row)
    READS = pd.DataFrame(rows2)

    # CLAIMS: claims
    rows1 = []
    for cid, c in claims.items():
        g = READS[READS.claim_id == cid]
        d = drafts[cid]
        row = {"claim_id": cid, "set": SETNAME[c["set"]], "pmid": c["pmid"], "claim": c["claim"],
               "convention_needed": "yes" if c["flags"] else "no", "convention_flags": ";".join(c["flags"]),
               "n_readings": len(g), "source_cohorts_excluded": src.loc[cid, "source_cohorts"],
               "source_rule": src.loc[cid, "rule"], "agent_draft_vs_curated": d["confirmation"],
               "contested_by_rater": "yes" if cid in contested else "no",
               "testable": "yes" if cid in C.index else "no"}
        if cid in C.index:
            x, xp = C.loc[cid], CP.loc[cid]
            gt = g[g.testable == "yes"]
            b = gt.loc[gt.log10_e_prereg.idxmin()]
            multi = len(gt) >= 2
            nd = int((gt.discovered_reading_prereg == "yes").sum())
            row.update(why_untestable="", n_testable_readings=len(gt), binding_reading=int(b.reading),
                       binding_record=b.record, n_chunks=int(b.n_chunks), n_total=int(b.n_total),
                       d_pooled=b.d_pooled, d_ci_low=b.d_ci_low, d_ci_high=b.d_ci_high, I2=b.I2,
                       log10_e_prereg=float(log10(pd.Series([x.e]))[0]),
                       discovered_prereg="yes" if x.disc else "no",
                       log10_e_R1=float(log10(pd.Series([xp.e]))[0]), discovered_R1="yes" if xp.disc else "no",
                       reversal="yes" if x.rev else "no",
                       log10_e_opposite=float(log10(pd.Series([x.e_flip]))[0]),
                       readings_discovered=f"{nd}/{len(gt)}",
                       discordant_readings=("yes" if 0 < nd < len(gt) else "no") if multi else "n/a (one testable reading)")
        else:
            row.update(why_untestable=g.why_untestable.value_counts().index[0] if len(g) else "")
        if cid in W.index:
            row["raw_draft_verdict"] = "discovered" if W.loc[cid, "disc"] else "not discovered"
        else:
            row["raw_draft_verdict"] = "no draft (agent declined)" if not d["raw_readings"] else "draft not testable"
        rows1.append(row)
    CLAIMS = pd.DataFrame(rows1)
    order = {"L-random": 0, "L-enriched": 1, "F (fresh)": 2}
    CLAIMS = CLAIMS.sort_values(["set", "claim_id"], key=lambda s: s.map(order) if s.name == "set" else s).reset_index(drop=True)
    READS = READS.set_index("claim_id").loc[CLAIMS.claim_id].reset_index()
    # 12-12 FC (prespecified_FC.txt): consensus fidelity of the claim's readings, two blind raters + adjudication
    fc = pd.read_csv(F3 / "fidelity/results/FC_claims.csv").set_index("claim_id")
    CLAIMS["reading_fidelity"] = CLAIMS.claim_id.map(lambda c: "every reading keeps the meaning" if fc.loc[c, "allA"] else
                                               ("every reading changes the claim" if fc.loc[c, "allC"] else
                                                ("some readings change the claim" if fc.loc[c, "anyC"] else "some readings not judgeable")))

    # SD1: tests
    ok = T[T.eligible & ~T.source & T.p.notna()][["claim_id", "reading", "chunk", "cohort", "n", "stat", "p", "e"]]
    okp = TP[TP.eligible & ~TP.source & TP.p.notna()][["claim_id", "reading", "chunk", "p", "e", "L"]]
    SD1 = ok.merge(okp, on=["claim_id", "reading", "chunk"], suffixes=("_param", "_perm"), validate="1:1")
    assert len(SD1) == len(ok) == len(okp)
    SD1.insert(4, "cohort_group", np.where(SD1.cohort.isin(EXTERNAL), "E (external)", "C2 (internal)"))
    SD1["tracer"] = SD1.chunk.str.split("|", n=1).str[1].fillna("")
    SD1 = SD1.rename(columns={"stat": "statistic_claimed_direction", "L": "permutations_used"})
    SD1["log10_e_param"] = log10(SD1.e_param)
    SD1["log10_e_perm"] = log10(SD1.e_perm)
    SD1 = SD1[["claim_id", "reading", "cohort", "cohort_group", "tracer", "n", "statistic_claimed_direction",
               "p_param", "log10_e_param", "p_perm", "permutations_used", "log10_e_perm"]]
    SD1 = SD1.sort_values(["claim_id", "reading", "cohort", "tracer"]).reset_index(drop=True)

    for df, cols in ((CLAIMS, ("n_testable_readings", "binding_reading", "n_chunks", "n_total")),
                     (READS, ("n_chunks", "n_total", "external_n"))):
        for c in cols:
            df[c] = df[c].astype("Int64")

    # checks against the analysis summaries
    SV = A.name == "audit_sv"   # 12-12 NOTE S-V2d: corrected audit
    assert (CLAIMS.discovered_prereg == "yes").sum() == int(C.disc.sum()) == (154 if SV else 155)
    assert (CLAIMS.discovered_R1 == "yes").sum() == int(CP.disc.sum()) == (161 if SV else 162)
    assert (CLAIMS.testable == "yes").sum() == (241 if SV else 242) and len(CLAIMS) == 266 and len(READS) == 851
    assert (CLAIMS.reversal == "yes").sum() == 1
    assert (CLAIMS.discordant_readings == "yes").sum() == 31
    print("raw drafts with a verdict:", int(CLAIMS.raw_draft_verdict.isin(["discovered", "not discovered"]).sum()), "(frozen 210)")

    OUT.mkdir(parents=True, exist_ok=True)
    NH = pd.read_csv(F3.parents[2] / "experiments/1_sequential_agent/health_survey/audit/results/NH_audit_supplement.tsv", sep="\t", dtype=str)
    assert len(NH) == 335
    NH["popper"] = NH.popper.str.replace("sequential POPPER", "the sequential agent (Qwen3.8-27B)", regex=False)
    # review round 2 (2026-12-02): under specification C, three papers had a test with non-positive design degrees of
    # freedom and therefore no P value; the prespecified rule counted them as not reproduced. Label them as such.
    ne = set()
    fx = F3.parents[2] / "experiments/1_sequential_agent/health_survey/audit/runs/exec_extended_q38_c/results.jsonl"
    if fx.exists() and not os.environ.get("P3_USE_RELEASE_TABLES"):
        for l in open(fx):
            r = json.loads(l)
            if r.get("status") == "ok" and r.get("p_two") is None:
                ne.add(r["plan_id"].split("_")[0])
    else:   # public release (2026-12-13): the same three papers, written from the run file by write_release_tables.py
        ne = set(pd.read_csv(F3.parents[2] / "experiments/1_sequential_agent/health_survey/audit/results/NH_specC_not_estimable.csv", dtype=str).paper_id)
    m = NH.paper_id.isin(ne) & NH.spec_C.notna()
    assert sorted(NH.paper_id[m]) == ["NH122", "NH154", "NH211"], sorted(NH.paper_id[m])
    NH.loc[m, "spec_C"] = "not estimable under specification C (counted as not reproduced)"
    # prespecified verdicts of the sequential agent with the three frontier models (agent errors = not supported)
    sys.path.insert(0, str(F3.parents[2] / "paper/figures"))
    import paperstyle as ps
    for model, lab in (("gemini_nh", "Gemini 4"), ("claude_nh", "Claude 5.5"), ("gpt_nh", "GPT 6")):   # neutral names (12-13)
        col = []
        for pid, b in zip(NH.paper_id, NH.spec_B):
            if pd.isna(b):
                col.append(np.nan)
                continue
            ok = ps.nh_pp_supported(model, pid)     # run file in the lab copy, per-claim table in the release
            col.append(f"supported by the sequential agent ({lab})" if ok else f"not supported by the sequential agent ({lab})")
        NH[f"agent_{lab.split()[0].lower()}"] = col
    k = {c: int(NH[c].str.startswith("supported").sum()) for c in ("agent_gemini", "agent_claude", "agent_gpt")}
    assert k == {"agent_gemini": 17, "agent_claude": 24, "agent_gpt": 0}, k
    CLAIMS, READS, SD1, NH = public(CLAIMS, READS, SD1, NH)
    # 2026-12-08 (author): American spelling in every column except the quoted claim text
    sys.path.insert(0, str(F3.parents[2] / "paper/figures"))
    from paperstyle import us
    for df in (CLAIMS, READS, SD1, NH):
        for c in df.columns:
            if c != "claim" and df[c].map(lambda v: isinstance(v, str)).any():
                df[c] = df[c].map(us)
    for nm, df in (("ST5_claims", CLAIMS), ("ST6_readings", READS), ("SD1_tests", SD1), ("ST1_NHANES", NH)):
        df.to_csv(OUT / f"{nm}.csv", index=False)
    write_xlsx(CLAIMS, READS, SD1, NH)
    print(f"ST5 {len(CLAIMS)} claims; ST6 {len(READS)} readings; SD1 {len(SD1)} tests; ST1 {len(NH)} NHANES papers -> {OUT}")
    print(f"checks passed ({A.name})")


README = [
    ("Supplementary Tables 1, 2, 5 and 6 and Supplementary Data 1. Table 1: published NHANES claims; Table 2: typed records and verdicts of every model and field; Tables 5 and 6 and Data 1: published Alzheimer's claims audited outside their source cohorts (Fig. 5). Supplementary Tables 3, 4 and 7 are in Supplementary Note 2.", True),
    ("", False),
    ("Contents", True),
    ("ST1_NHANES (Supplementary Table 1): one row per eligible published NHANES single-factor association paper (335): testability under the original and the extended grammar, verdicts of typed falsification as written and with a minimal adjustment set (three papers not estimable with that set, counted as not reproduced), and the verdicts of the sequential agent with Qwen3.8-27B and, with agent errors counted as not supported, with Gemini 4, Claude 5.5 and GPT 6.", False),
    ("ST2_typed_cells (Supplementary Table 2): one row per model and field (56): typed records against the correct record (the record of the correct test), verdicts departing from the correct test, and support for realistic false claims, planted signals, false localizations and true claims with simulated outcomes, with the correct test on the same units and whether the cell is within the limits of Fig. 3d (column within_limits).", False),
    ("ST5_claims (Supplementary Table 5): one row per claim (266 claims from 164 papers that the grammar can express).", False),
    ("ST6_readings (Supplementary Table 6): one row per admissible reading of a claim (851).", False),
    ("SD1_tests (Supplementary Data 1): one row per executed test, that is, one reading in one cohort-tracer block outside the claim's source cohorts (3,272).", False),
    ("", False),
    ("How to read a verdict", True),
    ("Each reading is tested in every eligible block (one cohort with one tracer of each PET family that the reading uses) of the 8 internal cohorts (confirmation role) and the 3 external cohorts, outside the claim's source cohorts. "
     "Block P values (one-sided, in the claimed direction) are converted to mixture likelihood-ratio e-values and multiplied across blocks (reading e-value). "
     "A claim's e-value is the minimum over its testable readings, so a claim is supported only if it holds under every testable reading. "
     "Supported claims are those discovered by e-BH at q = 0.10 over the 241 testable claims.", False),
    ("discovered (column names and values) = supported: the claimed direction is supported outside the source cohorts, under false-discovery-rate control. Not discovered does not mean refuted; read it with the pooled effect and its confidence interval.", False),
    ("reversal = e-BH discovery of the opposite direction (e-value of the flipped claim).", False),
    ("discordant_readings = among claims with at least two testable readings, some readings discovered and some not (reading-level e-BH, q = 0.10).", False),
    ("", False),
    ("Analyses", True),
    ("parametric (column names) = the primary analysis, with parametric block P values (OLS t, logistic Wald z).", False),
    ("permutation = robustness analysis with within-block permutation P values (Freedman-Lane; sequential Monte Carlo, h = 100, up to 10^6 permutations); all else unchanged.", False),
    ("verdict_from_agent_draft = verdict when the agent's draft record (Qwen3.8-27B with the written conventions) is executed without curation.", False),
    ("", False),
    ("Columns (ST5_claims)", True),
    ("sample: random (random literature sample), enriched (enriched sample), fresh (enriched abstracts that no model had typed before the written conventions were fixed).", False),
    ("convention_needed / convention_flags: the claim needs a written convention to map to a column of the data dictionary (approximation flags of the gold-standard record).", False),
    ("n_readings: admissible readings of the curated record. source_cohorts_excluded / source_rule: the cohorts that the source paper used, never used to test that claim, and how they were identified (named in the abstract or the full-text Methods; named in the abstract when no full text was available; ADNI assumed when no full text was available and no cohort was named); ten paper-cohort pairs that an independent reading of the papers found and adjudication confirmed are included (Supplementary Note 2).", False),
    ("agent_draft_vs_curated: the agent's draft record compared with the gold-standard record (matches; matches but the gold standard admits more readings; differs; no record). Where they differed, the gold-standard record was used.", False),
    ("contested_by_rater: one of two independent human raters judged the claim not testable; kept after adjudication (results are reported with and without these claims).", False),
    ("deciding_reading / deciding_record: the reading with the smallest e-value, which decides the claim's verdict.", False),
    ("n_blocks, n_people: blocks and people in the deciding reading's tests; d_pooled [d_ci_low, d_ci_high]: random-effects (DerSimonian-Laird) pooled standardized effect in the claimed direction (positive = as claimed) with its 95% confidence interval; I2: heterogeneity across blocks.", False),
    ("log10_e_*: log10 of the claim e-value (minimum over readings), clipped at +/-300.", False),
    ("", False),
    ("Columns (ST6_readings, SD1_tests)", True),
    ("record: readable form of the typed record: exposure direction -> outcome direction, or level versus comparison levels | adjustment | modifier | population.", False),
    ("why_untestable: the most frequent reason over the reading's blocks (eligibility: n >= 30, every variable varies, >= 10 people per outcome class and modifier group).", False),
    ("n_people_external: people from the external cohorts in the reading's tests.", False),
    ("SD1 cohort_group: internal (confirmation role) or external cohort; tracer: the tracers that define the block (none for readings without a PET variable); statistic_claimed_direction: the test statistic, signed so that positive = as claimed; p_param / p_perm: one-sided P value (parametric / permutation); permutations_used: Monte Carlo permutations at stopping.", False),
    ("", False),
    ("Columns (ST1_NHANES)", True),
    ("typed_as_written / typed_adjusted: verdict of typed falsification under the as-written specification (survey-weighted; one-sided P < 0.025) and under the adjusted specification (minimal adjustment set and Benjamini-Hochberg control at q = 0.05). agent_qwen, agent_gemini, agent_claude, agent_gpt: verdict of the sequential agent with each model (agent errors count as not supported); Qwen3.8-27B ran on all 175 claims whose exposure and outcome are standard NHANES variables, the three frontier models on the 32 claims that could be run on the public data.", False),
    ("", False),
    ("Data governance", True),
    ("All values are aggregates (counts, effects, test statistics) computed inside the data enclave; no individual-level data are included.", False),
]


def write_xlsx(CLAIMS, READS, SD1, NH):
    sys.path.insert(0, str(F3.parents[2] / "paper/_pylib"))   # project-local openpyxl (not in the analysis env)
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    for i, (txt, bold) in enumerate(README, 1):
        c = ws.cell(row=i, column=1, value=txt)
        c.font = Font(name="Arial", size=12 if i == 1 else 10, bold=bold)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 150
    head = PatternFill("solid", fgColor="E8F1FC")
    widths = {"claim": 70, "record": 60, "deciding_record": 60, "why_untestable": 34, "source_cohorts_excluded": 22,
              "convention_flags": 22, "cohorts": 30}
    CELLS = pd.read_csv(OUT / "ST2_typed_cells.csv")   # written by typed_falsification/scripts/write_st7.py
    for nm, df in (("ST1_NHANES", NH), ("ST2_typed_cells", CELLS), ("ST5_claims", CLAIMS), ("ST6_readings", READS), ("SD1_tests", SD1)):
        w = wb.create_sheet(nm)
        w.append(list(df.columns))
        for r in df.itertuples(index=False):
            w.append([None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in r])
        for j, col in enumerate(df.columns, 1):
            h = w.cell(row=1, column=j)
            h.font = Font(name="Arial", size=10, bold=True)
            h.fill = head
            h.alignment = Alignment(wrap_text=True, vertical="top")
            w.column_dimensions[get_column_letter(j)].width = widths.get(col, max(10, min(18, len(col) + 2)))
        for row in w.iter_rows(min_row=2):
            for c in row:
                c.font = Font(name="Arial", size=10)
                if df.columns[c.column - 1] in ("claim", "record", "deciding_record"):
                    c.alignment = Alignment(wrap_text=True, vertical="top")
                if df.columns[c.column - 1] in ("p_param", "p_perm"):
                    c.number_format = "0.00E+00"
        w.freeze_panes = "B2"
        w.auto_filter.ref = w.dimensions
    wb.save(OUT / "Supplementary_Tables.xlsx")


if __name__ == "__main__":
    main()
