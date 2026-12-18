#!/usr/bin/env python3
"""§GOLD-FINAL step 1 (run only after rater 1 has filled the check): agreement of rater 1's blind check with the gold
(the human-expert spot check of the methods) and the adjudication sheet for Fig 3.
Reads experiments/4_published_claims/literature_typing/gold/check_claims_fill.csv, check_para_fill.csv and _KEY_check.json (opened by this script only,
after the check). Rater 1's T record is parsed from the CSV fields (conventions below); a row that does not parse is
compared by eye on the sheet.
  exposure_direction_or_group : higher | lower | a subgroup name | column=level
  outcome_direction_or_level  : worse | better | higher | lower | a level (with outcome_versus, ';'-separated)
  adjust_columns              : ';'-separated columns;  population / modifier: subgroup name, 'name value' or column=level
  a column field may list alternatives separated by '|'
Writes experiments/4_published_claims/imaging_audit/gold/user_check_agreement.txt and experiments/4_published_claims/imaging_audit/gold/user_adjudication_SHEET.md (every checked claim
where class or record differs and either side says T). The adjudicator's (X.L.) decisions go to gold/user_adjudication.json."""
import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
FX = F3.parents[2] / "experiments/4_published_claims/literature_typing"
sys.path.insert(0, str(FX / "scripts"))
import lit_gold as lg  # noqa: E402
from typed_core import compile_record  # noqa: E402

OK = {"exact", "adjust_superset", "unnamed_ok"}


def group(s):
    s = s.strip()
    if "=" in s:
        c, lv = s.split("=", 1)
        return {"column": c.strip(), "level": lv.strip()}
    parts = s.split()
    g = {"subgroup": parts[0]}
    if len(parts) > 1:
        g["value"] = float(parts[1])
    return g


def col(s):
    alts = [x.strip() for x in s.split("|") if x.strip()]
    return alts if len(alts) > 1 else alts[0]


def record(r):
    t = r["type"].strip()
    rec = {"type": t}
    ex = r["exposure_direction_or_group"].strip()
    if r["exposure_column"].strip():
        e = {"column": col(r["exposure_column"]), "direction": ex}
    else:
        e = {"group": group(ex)}
    if t == "comparison":
        rec["exposures"] = [e, {"column": col(r["exposure2_column_if_comparison"]), "direction": ex}]
        rec["stronger"] = int(r["stronger_0_or_1"])
    else:
        rec["exposure"] = e
    o = {"column": col(r["outcome_column"])}
    od = r["outcome_direction_or_level"].strip()
    if od in ("worse", "better", "higher", "lower"):
        o["direction"] = od
    else:
        o["level"] = od
        if r["outcome_versus"].strip():
            o["versus"] = [x.strip() for x in r["outcome_versus"].split(";")]
    rec["outcome"] = o
    if r["adjust_columns"].strip():
        rec["adjust"] = [x.strip() for x in r["adjust_columns"].split(";")]
    if r["population"].strip():
        rec["population"] = group(r["population"])
    if r["modifier"].strip():
        rec["modifier"] = group(r["modifier"])
        rec["stronger_in"] = r["stronger_in"].strip()
    return rec


def kappa(a, b):
    labs = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labs)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    key = json.load(open(FX / "gold/_KEY_check.json"))
    pool = {}
    for fn in ("lit/claims_test.jsonl", "lit/claims_enriched.jsonl"):
        for l in open(FX / fn):
            c = json.loads(l)
            pool[c["claim_id"]] = c
    fill = list(csv.DictReader(open(FX / "gold/check_claims_fill.csv")))
    gcls, ucls, rec_rows, sheet = [], [], [], ["# Fig 3 adjudication sheet (rater 1 check vs gold)", "",
                                                "For each item: decide keep_gold or use_user (and, if use_user, the "
                                                "record). Write decisions to experiments/4_published_claims/imaging_audit/gold/user_adjudication.json.", ""]
    for r in fill:
        if not r["class"].strip():
            continue
        cid = key["claims"][r["item"]]
        c = pool[cid]
        g, u = c["class"], r["class"].strip()
        gcls.append(g)
        ucls.append(u)
        verdict = None
        if g == "T" and u == "T":
            try:
                specs = [compile_record(x, "A1", lg.COLUMNS) for x in lg.expand(record(r))]
                verdict = "match" if all(lg.match(s, c) in OK for s in specs) else "differs"
            except Exception as e:  # noqa: BLE001
                verdict = f"unparsed ({type(e).__name__})"
            rec_rows.append(verdict)
        if (g == "T" or u == "T") and (g != u or verdict != "match"):
            sheet += [f"## {r['item']} = {cid} (PMID {c['pmid']})", f"- claim: {c['claim']}",
                      f"- gold: class {g}; " + (f"records {json.dumps(c['gold'])}" if g == "T" else f"reason {c['reason']}"),
                      f"- rater 1: class {u}; row {json.dumps({k: v for k, v in r.items() if v and k not in ('item', 'pmid', 'claim')})}",
                      f"- automatic comparison: {verdict or 'class differs'}", ""]
    n = len(gcls)
    tu = lambda x: ["T" if v == "T" else "U" for v in x]  # noqa: E731
    lines = [f"claims filled {n}/40", f"4-class agreement {sum(a == b for a, b in zip(gcls, ucls))}/{n}; "
             f"kappa {kappa(gcls, ucls):.3f}", f"T vs U kappa {kappa(tu(gcls), tu(ucls)):.3f}",
             f"records among both-T: {dict((v, rec_rows.count(v)) for v in set(rec_rows))}"]
    pf = list(csv.DictReader(open(FX / "gold/check_para_fill.csv")))
    P = {json.loads(l)["para_id"]: json.loads(l) for l in open(FX / "para/paraphrases.jsonl")}
    ans = [(r, P[key["paraphrases"][r["item"]]]) for r in pf if r["same_meaning_yes_no"].strip()]
    lines.append(f"paraphrases answered {len(ans)}/20; judged same meaning "
                 f"{sum(r['same_meaning_yes_no'].strip().lower().startswith('y') for r, _ in ans)}")
    (F3 / "gold").mkdir(exist_ok=True)
    (F3 / "gold/user_check_agreement.txt").write_text("\n".join(lines) + "\n")
    (F3 / "gold/user_adjudication_SHEET.md").write_text("\n".join(sheet) + "\n")
    print("\n".join(lines))
    print(f"adjudication items: {sum(1 for s in sheet if s.startswith('## '))}")


if __name__ == "__main__":
    main()
