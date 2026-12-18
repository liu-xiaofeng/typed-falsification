#!/usr/bin/env python3
"""Second human rater (added 2026-11-17 after the stage-1 freeze; a reliability analysis, not a confirmatory step).
Same 40 claims + 20 paraphrases as the check by rater 1, same blind form (check_rater2/). Provenance (corresponding author, 2026-11-17):
both checks were filled by humans and transferred to the server with an AI tool.
Reports: rater 2 vs gold, rater 2 vs rater 1 (4-class and T-vs-U Cohen kappa, reason codes, records among both-T with the
frozen compiler, paraphrases), and the overlap of the two raters' notes (independence check: share of notes with token
Jaccard >= 0.5). Writes experiments/4_published_claims/imaging_audit/gold/rater2_agreement.txt and experiments/4_published_claims/imaging_audit/gold/rater2_adjudication_SHEET.md (testable
claims where rater 2 differs from the gold in class or record)."""
import csv
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
FX = F3.parents[2] / "experiments/4_published_claims/literature_typing"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(FX / "scripts"))
import lit_gold as lg  # noqa: E402
from score_user_check import OK, kappa, record  # noqa: E402
from typed_core import compile_record  # noqa: E402

R1 = FX / "gold/check_rater1_20261117"
R2 = F3.parents[2] / "check_rater2"


def rows(p):
    return {r["item"]: r for r in csv.DictReader(open(p, encoding="utf-8-sig"))}


def specs(r):
    return [compile_record(x, "A1", lg.COLUMNS) for x in lg.expand(record(r))]


def rec_match(ra, rb, claim):
    """records of two raters agree: every alternative of each matches the other's record (frozen matching rules)."""
    try:
        sa, sb = specs(ra), specs(rb)
    except Exception as e:  # noqa: BLE001
        return f"unparsed ({type(e).__name__})"
    ca = {**claim, "gold": [record(rb)]}
    cb = {**claim, "gold": [record(ra)]}
    ok = all(lg.match(s, ca) in OK for s in sa) and all(lg.match(s, cb) in OK for s in sb)
    return "match" if ok else "differs"


def gold_match(r, claim):
    try:
        return "match" if all(lg.match(s, claim) in OK for s in specs(r)) else "differs"
    except Exception as e:  # noqa: BLE001
        return f"unparsed ({type(e).__name__})"


def jacc(a, b):
    ta, tb = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    return len(ta & tb) / max(1, len(ta | tb))


def main():
    key = json.load(open(FX / "gold/_KEY_check.json"))
    pool = {}
    for fn in ("lit/claims_test.jsonl", "lit/claims_enriched.jsonl"):
        for l in open(FX / fn):
            c = json.loads(l)
            pool[c["claim_id"]] = c
    r1, r2 = rows(R1 / "check_claims_fill.csv"), rows(R2 / "rater2_check_claims_fill.csv")
    tu = lambda x: ["T" if v == "T" else "U" for v in x]  # noqa: E731
    g, a, b = [], [], []
    rec_g, rec_12, reason_g, reason_12, sheet, sim = [], [], [], [], ["# Rater 2 adjudication sheet (vs gold)", ""], []
    for item in sorted(r2):
        c = pool[key["claims"][item]]
        x1, x2 = r1[item], r2[item]
        c1, c2 = x1["class"].strip(), x2["class"].strip()
        g.append(c["class"])
        a.append(c1)
        b.append(c2)
        sim.append(jacc(x1["note"], x2["note"]))
        if c["class"] != "T" and c2 == c["class"]:
            reason_g.append((c["reason"] or "") == x2["reason"].strip())
        if c1 != "T" and c2 == c1:
            reason_12.append(x1["reason"].strip() == x2["reason"].strip())
        vg = gold_match(x2, c) if (c["class"] == "T" and c2 == "T") else None
        if vg:
            rec_g.append(vg)
        if c1 == "T" and c2 == "T":
            rec_12.append(rec_match(x1, x2, c))
        if (c["class"] == "T" or c2 == "T") and (c["class"] != c2 or vg != "match"):
            sheet += [f"## {item} = {c['claim_id']} (PMID {c['pmid']})", f"- claim: {c['claim']}",
                      f"- gold: class {c['class']}; " + (f"records {json.dumps(c['gold'])}" if c["class"] == "T"
                                                          else f"reason {c['reason']}"),
                      f"- rater 2: class {c2}; row {json.dumps({k: v for k, v in x2.items() if v and k not in ('item', 'pmid', 'claim')}, ensure_ascii=False)}",
                      f"- rater 1: class {c1}; row {json.dumps({k: v for k, v in x1.items() if v and k not in ('item', 'pmid', 'claim')}, ensure_ascii=False)}",
                      f"- automatic comparison with gold: {vg or 'class differs'}", ""]
    cnt = lambda v: {k: v.count(k) for k in sorted(set(v))}  # noqa: E731
    n = len(b)
    lines = [
        "Second rater (claims 40, paraphrases 20)",
        f"rater 2 vs gold:    4-class {sum(x == y for x, y in zip(g, b))}/{n}, kappa {kappa(g, b):.3f}; T-vs-U kappa "
        f"{kappa(tu(g), tu(b)):.3f}; reason code (same U class) {sum(reason_g)}/{len(reason_g)}; records among both-T {cnt(rec_g)}",
        f"rater 2 vs rater 1: 4-class {sum(x == y for x, y in zip(a, b))}/{n}, kappa {kappa(a, b):.3f}; T-vs-U kappa "
        f"{kappa(tu(a), tu(b)):.3f}; reason code (same U class) {sum(reason_12)}/{len(reason_12)}; records among both-T {cnt(rec_12)}",
        f"rater 1 vs gold:    4-class {sum(x == y for x, y in zip(g, a))}/{n}, kappa {kappa(g, a):.3f}; T-vs-U kappa {kappa(tu(g), tu(a)):.3f}",
        f"T calls: gold {g.count('T')}, rater 1 {a.count('T')}, rater 2 {b.count('T')}",
        f"independence: note token-Jaccard rater1 vs rater2 median {sorted(sim)[len(sim) // 2]:.2f}; notes with Jaccard >= 0.5: "
        f"{sum(s >= 0.5 for s in sim)}/{n}"]
    p1, p2 = rows(R1 / "check_para_fill.csv"), rows(R2 / "rater2_check_para_fill.csv")
    y = lambda r: r["same_meaning_yes_no"].strip().lower().startswith("y")  # noqa: E731
    lines.append(f"paraphrases: rater 2 same meaning {sum(y(r) for r in p2.values())}/20; rater 1 "
                 f"{sum(y(r) for r in p1.values())}/20; raters agree {sum(y(p1[k]) == y(p2[k]) for k in p2)}/20")
    no = [k for k in sorted(p2) if not y(p2[k])]
    lines.append(f"paraphrases rater 2 judged NOT same meaning: {no}")
    (F3 / "gold/rater2_agreement.txt").write_text("\n".join(lines) + "\n")
    (F3 / "gold/rater2_adjudication_SHEET.md").write_text("\n".join(sheet) + "\n")
    print("\n".join(lines))
    print(f"rater-2 adjudication items: {sum(1 for s in sheet if s.startswith('## '))}")


if __name__ == "__main__":
    main()
