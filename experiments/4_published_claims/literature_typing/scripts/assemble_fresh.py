#!/usr/bin/env python3
"""Assemble the FRESH confirmation set F of the A1c amendment (prereg provenance/prespecified_A1c.txt): every L-enriched
abstract in frozen order 770-1741, i.e. the abstracts after the Fig 2 external stopping cut (order 769).
  - 770-1000: annotated in wave 2 (lit/batches/enriched_751_800 ... 951_1000, rows with a >= 770), before any typing,
    never typed (beyond the stop cut);
  - 1001-1741: annotated in wave 3 (lit/batches_wave3/*.jsonl), same guideline (v1 + §6.1 + §6.2), before any F typing.
Every batch is validated with assemble_claims.check_batch (frozen compiler). Claim ids Lf<order:04d>_<k>.
Writes lit/claims_fresh.jsonl and lit/no_claim_fresh.txt. Public text only.
usage: assemble_fresh.py [--partial]     (--partial: allow missing orders; prints counts, writes nothing)"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import assemble_claims as ac  # noqa: E402
import review_F  # noqa: E402

LO, HI = 770, 1741


def main():
    partial = "--partial" in sys.argv
    A = ac.abstracts("enriched")
    files = [f for f in sorted((ROOT / "lit/batches").glob("enriched_*.jsonl")) if ac.load_batch(f)[2] >= LO]
    files += sorted((ROOT / "lit/batches_wave3").glob("enriched_*.jsonl"))
    rows, probs = [], []
    for f in files:
        _, rs, ps = ac.check_batch(f, A)
        probs += [f"{f.name}: {q}" for q in ps]
        rows += [x for x in rs if LO <= x["a"] <= HI]
    rows, review_log = review_F.apply(rows)          # §REVIEW-F (analysis-agent review; batch files unchanged)
    done = {x["a"] for x in rows}
    missing = [k for k in range(LO, HI + 1) if k not in done]
    ac.summary(rows, f"F orders {LO}-{HI} ({len(done)} abstracts annotated, {len(missing)} missing)")
    # re-check every reviewed record with the frozen compiler (same checks as the batch check)
    for x in rows:
        if "no_claim" not in x:
            probs += [f"REVIEW-F a={x['a']} {x['ref']}: {q}" for q in ac.check_record(x, ac.candidates(A[x["a"]]), "enriched")]
    if probs:
        print(f"{len(probs)} problem(s); nothing written")
        for q in probs[:50]:
            print("  ", q)
        return
    if partial:
        return
    if missing:
        raise SystemExit(f"orders missing: {missing[:20]} ...; nothing written")
    recs, noc, kk = [], [], Counter()
    for x in sorted(rows, key=lambda x: x["a"]):
        r = A[x["a"]]
        if "no_claim" in x:
            noc.append(f"{r['pmid']}\t{x['a']}\t{x['no_claim']}")
            continue
        kk[x["a"]] += 1
        cand = ac.candidates(r)
        refs = str(x["ref"]).split("+")
        allt = " ".join(s["text"] for s in r["sections"]) + " " + r["title"]
        recs.append(dict(claim_id=f"Lf{x['a']:04d}_{kk[x['a']]}", pmid=r["pmid"], split="fresh", abstract_index=x["a"],
                         sentence_ref=x["ref"], section=ac.section_of(cand[refs[0]][0]),
                         source_sentence=" ".join(cand[q][1] for q in refs), claim=x["claim"], edits=x["edits"],
                         **{"class": x["class"]}, reason=x["reason"], gold=x["gold"], flags=x["flags"],
                         cohort=sorted({m.group(0) for m in ac.lv.COH.finditer(allt)}) or ["unnamed"],
                         tracer=sorted({m.group(0).lower() for m in ac.TRACER.finditer(allt)}), note=x.get("note", ""),
                         wave=2 if x["a"] <= 1000 else 3))
    with open(ROOT / "lit/claims_fresh.jsonl", "w") as f:
        for x in recs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    open(ROOT / "lit/no_claim_fresh.txt", "w").write("\n".join(noc) + "\n")
    (ROOT / "provenance/sec_REVIEW_F_log.txt").write_text("§REVIEW-F changes applied (scripts/review_F.py):\n" + "\n".join(review_log) + "\n")
    print(f"lit/claims_fresh.jsonl: {len(recs)} claims, T {sum(x['class'] == 'T' for x in recs)}; "
          f"abstracts with a claim {len(kk)}, no_claim {len(noc)}")


if __name__ == "__main__":
    main()
