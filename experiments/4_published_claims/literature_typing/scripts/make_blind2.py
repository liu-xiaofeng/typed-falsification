#!/usr/bin/env python3
"""Second-annotator check (b) (prereg SECOND-ANNOTATOR CHECKS): a fresh Claude instance annotates, blind to the gold,
(i) the 40 claims + 20 paraphrases of rater 1's check form and (ii) every other T-gold claim of both strata plus an
equal number of U-gold claims drawn at random (seed 20261122), shuffled together and split into 4 forms.
Writes gold/blind2/FORM_{1..4}.md (to read) and provenance/_KEY_blind2.json (item -> claim id; NOT for the annotator)."""
import json
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_check_form as mcf  # noqa: E402

SEED, NFORM = 20261122, 4


def main():
    rng = random.Random(SEED)
    A = {r["pmid"]: r for r in map(json.loads, open(ROOT / "lit/abstracts.jsonl"))}
    A.update({r["pmid"]: r for r in map(json.loads, open(ROOT / "lit/abstracts_enriched.jsonl"))})
    C = {c["claim_id"]: c for s in ("test", "enriched") for c in map(json.loads, open(ROOT / f"lit/claims_{s}.jsonl"))}
    key = json.load(open(ROOT / "gold/_KEY_check.json"))
    chk = list(key["claims"].values())
    T = sorted(k for k, c in C.items() if c["class"] == "T" and k not in chk)
    U = sorted(k for k, c in C.items() if c["class"] != "T" and k not in chk)
    items = chk + T + rng.sample(U, len(T))
    rng.shuffle(items)
    K = {f"B{i:03d}": cid for i, cid in enumerate(items, 1)}
    names = list(K)
    per = -(-len(names) // NFORM)
    hdr = ["# Blind annotation form {k} of {n} (second annotator; no gold, no model output)", "",
           "Annotate every item under `lit/GUIDELINE_v1.md` (v1 + §6.1 rules R1-R16; dictionary = its Appendix A).",
           "The claim text is final (do not re-split or re-edit it); decide its class, the reason code (U classes) or",
           "the A1 gold record list and flags (T). Context per item: source sentence, title, study population. Full abstract:",
           "`python -B scripts/show_abstract.py <PMID>`. Write one JSON line per item to `gold/blind2/fill_{k}.jsonl`:",
           '`{{"item": "B001", "class": "T|U-dict|U-form|U-vague", "reason": <code or null>, "gold": <list of A1 records or null>,',
           '"flags": [...], "note": "..."}}`  and validate with `python -B scripts/check_blind2.py gold/blind2/fill_{k}.jsonl`.', ""]
    for k in range(NFORM):
        part = names[k * per:(k + 1) * per]
        md = [h.format(k=k + 1, n=NFORM) for h in hdr]
        for it in part:
            c = C[K[it]]
            r = A[c["pmid"]]
            md += [f"### {it}  (PMID {c['pmid']}, {r['year']})", f"- **Claim:** {c['claim']}",
                   f"- Source sentence ({c['section']}): {c['source_sentence']}", f"- Title: {r['title']}",
                   f"- Study population / methods: {mcf.ctx(r)[:600]}", ""]
        if k == NFORM - 1:
            P = {p["para_id"]: p for p in map(json.loads, open(ROOT / "para/paraphrases.jsonl"))}
            md += ["## Paraphrases: does the paraphrase state the same test with the same direction as the source?",
                   "Write one line per item to `gold/blind2/fill_para.jsonl`: "
                   '`{"item": "Q01", "same_meaning": "yes|no", "note": "..."}`', ""]
            for q, pid in key["paraphrases"].items():
                md += [f"### {q}  (operator {P[pid]['op']})", f"- Source: {P[pid]['source']}",
                       f"- Paraphrase: {P[pid]['text']}", ""]
        (ROOT / f"gold/blind2/FORM_{k + 1}.md").write_text("\n".join(md) + "\n")
        print(f"FORM_{k + 1}: {len(part)} items")
    json.dump(dict(items=K, n_check=len(chk), n_T_other=len(T), n_U_random=len(T), seed=SEED),
              open(ROOT / "provenance/_KEY_blind2.json", "w"), indent=1)
    print(f"total {len(K)} (check {len(chk)}, other T {len(T)}, random U {len(T)})")


if __name__ == "__main__":
    main()
