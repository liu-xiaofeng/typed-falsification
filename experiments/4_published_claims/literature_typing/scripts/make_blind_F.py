#!/usr/bin/env python3
"""§CHECK-F (prereg provenance/prespecified_A1c.txt §7): blind second annotation of the fresh set F. Items = every F
claim with gold T + an equal number of F claims with gold U drawn at random (seed 20261124), shuffled, neutral ids
F001..., split into NFORM forms (one Claude instance per form). Writes gold/blind_F/FORM_{k}.md and
provenance/_KEY_blind_F.json (item -> claim id; NOT for the annotators). Public text only."""
import json
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_check_form as mcf  # noqa: E402

SEED, NFORM = 20261124, 3


def main():
    rng = random.Random(SEED)
    A = {r["pmid"]: r for r in map(json.loads, open(ROOT / "lit/abstracts_enriched.jsonl"))}
    C = {c["claim_id"]: c for c in map(json.loads, open(ROOT / "lit/claims_fresh.jsonl"))}
    T = sorted(k for k, c in C.items() if c["class"] == "T")
    U = sorted(k for k, c in C.items() if c["class"] != "T")
    items = T + rng.sample(U, len(T))
    rng.shuffle(items)
    K = {f"F{i:03d}": cid for i, cid in enumerate(items, 1)}
    names = list(K)
    per = -(-len(names) // NFORM)
    hdr = ["# Blind annotation form {k} of {n} (second annotator; no gold, no model output)", "",
           "Annotate every item under `lit/GUIDELINE_v1.md` (v1 + §6.1 rules R1-R16 + §6.2; dictionary = its Appendix A).",
           "The claim text is final (do not re-split or re-edit it); decide its class, the reason code (U classes) or",
           "the A1 gold record list and flags (T). Context per item: source sentence, title, study population. Full abstract:",
           "`python3 -B scripts/show_abstract.py <PMID>`. Write one JSON line per item to `gold/blind_F/fill_{k}.jsonl`:",
           '`{{"item": "F001", "class": "T|U-dict|U-form|U-vague", "reason": <code or null>, "gold": <list of A1 records or null>,',
           '"flags": [...], "note": "..."}}`  and validate with `python3 -B scripts/check_blind_F.py gold/blind_F/fill_{k}.jsonl`.', ""]
    (ROOT / "gold/blind_F").mkdir(parents=True, exist_ok=True)
    for k in range(NFORM):
        part = names[k * per:(k + 1) * per]
        md = [h.format(k=k + 1, n=NFORM) for h in hdr]
        for it in part:
            c = C[K[it]]
            r = A[c["pmid"]]
            md += [f"### {it}  (PMID {c['pmid']}, {r['year']})", f"- **Claim:** {c['claim']}",
                   f"- Source sentence ({c['section']}): {c['source_sentence']}", f"- Title: {r['title']}",
                   f"- Study population / methods: {mcf.ctx(r)[:600]}", ""]
        (ROOT / f"gold/blind_F/FORM_{k + 1}.md").write_text("\n".join(md) + "\n")
        print(f"FORM_{k + 1}: {len(part)} items")
    json.dump(dict(items=K, n_T=len(T), n_U_random=len(T), seed=SEED), open(ROOT / "provenance/_KEY_blind_F.json", "w"), indent=1)
    print(f"total {len(K)} (T {len(T)}, random U {len(T)})")


if __name__ == "__main__":
    main()
