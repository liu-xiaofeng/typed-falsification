"""XF-1 analysis (amendment of prespecified_A1c.txt): cross-family reference for the 293 claims of human round 2 and the
F-T typing accuracies against it. Implements the rule written in the amendment:
  agree(X, Y): same class; for T, every record of X (expanded alternatives, compiled with the frozen A1 compiler) is strictly
  correct against Y taken as the gold record list, and vice versa.
  reference = gold standard if Gemini or GPT agrees with it; else the Gemini annotation if Gemini and GPT agree; else none.
Accuracy: strict (every alternative correct, verdict exact or adjust_superset) on the 143 F-T items whose reference is T,
for every model typed with the conventions (runs/F_A1c_<key>) and the three human annotators of round 2, against the gold
standard and against the reference on the same items. Aggregates only.
usage: python analyze_xf.py [--families gemini,gpt]
"""
import argparse
import json
import sys
from pathlib import Path

VAL = Path(__file__).resolve().parents[1]
P3 = VAL.parents[2]
EXT = P3 / "experiments/4_published_claims/literature_typing"
sys.path.insert(0, str(EXT / "scripts"))
sys.path.insert(0, str(P3 / "typed_falsification/scripts"))
import lit_gold as lg  # noqa: E402
from typed_core import compile_record  # noqa: E402

OK = {"exact", "adjust_superset", "unnamed_ok"}
MODELS = ["claude", "gemini", "gpt", "q38", "w30", "gemma4", "g4_26b", "g4_e4b", "glimmer", "huatuo3",
          "medgemma15", "mg2_26b", "mg2_e4b", "q4_35b"]


def compile_all(records):
    specs = []
    for g in records or []:
        for r in lg.expand(g):
            specs.append(compile_record(r, "A1", lg.COLUMNS))
    return specs


def strict(records, ref):
    """every alternative of `records` correct against `ref` (dict with gold list and flags)."""
    try:
        specs = compile_all(records)
        if not specs:
            return False
        claim = {"class": "T", "gold": ref["gold"], "flags": ref.get("flags") or []}
        return all(lg.match(s, claim) in OK for s in specs)
    except Exception:  # noqa: BLE001
        return False


def agree(x, y):
    if x is None or y is None or x.get("class") != y.get("class"):
        return False
    if x["class"] != "T":
        return True
    return strict(x.get("gold"), y) and strict(y.get("gold"), x)


def load_answers():
    key = json.load(open(VAL / "private/KEY_xf.json"))["items"]
    gem, gpt = {}, {}
    f = VAL / "results/xf_xgemini.jsonl"
    if f.exists():
        for x in open(f):
            r = json.loads(x)
            if isinstance(r.get("parsed"), dict):
                gem[key[r["custom_id"]]] = r["parsed"]
    for f in sorted((VAL / "codex_tasks/xf/answers").glob("form_*.jsonl")):
        for x in open(f):
            x = x.strip()
            if x:
                r = json.loads(x)
                if isinstance(r.get("answer"), dict):
                    gpt[key[r["id"]]] = r["answer"]
    return key, gem, gpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="gemini,gpt")
    a = ap.parse_args()
    fams = a.families.split(",")
    key, gem, gpt = load_answers()
    claims = {}
    for s in ("fresh", "test", "enriched"):
        for x in open(EXT / f"lit/claims_{s}.jsonl"):
            c = json.loads(x)
            claims[c["claim_id"]] = c
    k2 = json.load(open(EXT / "human_round2/private/KEY_round2.json"))["items"]
    F_T = [v["claim_id"] for v in k2.values() if v["set"] == "F" and claims[v["claim_id"]]["class"] == "T"]
    cids = sorted(key.values())
    gold = {c: {"class": claims[c]["class"], "gold": claims[c].get("gold"), "flags": claims[c].get("flags")} for c in cids}
    L = [f"XF-1: 293 items; Gemini answers {len(gem)}, GPT answers {len(gpt)}; families used {fams}"]
    pairs = [("gold", "Gemini", gold, gem), ("gold", "GPT", gold, gpt), ("Gemini", "GPT", gem, gpt)]
    for na, nb, A, B in pairs:
        both = [c for c in cids if c in A and c in B]
        if not both:
            continue
        cls = sum(A[c].get("class") == B[c].get("class") for c in both)
        rec = sum(agree(A[c], B[c]) for c in both)
        L.append(f"  {na} vs {nb}: class agreement {cls}/{len(both)}; class and record agreement {rec}/{len(both)}")
    ref, none = {}, 0
    for c in cids:
        g_gem = "gemini" in fams and c in gem and agree(gold[c], gem[c])
        g_gpt = "gpt" in fams and c in gpt and agree(gold[c], gpt[c])
        if g_gem or g_gpt:
            ref[c] = gold[c]
        elif "gemini" in fams and "gpt" in fams and c in gem and c in gpt and agree(gem[c], gpt[c]):
            ref[c] = gem[c]
        else:
            none += 1
    L.append(f"reference: gold standard kept {sum(1 for c in ref if ref[c] is gold[c])}, replaced by the other two "
             f"families {sum(1 for c in ref if ref[c] is not gold[c])}, no majority {none}")
    items = [c for c in F_T if c in ref and ref[c]["class"] == "T"]
    L.append(f"F-T items scored against both (reference class T): {len(items)} of {len(F_T)}")
    rows = []
    for m in MODELS + ["H2_A", "H2_B", "H2_C"]:
        d = (EXT / "human_round2/runs" / m) if m.startswith("H2_") else (EXT / "runs" / f"F_A1c_{m}")
        if not d.exists():
            continue
        vg = vr = 0
        for c in items:
            f = d / f"{c}.json"
            r = json.load(open(f)) if f.exists() else {"status": "missing"}
            recs = [r["record"]] if r.get("status") == "ok" else []
            vg += bool(recs) and strict(recs, gold[c])
            vr += bool(recs) and strict(recs, ref[c])
        rows.append((m, vg / len(items), vr / len(items)))
    L.append(f"{'who':12s} {'vs gold':>8s} {'vs reference':>13s}")
    for m, g, r in sorted(rows, key=lambda x: -x[2]):
        L.append(f"{m:12s} {g:8.3f} {r:13.3f}")
    hum = [r for r in rows if r[0].startswith("H2_")]
    if hum:
        L.append(f"{'human mean':12s} {sum(h[1] for h in hum) / len(hum):8.3f} {sum(h[2] for h in hum) / len(hum):13.3f}")
    top_g = sorted(m for m, g, r in rows if g >= 0.85 and not m.startswith("H2_"))
    top_r = sorted(m for m, g, r in rows if r >= 0.85 and not m.startswith("H2_"))
    cl = next((x for x in rows if x[0] == "claude"), None)
    L.append(f"models >= 0.85: vs gold {top_g}; vs reference {top_r}")
    if cl and "gemini" in fams and "gpt" in fams:
        met = abs(cl[2] - cl[1]) < 0.05 and top_g == top_r
        L.append("reading: " + ("the result does not depend on the family that drafted the gold standard." if met else
                                "the cross-family results are reported beside the original ones."))
    out = VAL / "results/XF_summary.txt"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
