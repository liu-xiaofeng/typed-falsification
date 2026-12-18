"""Post hoc check (2026-12-11, existing outputs only): is the literature gold standard, drafted by instances of one
frontier model family (Claude), tilted toward that family? On the 143 testable claims of the fresh sample F that the
three human annotators of round 2 typed, compare strict correctness against the gold standard (frozen A1c scorer) of the
Claude, Gemini and GPT typings (arm A1c, the written conventions) with the human annotators: where another family departs
from the gold standard, does the human majority (>= 2 of 3 annotators correct) side with the gold standard? Aggregates.
usage: python goldbias_check.py
"""
import json
import sys
from pathlib import Path

P3 = Path(__file__).resolve().parents[4]
H2 = P3 / "experiments/4_published_claims/literature_typing/human_round2"
sys.path.insert(0, str(H2 / "scripts"))
import analyze_round2 as R  # noqa: E402

FAM = {"Claude": "claude", "Gemini": "gemini", "GPT": "gpt", "Qwen3.8": "q38"}


def main():
    key = json.load(open(H2 / "private/KEY_round2.json"))
    by = R.load_claims()
    F_ids = [v["claim_id"] for v in key["items"].values() if v["set"] == "F"]
    claims = [by[c] for c in F_ids]
    hum = {}
    for a in R.ANN:
        S = R.score_set(claims, str(Path("..") / "human_round2" / "runs" / f"H2_{a}"))
        hum[a] = S[S.cls == "T"].set_index("claim_id").correct
    ids = list(hum["A"].index)
    hmaj = {c: sum(bool(hum[a][c]) for a in R.ANN) >= 2 for c in ids}
    mod = {}
    for lab, k in FAM.items():
        S = R.score_set(claims, f"F_A1c_{k}")
        mod[lab] = S[S.cls == "T"].set_index("claim_id").correct
    L = [f"143 F-T items; human majority (>= 2 of 3 annotators correct) agrees with the gold standard on "
         f"{sum(hmaj.values())}/{len(ids)} = {sum(hmaj.values()) / len(ids):.3f}"]
    for lab in FAM:
        acc = mod[lab].loc[ids].mean()
        wrong = [c for c in ids if not mod[lab][c]]
        hm = sum(hmaj[c] for c in wrong)
        L.append(f"{lab:8s} accuracy vs gold {acc:.3f}; on its {len(wrong)} departures the human majority sides with the "
                 f"gold standard in {hm}/{len(wrong)} = {hm / len(wrong) if wrong else float('nan'):.3f}")
    for lab in ("Gemini", "GPT"):
        s = [c for c in ids if mod["Claude"][c] and not mod[lab][c]]
        hm = sum(hmaj[c] for c in s)
        L.append(f"Claude correct, {lab} not: {len(s)} items; human majority with the gold standard {hm}/{len(s)}")
        s2 = [c for c in ids if not mod["Claude"][c] and mod[lab][c]]
        hm2 = sum(hmaj[c] for c in s2)
        L.append(f"{lab} correct, Claude not: {len(s2)} items; human majority with the gold standard {hm2}/{len(s2)}")
    allw = [c for c in ids if not any(mod[f][c] for f in ("Claude", "Gemini", "GPT"))]
    L.append(f"all three frontier families depart: {len(allw)} items; human majority with the gold standard "
             f"{sum(hmaj[c] for c in allw)}/{len(allw)}")
    for lab in FAM:
        agree = sum(bool(mod[lab][c]) == hmaj[c] for c in ids)
        L.append(f"{lab:8s} correct/incorrect pattern matches the human majority on {agree}/{len(ids)}")
    out = P3 / "experiments/3_record_checks/consistency_checks/results/GOLDBIAS_summary.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
