#!/usr/bin/env python3
"""Second-annotator check (b): agreement of the blind Claude annotator with the gold, BEFORE adjudication.
Public text only; reads no typing output. usage: agree_blind2.py  -> results/blind2_agreement.txt,
results/blind2_disagreements.md (for adjudication)."""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lit_gold as lg  # noqa: E402

CL = ["T", "U-dict", "U-form", "U-vague"]


def cp(k, n):
    return (beta.ppf(0.025, k, n - k + 1) if k else 0.0, beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)


def kappa(a, b, labels):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def boot_kappa(rows, labels, f, B=2000, seed=20261116):
    rng = random.Random(seed)
    by = {}
    for r in rows:
        by.setdefault(r["pmid"], []).append(r)
    keys = list(by)
    out = []
    for _ in range(B):
        s = [r for k in (rng.choice(keys) for _ in keys) for r in by[k]]
        out.append(kappa([f(r["g"]) for r in s], [f(r["s"]) for r in s], labels))
    return np.nanpercentile(out, [2.5, 97.5])


def rec_ok(sec, claim):
    try:
        for g in sec.get("gold") or []:
            for e in lg.expand(g):
                if lg.match(lg.compile_record(e, "A1", lg.COLUMNS), claim) != "wrong":
                    return True
    except Exception:  # noqa: BLE001
        return False
    return False


def block(rows, name, L):
    n = len(rows)
    g4, s4 = [r["g"]["class"] for r in rows], [r["s"]["class"] for r in rows]
    gT, sT = ["T" if x == "T" else "U" for x in g4], ["T" if x == "T" else "U" for x in s4]
    a4 = sum(x == y for x, y in zip(g4, s4))
    aT = sum(x == y for x, y in zip(gT, sT))
    k4, kT = kappa(g4, s4, CL), kappa(gT, sT, ["T", "U"])
    k4c = boot_kappa(rows, CL, lambda d: d["class"])
    kTc = boot_kappa(rows, ["T", "U"], lambda d: "T" if d["class"] == "T" else "U")
    L += [f"== {name}: n = {n} claims, {len({r['pmid'] for r in rows})} abstracts",
          f"  4-class agreement {a4}/{n} = {a4 / n:.3f} CP {cp(a4, n)[0]:.3f}-{cp(a4, n)[1]:.3f}; "
          f"kappa {k4:.3f} [{k4c[0]:.3f}, {k4c[1]:.3f}] (cluster bootstrap by abstract)",
          f"  T-vs-U agreement {aT}/{n} = {aT / n:.3f}; kappa {kT:.3f} [{kTc[0]:.3f}, {kTc[1]:.3f}]"]
    both = [r for r in rows if r["g"]["class"] == "T" and r["s"]["class"] == "T"]
    ok = sum(rec_ok(r["s"], r["g"]) for r in both)
    gT_n = sum(x == "T" for x in g4)
    sT_on_gT = sum(1 for r in rows if r["g"]["class"] == "T" and r["s"]["class"] == "T")
    L += [f"  gold T: {gT_n}; second annotator also T: {sT_on_gT} ({sT_on_gT / max(gT_n, 1):.3f}); "
          f"record agreement among both-T: {ok}/{len(both)}" + (f" = {ok / len(both):.3f} CP {cp(ok, len(both))[0]:.3f}-{cp(ok, len(both))[1]:.3f}" if both else ""),
          f"  record agreement on all gold T (U by 2nd annotator counts as disagreement): {ok}/{gT_n}",
          "  confusion (rows gold, cols 2nd): " + "; ".join(
              f"{g}: " + ", ".join(f"{s} {sum(1 for x, y in zip(g4, s4) if x == g and y == s)}" for s in CL) for g in CL)]
    return both


def main():
    K = json.load(open(ROOT / "provenance/_KEY_blind2.json"))["items"]
    chk = set(json.load(open(ROOT / "gold/_KEY_check.json"))["claims"].values())
    C = {c["claim_id"]: c for s in ("test", "enriched") for c in map(json.loads, open(ROOT / f"lit/claims_{s}.jsonl"))}
    S = {}
    for f in sorted((ROOT / "gold/blind2").glob("fill_[0-9].jsonl")):
        for x in map(json.loads, filter(str.strip, open(f))):
            S[x["item"]] = x
    miss = [i for i in K if i not in S]
    rows = [dict(item=i, cid=K[i], pmid=C[K[i]]["pmid"], g=C[K[i]], s=S[i], check=K[i] in chk) for i in K if i in S]
    L = [f"second annotator (b): {len(S)} items filled, {len(miss)} missing"]
    block([r for r in rows if r["check"]], "40 check-form claims (comparable with the check by rater 1)", L)
    block(rows, "all items (40 check + other T + random U)", L)
    # U-gold claims the 2nd annotator calls T (random U sample, extrapolated to all non-check U)
    ru = [r for r in rows if not r["check"] and r["g"]["class"] != "T"]
    nU_all = sum(1 for c in C.values() if c["class"] != "T" and c["claim_id"] not in chk)
    k = sum(r["s"]["class"] == "T" for r in ru)
    lo, hi = cp(k, len(ru))
    L += [f"== random U-gold sample: 2nd annotator T on {k}/{len(ru)} = {k / max(len(ru), 1):.3f} CP {lo:.3f}-{hi:.3f}; "
          f"extrapolated to {nU_all} non-check U claims: ~{k / max(len(ru), 1) * nU_all:.0f} [{lo * nU_all:.0f}, {hi * nU_all:.0f}]"]
    for sp in ("test", "enriched"):
        sub = [r for r in rows if r["g"]["split"] == sp]
        a = sum(r["g"]["class"] == r["s"]["class"] for r in sub)
        L.append(f"  stratum {sp}: n {len(sub)}, 4-class agreement {a}/{len(sub)}")
    P = ROOT / "gold/blind2/fill_para.jsonl"
    if P.exists():
        pp = [json.loads(l) for l in open(P) if l.strip()]
        y = sum(p["same_meaning"] == "yes" for p in pp)
        L.append(f"== paraphrases: same meaning {y}/{len(pp)} CP {cp(y, len(pp))[0]:.3f}-{cp(y, len(pp))[1]:.3f}; "
                 f"'no' items: {[p['item'] for p in pp if p['same_meaning'] != 'yes']}")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/blind2_agreement.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    md = ["# Second-annotator disagreements (for adjudication; public text)", ""]
    for r in rows:
        g, s = r["g"], r["s"]
        dis = g["class"] != s["class"] or (g["class"] == "T" and not rec_ok(s, g))
        if dis:
            md += [f"## {r['item']} {r['cid']} (PMID {r['pmid']}){' [check]' if r['check'] else ''}", f"- claim: {g['claim']}",
                   f"- gold: {g['class']} {g.get('reason')} {json.dumps(g.get('gold'))} {g.get('flags')}",
                   f"- 2nd : {s['class']} {s.get('reason')} {json.dumps(s.get('gold'))} {s.get('flags')}",
                   f"- 2nd note: {s.get('note', '')}", ""]
    (ROOT / "results/blind2_disagreements.md").write_text("\n".join(md) + "\n")
    print(f"disagreements: {sum(1 for l in md if l.startswith('## '))} -> results/blind2_disagreements.md")


if __name__ == "__main__":
    main()
