#!/usr/bin/env python3
"""Assemble and check Part L annotation batches (guideline v1 §4). Public text only.
usage: assemble_claims.py --check lit/batches/test_001_040.jsonl     -> validate one batch, print problems + counts
       assemble_claims.py                                             -> validate all batches; write lit/claims_test.jsonl,
          lit/claims_enriched.jsonl (cut by the E7 stopping rule), lit/no_claim_{test,enriched}.txt, lit/enriched_cut.json
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lit_gold as lg  # noqa: E402
import lit_view as lv  # noqa: E402

EDITS = {"split", "abbrev", "pronoun", "population_prefix"}
CAP = {"test": 3, "enriched": 5}
T_STOP = 100
TRACER = re.compile(r"\b(PiB|PIB|florbetapir|AV-?45|florbetaben|FBB|flutemetamol|NAV4694|flortaucipir|AV-?1451|T807|"
                    r"MK-?6240|PI-?2620|RO-?948|PBB3|THK-?5351|FDG)\b", re.I)


def abstracts(split):
    if split == "enriched":
        return {r["order"]: r for r in map(json.loads, open(ROOT / "lit/abstracts_enriched.jsonl"))}
    R = [r for r in map(json.loads, open(ROOT / "lit/abstracts.jsonl")) if r["split"] == split]
    return {k: r for k, r in enumerate(R, start=1)}


def candidates(r):
    secs = r["sections"]
    if any(s["label"] for s in secs):
        cand = [s for s in secs if s["label"] and lv.RES.search(s["label"]) and not lv.SKIP.search(s["label"])] or secs[1:]
        out = []
        for s in cand:
            out += [(s["label"], x) for x in lv.sentences(s["text"])]
    else:
        ss = lv.sentences(" ".join(s["text"] for s in secs))
        h = len(ss) // 2
        out = [("", x) if i >= h else (None, x) for i, x in enumerate(ss)]   # None = outside the E1 region
    return {f"s{i + 1}": v for i, v in enumerate(out)}


def section_of(label):
    if label is None:
        return None
    return "conclusions" if re.search(r"conclu|interpret|discussion|significance|implication", label, re.I) else (
        "results" if label else "unlabelled")


def check_record(x, cand, split):
    p = []
    if "no_claim" in x:
        return p
    for k in ("a", "ref", "claim", "edits", "class", "reason", "gold", "flags"):
        if k not in x:
            p.append(f"missing field {k}")
    if p:
        return p
    refs = str(x["ref"]).split("+")
    if any(r not in cand for r in refs):
        p.append(f"ref {x['ref']} not in the candidate list")
    elif any(cand[r][0] is None for r in refs):
        p.append(f"ref {x['ref']} lies outside the E1 region (first half of an unstructured abstract)")
    if x["class"] not in lg.CLASSES:
        p.append(f"class {x['class']!r}")
    elif x["class"] == "T":
        if x["reason"] is not None:
            p.append("T must have reason null")
        if not x["gold"]:
            p.append("T needs a gold list")
        else:
            try:
                lg.gold_specs(x)
            except lg.Invalid as e:
                p.append(f"gold does not compile: {e}")
            except Exception as e:  # noqa: BLE001
                p.append(f"gold error: {type(e).__name__}: {e}")
    else:
        if x["reason"] not in lg.REASONS[x["class"]]:
            p.append(f"reason {x['reason']!r} not allowed for {x['class']}")
        if x["gold"]:
            p.append("U classes take gold null")
    if set(x["edits"]) - EDITS:
        p.append(f"edits {set(x['edits']) - EDITS}")
    if set(x["flags"]) - lg.FLAGS:
        p.append(f"flags {set(x['flags']) - lg.FLAGS}")
    if x["class"] != "T" and x["flags"]:
        p.append("flags are for T claims only")
    return p


def load_batch(path):
    split, a, b = re.match(r"(test|enriched)_(\d+)_(\d+)\.jsonl$", Path(path).name).groups()
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return split, int(a), int(b), rows


def check_batch(path, A=None):
    split, a, b, rows = load_batch(path)
    A = A or abstracts(split)
    probs = []
    per = Counter()
    seen = set()
    for i, x in enumerate(rows, start=1):
        if not isinstance(x.get("a"), int) or not a <= x["a"] <= b:
            probs.append(f"line {i}: abstract index {x.get('a')} outside {a}-{b}")
            continue
        seen.add(x["a"])
        if "no_claim" not in x:
            per[x["a"]] += 1
        for q in check_record(x, candidates(A[x["a"]]), split):
            probs.append(f"line {i} (a={x['a']} {x.get('ref')}): {q}")
    for k in range(a, b + 1):
        if k in A and k not in seen:
            probs.append(f"abstract {k}: neither claims nor no_claim")
    for k, n in per.items():
        if n > CAP[split]:
            probs.append(f"abstract {k}: {n} claims > cap {CAP[split]}")
    return split, rows, probs


def summary(rows, label):
    cl = [x for x in rows if "no_claim" not in x]
    c = Counter(x["class"] for x in cl)
    print(f"{label}: {len(cl)} claims; no_claim abstracts {sum('no_claim' in x for x in rows)}; classes {dict(c)}")
    print("   reasons:", dict(Counter(f"{x['class']}:{x['reason']}" for x in cl if x["class"] != "T").most_common()))
    print("   T flags:", dict(Counter(f for x in cl if x["class"] == "T" for f in x["flags"])))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--check":
        split, rows, probs = check_batch(sys.argv[2])
        print(f"{len(probs)} problem(s)")
        for q in probs:
            print("  ", q)
        summary(rows, Path(sys.argv[2]).name)
        return
    out = {"test": [], "enriched": []}
    allprobs = []
    for f in sorted((ROOT / "lit/batches").glob("*.jsonl")):
        split, rows, probs = check_batch(f)
        allprobs += [f"{f.name}: {q}" for q in probs]
        out[split] += rows
    if allprobs:
        print(f"{len(allprobs)} problem(s); nothing written")
        for q in allprobs:
            print("  ", q)
        return
    for split in ("test", "enriched"):
        A = abstracts(split)
        rows = sorted(out[split], key=lambda x: x["a"])
        done = {x["a"] for x in rows}
        if split == "enriched":
            cum, stop, k = 0, None, 0
            while k + 1 in done:
                k += 1
                cum += sum(1 for x in rows if x["a"] == k and x.get("class") == "T")
                if cum >= T_STOP:
                    stop = k
                    break
            cut = dict(T_stop=T_STOP, stop_order=stop, contiguous_annotated=k, cumulative_T=cum,
                       annotated_beyond_stop=sorted(a for a in done if stop and a > stop))
            json.dump(cut, open(ROOT / "lit/enriched_cut.json", "w"), indent=1)
            print(f"enriched: contiguous annotated 1-{k}, cumulative T {cum}, stop at order {stop}")
            rows = [x for x in rows if x["a"] <= (stop or k)]
        recs, noc, kk = [], [], Counter()
        for x in rows:
            r = A[x["a"]]
            if "no_claim" in x:
                noc.append(f"{r['pmid']}\t{x['a']}\t{x['no_claim']}")
                continue
            kk[x["a"]] += 1
            cand = candidates(r)
            refs = str(x["ref"]).split("+")
            allt = " ".join(s["text"] for s in r["sections"]) + " " + r["title"]
            recs.append(dict(claim_id=f"L{split[0]}{x['a']:03d}_{kk[x['a']]}", pmid=r["pmid"], split=split,
                             abstract_index=x["a"], sentence_ref=x["ref"], section=section_of(cand[refs[0]][0]),
                             source_sentence=" ".join(cand[q][1] for q in refs), claim=x["claim"], edits=x["edits"],
                             **{"class": x["class"]}, reason=x["reason"], gold=x["gold"], flags=x["flags"],
                             cohort=sorted({m.group(0) for m in lv.COH.finditer(allt)}) or ["unnamed"],
                             tracer=sorted({m.group(0).lower() for m in TRACER.finditer(allt)}), note=x.get("note", "")))
        with open(ROOT / f"lit/claims_{split}.jsonl", "w") as f:
            for x in recs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        open(ROOT / f"lit/no_claim_{split}.txt", "w").write("\n".join(noc) + ("\n" if noc else ""))
        summary(rows, f"{split} (written)")


if __name__ == "__main__":
    main()
