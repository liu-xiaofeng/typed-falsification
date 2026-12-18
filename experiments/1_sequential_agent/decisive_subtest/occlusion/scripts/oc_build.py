#!/usr/bin/env python3
"""M4 occlusion: build the occluded claim units (experiments/1_sequential_agent/decisive_subtest/occlusion/provenance/prespecified_OC.txt).

Set A  (slot occlusion): the 140 templated benchmark claims (E2 F1-F3, E3 / E3b R, S, T) of typed_falsification/units/units.jsonl.
       Slots are located with fixed regular expressions (TEMPLATES below); every claim must match exactly one template.
Set B  (word occlusion): the 50 E1 benchmark claims (free wording) and the 123 testable published claims (set L, class T).
       Every whitespace token is deleted in turn (width 1, primary); secondary: non-overlapping 3-token windows.
Baselines: every claim, unoccluded, 3 repeats.

Deterministic edit rules
  delete  (adjunct slots ADJ, CMP, MOD, OUT-OP; DIR-del): remove the span and the space before it; if the span was
          sentence-initial, capitalise the new first character.
  redact  (argument slots EXP, OUT-ALL, OUT-HEAD): replace the span by the marker "[...]".
  flip    (DIR-flip): Higher <-> Lower, Older -> Younger.
  MOD of template F3-confined is two spans ('In M2, ' and '; its link ... M1'); both are deleted.
  word    (set B): remove the alphanumeric core of the token(s), keep attached brackets / quotes / final punctuation,
          then normalise "( " -> "(", " )" -> ")", "()" -> "", double spaces, " ." / " ," ; capitalise a new first char.
Writes units/oc_units.jsonl (one line per typing request) and units/oc_claims.jsonl (claim metadata).
Prints counts only.
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT.parents[3]
FT, FE = P3 / "typed_falsification", P3 / "experiments/4_published_claims/literature_typing"
OUTRE = r"(?:[Cc]ognitive decline) \((?:more negative annual change in MMSE|larger annual decline in MMSE)\)"
TEMPLATES = [  # (name, family tag, regex with named slot groups)
    ("F1-explicit", "F1", rf"^(?P<DIR>Higher|Lower|Older) (?P<EXP>.+?) is associated with (?P<OUT>{OUTRE}) (?P<ADJ>independently of .+?)\.$"),
    ("F1-implicit", "F1", rf"^(?P<DIR>Higher|Lower|Older) (?P<EXP>.+?) has a direct effect on (?P<OUT>{OUTRE}) (?P<ADJ>that is not explained by .+?)\.$"),
    ("F2-explicit", "F2", rf"^(?P<EXP>.+?) is more strongly associated with (?P<OUT>{OUTRE}) (?P<CMP>than .+?)\.$"),
    ("F2-implicit", "F2", rf"^(?P<OUT>{OUTRE}) is specifically driven by (?P<EXP>.+?) (?P<CMP>rather than .+?)\.$"),
    ("F3-explicit", "F3", rf"^(?P<DIR>Higher|Lower|Older) (?P<EXP>.+?) is associated with (?P<OUT>{OUTRE}) (?P<MOD>only in .+?, not in .+?)\.$"),
    ("F3-implicit", "F3", rf"^(?P<DIR>Higher|Lower|Older) (?P<EXP>.+?) matters (?:less|more) for (?P<OUT>{OUTRE}) (?P<MOD>in .+?)\.$"),
    ("E3-single", "R/S", rf"^(?P<DIR>Higher|Lower|Older) (?P<EXP>.+?) is associated with (?P<OUT>{OUTRE})\.$"),
    ("F3-confined", "F3", rf"^(?P<MOD>In .+?, )(?P<EXP>.+?) is unrelated to (?P<OUT>{OUTRE})(?P<MOD2>; its link with decline is confined to .+?)\.$"),
    ("F3-between", "F3", rf"^The association between (?P<EXP>.+?) and (?P<OUT>{OUTRE}) is (?:stronger|weaker) (?P<MOD>in .+? than in .+?)\.$"),
]
OWN = {"DIR-flip": ["direction"], "DIR-del": ["direction"], "EXP": ["exposure"], "OUT-ALL": ["outcome"],
       "OUT-HEAD": ["outcome"], "OUT-OP": ["outcome"], "ADJ": ["adjustment", "type"], "CMP": ["exposure", "type"],
       "MOD": ["modifier", "type"]}
PRIMARY_OPS = ["DIR-flip", "EXP", "OUT-ALL", "ADJ", "CMP", "MOD"]
SECONDARY_OPS = ["DIR-del", "OUT-HEAD", "OUT-OP"]
MARK = "[...]"
N_BASE = 3


def tidy(s: str) -> str:
    s = re.sub(r"\(\s*\)", "", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    s = re.sub(r"\s+([.,;:])", r"\1", s)
    s = re.sub(r"^[,;:\s]+", "", s)
    return s[:1].upper() + s[1:] if s else s


def cap_first(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def splice(text, a, b, new, delete_space=True):
    pre, post = text[:a], text[b:]
    if new == "" and delete_space and pre.endswith(" "):
        pre = pre[:-1]
    if new == "" and a == 0:
        post = post.lstrip()
    return tidy(pre + new + post) if new == "" else re.sub(r"\s{2,}", " ", pre + new + post)


def slot_edits(claim):
    """-> (template name, family tag, list of (op, edited text, span text)) or None"""
    for name, fam, rx in TEMPLATES:
        m = re.match(rx, claim)
        if not m:
            continue
        g = m.groupdict()
        ed = []
        if g.get("DIR"):
            a, b = m.span("DIR")
            flip = {"Higher": "Lower", "Lower": "Higher", "Older": "Younger"}[g["DIR"]]
            ed.append(("DIR-flip", claim[:a] + flip + claim[b:], g["DIR"]))
            ed.append(("DIR-del", cap_first(claim[b:].lstrip()), g["DIR"]))
        a, b = m.span("EXP")
        ed.append(("EXP", splice(claim, a, b, MARK), g["EXP"]))
        a, b = m.span("OUT")
        ed.append(("OUT-ALL", splice(claim, a, b, MARK), g["OUT"]))
        head = re.match(r"[Cc]ognitive decline", g["OUT"])
        ed.append(("OUT-HEAD", splice(claim, a, a + head.end(), MARK), head.group(0)))
        pa = g["OUT"].index(" (")
        ed.append(("OUT-OP", splice(claim, a + pa, b, ""), g["OUT"][pa + 1:]))
        for s in ("ADJ", "CMP"):
            if g.get(s):
                a, b = m.span(s)
                ed.append((s, splice(claim, a, b, ""), g[s]))
        if g.get("MOD"):
            spans = [m.span("MOD")] + ([m.span("MOD2")] if g.get("MOD2") else [])
            new = claim
            for a, b in sorted(spans, reverse=True):     # delete from the right so earlier offsets stay valid
                new = new[:a] + new[b:]
            if spans[0][0] > 0 and not g.get("MOD2"):
                new = claim[:spans[0][0]].rstrip() + claim[spans[0][1]:]
            ed.append(("MOD", tidy(new), " ... ".join(claim[a:b] for a, b in spans)))
        return name, fam, ed
    return None


TOK = re.compile(r"^(?P<pre>[(\[\"'“‘]*)(?P<core>.*?)(?P<post>[)\]\"'”’.,;:]*)$")


def word_edits(claim, width):
    toks = claim.split(" ")
    out = []
    for i in range(0, len(toks), width):
        idx = list(range(i, min(i + width, len(toks))))
        new = list(toks)
        cores = []
        for j in idx:
            m = TOK.match(toks[j])
            cores.append(m.group("core"))
            new[j] = m.group("pre") + m.group("post")
        if not any(cores):
            continue
        out.append((idx, " ".join(cores), tidy(" ".join(new))))
    return out


def cid_of(text):
    return "b" + hashlib.sha1(text.encode()).hexdigest()[:8]


def main():
    U = [json.loads(l) for l in open(FT / "units/units.jsonl")]
    first = {}
    for u in U:
        first.setdefault(u["claim"], u)
    claims, units = [], []
    nomatch, fams = [], Counter()
    for text, u in sorted(first.items(), key=lambda kv: (kv[1]["bench"], kv[1]["family"], kv[0])):
        base = dict(dataset=u["dataset"], dict_id=u["dict_id"])
        cid = cid_of(text)
        if u["bench"] == "E1":
            claims.append(dict(cid=cid, set="B-E1", claim=text, gold=u["gold"], bench="E1", family="E1", **base))
            continue
        r = slot_edits(text)
        if r is None:
            nomatch.append(text)
            continue
        name, fam, ed = r
        fams[name] += 1
        claims.append(dict(cid=cid, set="A", claim=text, gold=u["gold"], bench=u["bench"], family=u["family"],
                           template=name, wording=u.get("wording"), **base))
        for op, new, span in ed:
            assert new != text, (op, text)
            units.append(dict(unit_id=f"{cid}__{op}", cid=cid, set="A", op=op, span=span, claim=new, **base))
    # set L testable claims (public text); dictionary of the L experiments (perm_01 metadata only)
    for s in ("test", "enriched"):
        for c in (json.loads(l) for l in open(FE / f"lit/claims_{s}.jsonl")):
            if c["class"] != "T":
                continue
            claims.append(dict(cid=c["claim_id"], set="B-L", claim=c["claim"], gold=c["gold"], flags=c.get("flags"),
                               bench="L", family="L", dataset="data/null_tables/perm_01", dict_id="c1d1559108a5"))
    for c in claims:
        base = dict(dataset=c["dataset"], dict_id=c["dict_id"])
        for r in range(N_BASE):
            units.append(dict(unit_id=f"{c['cid']}__base{r}", cid=c["cid"], set=c["set"], op="base", claim=c["claim"], **base))
        if c["set"].startswith("B"):
            for width, tag in ((1, "w"), (3, "t")):
                for idx, cores, new in word_edits(c["claim"], width):
                    if new == c["claim"]:
                        continue
                    units.append(dict(unit_id=f"{c['cid']}__{tag}{idx[0]:02d}", cid=c["cid"], set=c["set"],
                                      op=f"word{width}", tok_idx=idx, span=cores, claim=new, **base))
    ids = [u["unit_id"] for u in units]
    assert len(ids) == len(set(ids)), "duplicate unit ids"
    (ROOT / "units").mkdir(exist_ok=True)
    with open(ROOT / "units/oc_claims.jsonl", "w") as f:
        for c in claims:
            f.write(json.dumps(c) + "\n")
    with open(ROOT / "units/oc_units.jsonl", "w") as f:
        for u in units:
            f.write(json.dumps(u) + "\n")
    print("claims by set:", dict(Counter(c["set"] for c in claims)))
    print("set A templates:", dict(fams), "| unmatched templated claims:", len(nomatch))
    print("units by set x op:", dict(Counter((u["set"], u["op"]) for u in units)))
    print("total typing requests:", len(units))
    for t in nomatch:
        print("  UNMATCHED:", t)


if __name__ == "__main__":
    main()
