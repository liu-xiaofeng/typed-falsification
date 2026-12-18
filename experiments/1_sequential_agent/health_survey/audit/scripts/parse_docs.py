"""Parse the CDC codebook pages (source/docs) into
  source/codebook.json        {cycle: {FILE: {VAR: {label, text, target, kind continuous|coded, codes{code: desc}}}}}
  source/admin_location.json  {cycle: {FILE: {stem, location MEC|home|both|unclear, mec_hits, home_hits, evidence, url}}}
Location evidence = sentences of the documentation text (before the codebook) that mention where the questions were
asked (MEC / ACASI vs home / household interview). Public documentation only; aggregate counts in the codebook tables
are not used. usage: python -I -B scripts/parse_docs.py   (from experiments/1_sequential_agent/health_survey/audit)"""
import html
import json
import re

MEC_PAT = re.compile(r"(mobile examination cent(er|re)|\bin the MEC\b|\bMEC interview|\bMEC (questionnaire|CAPI)|\bACASI\b|"
                     r"audio computer[- ]assisted self[- ]interview|during the MEC|at the MEC|in the mobile exam)", re.I)
HOME_PAT = re.compile(r"(\bin the home\b|\bhome interview|\bin-home\b|household interview|\bin their homes?\b|"
                      r"at home by trained|sample person questionnaire|\bin the participant'?s home)", re.I)


def clean(x):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).strip()


man = [json.loads(x) for x in open("source/docs/manifest.jsonl")]
cb, loc = {}, {}
for m in man:
    s = open(m["path"], encoding="utf-8", errors="replace").read()
    fkey = m["file"].rsplit(".", 1)[0].upper()
    # ---- documentation text before the codebook
    cut = s.find('id="Codebook"')
    doc = clean(s[:cut if cut > 0 else len(s)])
    sents = re.split(r"(?<=[.!?])\s+", doc)
    mec = [x for x in sents if MEC_PAT.search(x)]
    home = [x for x in sents if HOME_PAT.search(x)]
    where = "MEC" if mec and not home else "home" if home and not mec else "both" if mec and home else "unclear"
    loc.setdefault(m["cycle"], {})[fkey] = {"stem": m["stem"], "location": where, "mec_hits": len(mec),
                                            "home_hits": len(home), "evidence": [x[:300] for x in (mec + home)[:6]],
                                            "url": m["url"]}
    # ---- codebook
    vars_ = {}
    for blk in re.split(r'<h3 class="vartitle"', s)[1:]:
        mm = re.match(r'[^>]*id="([^"]+)"', blk)
        if not mm:
            continue
        v = mm.group(1).strip()
        lab = re.search(r"SAS Label:\s*</dt>\s*<dd[^>]*>(.*?)</dd>", blk, re.S)
        txt = re.search(r"English Text:\s*</dt>\s*<dd[^>]*>(.*?)</dd>", blk, re.S)
        tgt = re.search(r"Target:\s*</dt>\s*<dd[^>]*>(.*?)</dd>", blk, re.S)
        codes, rng = {}, []
        for row in re.findall(r"<tr>(.*?)</tr>", blk, re.S):
            tds = re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)
            if len(tds) >= 2:
                code, desc = clean(tds[0]), clean(tds[1])
                if desc.lower().startswith("range of values"):
                    rng.append(code)
                else:
                    codes[code] = desc
        vars_[v] = {"label": clean(lab.group(1)) if lab else "", "text": clean(txt.group(1))[:400] if txt else "",
                    "target": clean(tgt.group(1)) if tgt else "", "kind": "continuous" if rng else "coded",
                    "range": rng, "codes": codes}
    cb.setdefault(m["cycle"], {})[fkey] = vars_
json.dump(cb, open("source/codebook.json", "w"))
json.dump(loc, open("source/admin_location.json", "w"), indent=0)
print("docs", len(man), "variables", sum(len(v) for c in cb.values() for v in c.values()))
