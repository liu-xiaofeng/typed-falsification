"""Parse Suchak et al. 2025 (PLOS Biol, doi 10.1371/journal.pbio.3003152) S1 Data, Table A (the included single-factor
NHANES papers) into source/suchak_tableA.jsonl. Prints aggregate summaries only.
usage: python -I -B scripts/parse_suchak.py   (run from experiments/1_sequential_agent/health_survey/audit)
"""
import collections
import json
import re

sheets = json.load(open("source/suchak2025_S1_Data.json"))
rows = sheets["Table A"]
hdr_i = next(i for i, r in enumerate(rows) if r and r[0] == "DOI")
hdr = rows[hdr_i]
# column 8 is the unnamed 'Years analysed' column (header row above)
names = [h if h else ("years_analysed" if i == 8 else f"col{i}") for i, h in enumerate(hdr)]
recs = []
for r in rows[hdr_i + 1:]:
    if not r or not (r[0].strip() or (len(r) > 2 and r[2].strip())):
        continue
    d = {names[i]: (r[i].strip() if i < len(r) else "") for i in range(len(names))}
    recs.append(d)

with open("source/suchak_tableA.jsonl", "w") as f:
    for i, d in enumerate(recs):
        f.write(json.dumps({"suchak_idx": i, "doi": d["DOI"], "pmid": d["PMID"], "title": d["Title"],
                            "predictor": d["Predictor Variable"], "condition": d["Health Condition"],
                            "population": d["Population"], "nh_start": d["NHANES data start date"],
                            "nh_end": d["NHANES data end date"], "years_analysed": d["years_analysed"],
                            "year": d["Year"], "journal": d["Source title"], "publisher": d["Publisher"],
                            "abstract_scopus": d["Abstract"]}) + "\n")

print("Table A records:", len(recs))
print("with DOI:", sum(bool(d["DOI"]) for d in recs), " with PMID:", sum(bool(re.fullmatch(r"\d+", d["PMID"])) for d in recs),
      " with Scopus abstract:", sum(len(d["Abstract"]) > 100 for d in recs))
print("unique DOI:", len({d["DOI"].lower() for d in recs if d["DOI"]}))
print("pub year:", sorted(collections.Counter(d["Year"] for d in recs).items()))


def yr(x):
    m = re.match(r"(\d{4})", x or "")
    return int(m.group(1)) if m else None


st = collections.Counter(yr(d["NHANES data start date"]) for d in recs)
en = collections.Counter(yr(d["NHANES data end date"]) for d in recs)
print("NHANES start year:", sorted(st.items(), key=lambda t: (t[0] is None, t[0] or 0)))
print("NHANES end year:", sorted(en.items(), key=lambda t: (t[0] is None, t[0] or 0)))
both = [(yr(d["NHANES data start date"]), yr(d["NHANES data end date"])) for d in recs]
print("start>=1999 (continuous NHANES):", sum(1 for s, e in both if s and s >= 1999))
print("within 2007-2018 entirely:", sum(1 for s, e in both if s and e and s >= 2007 and e <= 2018))
print("overlaps 2007-2018 (>=2y):", sum(1 for s, e in both if s and e and min(e, 2018) - max(s, 2007) >= 1))
print("end > 2018:", sum(1 for s, e in both if e and e > 2018), " start < 1999:", sum(1 for s, e in both if s and s < 1999))
print("population top:", collections.Counter(d["Population"] for d in recs).most_common(8))
print("predictor top:", collections.Counter(d["Predictor Variable"] for d in recs).most_common(12))
print("condition top:", collections.Counter(d["Health Condition"] for d in recs).most_common(12))
