"""Label-level pre-screen of the 341 Suchak papers (no data, no model): cycles used, NHANES modules needed (checked against
the public CDC listing), derivation class of exposure and outcome, and the pre-screen execution class. Writes
corpus/nh_prescreen.jsonl and modules_needed.json; prints aggregates only.
usage: python -I -B scripts/build_modules_needed.py   (from experiments/1_sequential_agent/health_survey/audit)
"""
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from module_map import ALIASES, LISTING_GAP, C, P  # noqa: E402

cat = json.load(open("source/cdc_catalog.json"))
corpus = [json.loads(x) for x in open("corpus/nh_corpus.jsonl")]
EXEC_OK = {"direct", "standard_derived", "questionnaire_def"}


def yr(x):
    m = re.match(r"(\d{4})", x or "")
    return int(m.group(1)) if m else None


def cycles(s, e):
    """Continuous-NHANES cycles (begin year y covers y..y+1) overlapping [s, e]; end >= 2019 -> 2017-Mar 2020 P files."""
    if s is None or e is None or s < 1999:
        return []
    out = [y for y in range(1999, 2018, 2) if y + 1 >= s and y <= e]
    if e >= 2019:
        out = [y for y in out if y < 2017] + ["2017-2020"]
    return out


def avail(stem, cyc):
    if stem == "LMF":
        return True
    for s in [stem] + ALIASES.get(stem, []):
        v = cat.get(s)
        if v and (cyc in v["cycles"] or (cyc == "2017-2020" and 2017 in v["cycles"])):
            return True
    g = LISTING_GAP.get(stem)
    return g == "all" or (isinstance(g, list) and cyc in g)


def side_class(m):
    return m["class"] if m else "unmapped"


rows, unm = [], collections.Counter()
for o in corpus:
    s, e = yr(o["suchak"]["nh_start"]), yr(o["suchak"]["nh_end"])
    cyc = cycles(s, e)
    norm = lambda x: re.sub(r"\s+", " ", x.replace("\xa0", " ")).strip()  # noqa: E731
    PN, CN = {norm(k): v for k, v in P.items()}, {norm(k): v for k, v in C.items()}
    pm, cm = PN.get(norm(o["suchak"]["predictor"])), CN.get(norm(o["suchak"]["condition"]))
    if not pm:
        unm["predictor:" + o["suchak"]["predictor"]] += 1
    if not cm:
        unm["condition:" + o["suchak"]["condition"]] += 1
    mods = sorted(set((pm or {}).get("modules", []) + (cm or {}).get("modules", []) + ["DEMO"]))
    mod_av = {m: [cy for cy in cyc if avail(m, cy)] for m in mods}
    # a module counts as available if present in >=1 of the paper's cycles; 'core' = exposure + outcome modules
    core = [m for m in sorted(set((pm or {}).get("modules", []) + (cm or {}).get("modules", [])))]
    pc, cc = side_class(pm), side_class(cm)
    exp_ok = any(mod_av.get(m) for m in (pm or {}).get("modules", [])) if pm else False
    out_ok = any(mod_av.get(m) for m in (cm or {}).get("modules", [])) if cm else False
    if not cyc:
        ex = "not_continuous_nhanes"
    elif "Retracted Publication" in o["pub_types"] or o["retraction_in"]:
        ex = "retracted"
    elif set(core) & {"TBS", "HPYLORI"}:  # D1 (2026-11-19 17:04): coverage category, no workaround
        ex = "data_not_obtainable_as_specified"
    elif not (exp_ok and out_ok):
        ex = "module_not_found"
    elif cc == "time_to_event":
        ex = "time_to_event" if pc in EXEC_OK else "time_to_event+" + pc
    elif pc in EXEC_OK and cc in EXEC_OK:
        ex = "executable_standard"
    elif "ambiguous" in (pc, cc):
        ex = "ambiguous_label"
    elif "mixture" in (pc, cc):
        ex = "mixture"
    else:
        ex = "author_derivation"  # composite_index / external_db / food_level
    within = bool(cyc) and all(isinstance(y, int) and 2007 <= y <= 2017 for y in cyc)
    rows.append({"paper_id": o["paper_id"], "pmid": o["pmid"], "year": o["year"], "cycles": cyc,
                 "within_2007_2018": within, "overlap_2007_2018": any(isinstance(y, int) and 2007 <= y <= 2017 for y in cyc),
                 "pred_class": pc, "cond_class": cc, "modules": mods, "core_modules": core,
                 "modules_missing": [m for m in core if not mod_av.get(m)], "prescreen_class": ex})

with open("corpus/nh_prescreen.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

need = collections.defaultdict(lambda: {"n_papers": 0, "n_executable_standard": 0, "cycles": collections.Counter(),
                                        "in_catalog": False, "cycles_listed": []})
for r in rows:
    if r["prescreen_class"] in ("not_continuous_nhanes", "retracted"):
        continue
    for m in r["modules"]:
        d = need[m]
        d["n_papers"] += 1
        d["n_executable_standard"] += r["prescreen_class"] == "executable_standard"
        for cy in r["cycles"]:
            d["cycles"][str(cy)] += 1
for m, d in need.items():
    v = cat.get(m)
    d["in_catalog"] = bool(v) or m in LISTING_GAP
    d["cycles_listed"] = [str(x) for x in v["cycles"]] if v else (["listing_gap"] if m in LISTING_GAP else [])
    d["description"] = v["description"] if v else ""
    d["cycles"] = dict(sorted(d["cycles"].items()))
json.dump({"_note": "label-level pre-screen (Suchak predictor/condition labels -> module_map.py); counts exclude "
                    "NHANES III and retracted papers; DEMO always needed; PROVISIONAL until abstract-level extraction",
           "modules": dict(sorted(need.items(), key=lambda t: -t[1]["n_papers"]))},
          open("modules_needed.json", "w"), indent=1)

pc = collections.Counter(r["prescreen_class"] for r in rows)
print("unmapped labels:", dict(unm) if unm else "none")
print("prescreen class:", dict(pc.most_common()))
ok = [r for r in rows if r["prescreen_class"] == "executable_standard"]
print("executable_standard:", len(ok), " within 2007-2018:", sum(r["within_2007_2018"] for r in ok),
      " overlap 2007-2018:", sum(r["overlap_2007_2018"] for r in ok))
allc = [r for r in rows if r["prescreen_class"] not in ("not_continuous_nhanes", "retracted")]
print("continuous, not retracted:", len(allc), " within 2007-2018:", sum(r["within_2007_2018"] for r in allc),
      " overlap:", sum(r["overlap_2007_2018"] for r in allc))
print("pred class:", dict(collections.Counter(r["pred_class"] for r in allc)))
print("cond class:", dict(collections.Counter(r["cond_class"] for r in allc)))
print("modules needed (n papers):", len(need))
print(" ", [(m, d["n_papers"], d["n_executable_standard"]) for m, d in sorted(need.items(), key=lambda t: -t[1]["n_papers"])][:45])
print("modules not in listing:", [m for m, d in need.items() if not d["in_catalog"]])
print("missing-core examples (count):", collections.Counter(m for r in rows for m in r["modules_missing"]).most_common(10))
