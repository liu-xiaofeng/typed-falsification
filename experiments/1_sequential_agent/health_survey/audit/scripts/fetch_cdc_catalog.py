"""Fetch the public CDC NHANES data-file listings (component x cycle) and build source/cdc_catalog.json:
{file_stem: {"description":..., "component":..., "cycles":[begin years], "files":[xpt names]}}. Used only to check that
the module codes in scripts/module_map.json exist and to list cycle availability. Public pages; generic user agent.
usage: python -I -B scripts/fetch_cdc_catalog.py   (from experiments/1_sequential_agent/health_survey/audit)
"""
import html
import json
import os
import re
import time
import urllib.request

COMP = ["Demographics", "Dietary", "Examination", "Laboratory", "Questionnaire"]
CYC = [1999, 2001, 2003, 2005, 2007, 2009, 2011, 2013, 2015, 2017, "2017-2020", 2021]  # "2017-2020" = pre-pandemic P_ files
URL = "https://wwwn.cdc.gov/nchs/nhanes/search/datapage.aspx?Component={c}&CycleBeginYear={y}"
URL_P = "https://wwwn.cdc.gov/nchs/nhanes/search/datapage.aspx?Component={c}&Cycle=2017-2020"
UA = {"User-Agent": "Mozilla/5.0 (research-client)"}
os.makedirs("source/cdc_lists", exist_ok=True)
cat = {}
for c in COMP:
    for y in CYC:
        fn = f"source/cdc_lists/{c}_{y}.html"
        if not os.path.exists(fn):
            for k in range(4):
                try:
                    u = URL_P.format(c=c) if y == "2017-2020" else URL.format(c=c, y=y)
                    with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=90) as r:
                        open(fn, "wb").write(r.read())
                    break
                except Exception as e:  # noqa: BLE001
                    print("retry", c, y, type(e).__name__)
                    time.sleep(5 * (k + 1))
            time.sleep(1.0)
        s = open(fn, encoding="utf-8", errors="replace").read()
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", s, flags=re.S):
            xpts = re.findall(r'href="[^"]*/([A-Za-z0-9_]+)\.(?:xpt|XPT)"', row)
            if not xpts:
                continue
            cells = [html.unescape(re.sub(r"<[^>]+>", " ", x)).strip() for x in re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)]
            desc = re.sub(r"\s+", " ", cells[0] if cells else "")
            for x in xpts:
                stem = re.sub(r"_[A-J]$", "", x.upper())
                stem = re.sub(r"^P_", "", stem)
                if x.upper() in ("DEMO", "DEMO_B", "DEMO_C"):
                    stem = "DEMO"
                e = cat.setdefault(stem, {"description": desc, "component": c, "cycles": [], "files": []})
                if y not in e["cycles"]:
                    e["cycles"].append(y)
                if x not in e["files"]:
                    e["files"].append(x)
json.dump(cat, open("source/cdc_catalog.json", "w"), indent=0)
print("file stems:", len(cat), " total files:", sum(len(v["files"]) for v in cat.values()))
for c in COMP:
    print(c, sum(1 for v in cat.values() if v["component"] == c))
