"""D1 (2026-11-19 17:04): download the public-use NHANES XPT files the NH-AUDIT claims need, cycles 1999-2000 through
2017-March 2020 (pre-pandemic P_ files included), into experiments/1_sequential_agent/health_survey/audit/data/raw/<cycle>/ with a manifest (URL, sha256,
bytes, date). Never writes into experiments/1_sequential_agent/health_survey/data/ (NH-BED owns it).
Selection: module stems (+ early-cycle aliases) of every eligible-frame paper (continuous NHANES, not retracted) in
corpus/nh_prescreen.jsonl, plus M0 modules (DEMO, SMQ), plus pre-2011 vitamin D (VID_B..VID_F, LC-MS/MS-equivalent) and
pre-2011 whole-body DXA (dxx, dxx_b, dxx_c, dxx_d) from the CDC special pages.
Excluded by decision: LMF (D2: no linked-mortality download), TBS + HPYLORI (D1: data not obtainable as specified),
individual-food files DR1IFF/DR2IFF/DRXIFF (only needed by food-level derivations, coverage-only under D2).
Every file is checked for the SAS transport header. Restartable (skips files already in the manifest with matching sha).
usage: python -I -B scripts/download_nhanes.py [--dry]   (from experiments/1_sequential_agent/health_survey/audit)
"""
import datetime
import hashlib
import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from module_map import ALIASES  # noqa: E402

BASE = "https://wwwn.cdc.gov"
UA = {"User-Agent": "Mozilla/5.0 (research-client)"}
CYC = [1999, 2001, 2003, 2005, 2007, 2009, 2011, 2013, 2015, 2017, "2017-2020"]
COMP = ["Demographics", "Dietary", "Examination", "Laboratory", "Questionnaire"]
SKIP = {"LMF", "TBS", "HPYLORI", "ECG_NH3", "DR1IFF", "DR2IFF", "DRXIFF"}
EXTRA = [(2001, "/Nchs/Data/Nhanes/Public/2001/DataFiles/VID_B.xpt", "VID"),
         (2003, "/Nchs/Data/Nhanes/Public/2003/DataFiles/VID_C.xpt", "VID"),
         (2005, "/Nchs/Data/Nhanes/Public/2005/DataFiles/VID_D.xpt", "VID"),
         (2007, "/Nchs/Data/Nhanes/Public/2007/DataFiles/VID_E.xpt", "VID"),
         (2009, "/Nchs/Data/Nhanes/Public/2009/DataFiles/VID_F.xpt", "VID"),
         (1999, "/nchs/data/nhanes/public/1999/datafiles/dxx.xpt", "DXX"),
         (2001, "/nchs/data/nhanes/public/2001/datafiles/dxx_b.xpt", "DXX"),
         (2003, "/nchs/data/nhanes/public/2003/datafiles/dxx_c.xpt", "DXX"),
         (2005, "/nchs/data/nhanes/public/2005/datafiles/dxx_d.xpt", "DXX")]


def stem_of(fname):
    s = re.sub(r"^P_", "", fname.upper())
    return re.sub(r"_[A-J]$", "", s)


pre = [json.loads(x) for x in open("corpus/nh_prescreen.jsonl")]
need = set()
for r in pre:
    if r["prescreen_class"] in ("not_continuous_nhanes", "retracted"):
        continue
    need.update(r["modules"])
need.update({"DEMO", "SMQ"})
need -= SKIP
want = set(need)
for s in list(need):
    want.update(ALIASES.get(s, []))
want -= SKIP

files = []
for c in COMP:
    for y in CYC:
        html = open(f"source/cdc_lists/{c}_{y}.html", encoding="utf-8", errors="replace").read()
        for href in sorted(set(re.findall(r'href="([^"]+\.(?:xpt|XPT))"', html))):
            fn = href.rsplit("/", 1)[1].rsplit(".", 1)[0]
            if y == "2017-2020" and not fn.upper().startswith("P_"):
                continue
            if y != "2017-2020" and fn.upper().startswith("P_"):
                continue
            st = stem_of(fn)
            if st in want:
                files.append((y, href if href.startswith("http") else BASE + href, st))
files += [(y, BASE + h, s) for y, h, s in EXTRA]
seen, uniq = set(), []
for y, u, s in files:
    if u.lower() not in seen:
        seen.add(u.lower())
        uniq.append((y, u, s))
print("stems wanted:", len(want), " files:", len(uniq))
missing_stems = sorted(s for s in need if not any(st == s or st in ALIASES.get(s, []) for _, _, st in uniq))
print("needed stems with no file in 1999-2020:", missing_stems)
if "--dry" in sys.argv:
    sys.exit(0)

os.makedirs("data/raw", exist_ok=True)
man_path = "data/raw/manifest.jsonl"
done = {}
if os.path.exists(man_path):
    for x in open(man_path):
        m = json.loads(x)
        done[m["url"]] = m
n_new = n_bad = 0
with open(man_path, "a") as man:
    for y, u, st in uniq:
        cyc = str(y)
        fn = u.rsplit("/", 1)[1]
        out = f"data/raw/{cyc}/{fn.upper().replace('.XPT', '.xpt')}"
        if u in done and os.path.exists(out) and hashlib.sha256(open(out, "rb").read()).hexdigest() == done[u]["sha256"]:
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        data = None
        for k in range(5):
            try:
                with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=300) as r:
                    data = r.read()
                break
            except Exception as e:  # noqa: BLE001
                print("retry", fn, type(e).__name__)
                time.sleep(5 * (k + 1))
        if data is None or not data.startswith(b"HEADER RECORD*******LIBRARY HEADER RECORD"):
            n_bad += 1
            print("NOT XPT / failed:", cyc, fn, len(data or b""))
            continue
        open(out, "wb").write(data)
        rec = {"cycle": cyc, "stem": st, "file": fn, "path": out, "url": u, "bytes": len(data),
               "sha256": hashlib.sha256(data).hexdigest(),
               "downloaded": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
        man.write(json.dumps(rec) + "\n")
        man.flush()
        n_new += 1
        time.sleep(0.3)
print("downloaded", n_new, "failed", n_bad)
