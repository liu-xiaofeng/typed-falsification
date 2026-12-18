#!/usr/bin/env python3
"""NH arm: download the NHANES public-use XPT files (CDC, wwwn.cdc.gov) for cycles 2007-2008 .. 2017-2018 into
experiments/1_sequential_agent/health_survey/data/raw/ and write data/raw/MANIFEST.tsv (url, file, bytes, sha256, UTC download time).
URL pattern (checked 2026-11-19): https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<begin year>/DataFiles/<FILE>_<suffix>.xpt
Some modules changed file names across cycles; candidates are tried in order and the first that returns an XPT is kept.
A file already present with a manifest line is not downloaded again. Prints counts only.
usage: nh_download.py
"""
import datetime as dt
import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
CYCLES = {"E": 2007, "F": 2009, "G": 2011, "H": 2013, "I": 2015, "J": 2017}
MODULES = {  # module: candidate file stems (first hit wins)
    "DEMO": ["DEMO"], "BMX": ["BMX"], "BPX": ["BPX"], "GHB": ["GHB"], "GLU": ["GLU"], "TCHOL": ["TCHOL"], "HDL": ["HDL"],
    "TRIGLY": ["TRIGLY"], "SMQ": ["SMQ"], "ALQ": ["ALQ"], "PAQ": ["PAQ"], "SLQ": ["SLQ"], "DPQ": ["DPQ"], "CBC": ["CBC"],
    "BIOPRO": ["BIOPRO"], "VID": ["VID"], "COT": ["COT", "COTNAL"], "DIQ": ["DIQ"], "BPQ": ["BPQ"],
}
UA = {"User-Agent": "Mozilla/5.0 (research data download)"}


def fetch(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    man = RAW / "MANIFEST.tsv"
    done = {}
    if man.exists():
        for line in man.read_text().splitlines()[1:]:
            f = line.split("\t")
            done[f[1]] = line
    lines = ["url\tfile\tbytes\tsha256\tdownloaded_utc\tmodule\tcycle"] + list(done.values())
    missing = []
    for mod, stems in MODULES.items():
        for suf, yr in CYCLES.items():
            if any(f"{s}_{suf}.xpt" in done for s in stems):
                continue
            got = False
            for s in stems:
                fn = f"{s}_{suf}.xpt"
                url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{yr}/DataFiles/{fn}"
                try:
                    b = fetch(url)
                except urllib.error.HTTPError:
                    continue
                if not b.startswith(b"HEADER RECORD*******LIBRARY HEADER RECORD"):
                    continue
                (RAW / fn).write_bytes(b)
                lines.append("\t".join([url, fn, str(len(b)), hashlib.sha256(b).hexdigest(),
                                        dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), mod, f"{yr}-{yr + 1}"]))
                got = True
                time.sleep(0.5)
                break
            if not got:
                missing.append(f"{mod}_{suf}")
    man.write_text("\n".join(lines) + "\n")
    print(f"files in manifest: {len(lines) - 1}; not found: {missing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
