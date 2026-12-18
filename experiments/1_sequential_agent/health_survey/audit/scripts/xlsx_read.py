"""Minimal stdlib XLSX reader (no openpyxl in the envs). Reads every sheet of an .xlsx into lists of row lists
(cell values as strings; empty cells as ""). Used only on the public Suchak et al. 2025 S1 Data workbook.
usage: python -I -B xlsx_read.py <file.xlsx> [--dump-json out.json] [--head N]
"""
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def col_index(ref):
    letters = re.match(r"[A-Z]+", ref).group(0)
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def read_xlsx(path):
    z = zipfile.ZipFile(path)
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        for si in root.findall("m:si", NS):
            shared.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    target = {r.get("Id"): r.get("Target") for r in rels}
    out = {}
    for sh in wb.find("m:sheets", NS):
        name = sh.get("name")
        t = target[sh.get(RID)].lstrip("/")
        t = t if t.startswith("xl/") else "xl/" + t
        root = ET.fromstring(z.read(t))
        rows = []
        for row in root.iter("{%s}row" % NS["m"]):
            vals = {}
            for c in row.findall("m:c", NS):
                ref, typ = c.get("r"), c.get("t")
                v = c.find("m:v", NS)
                if typ == "s" and v is not None:
                    val = shared[int(v.text)]
                elif typ == "inlineStr":
                    val = "".join(x.text or "" for x in c.iter("{%s}t" % NS["m"]))
                else:
                    val = v.text if v is not None else ""
                vals[col_index(ref)] = val
            if vals:
                width = max(vals) + 1
                rows.append([vals.get(i, "") for i in range(width)])
            else:
                rows.append([])
        out[name] = rows
    return out


if __name__ == "__main__":
    sheets = read_xlsx(sys.argv[1])
    head = int(sys.argv[sys.argv.index("--head") + 1]) if "--head" in sys.argv else 3
    for name, rows in sheets.items():
        print("==", name, len(rows), "rows; max cols", max((len(r) for r in rows), default=0))
        for r in rows[:head]:
            print([x[:50] for x in r[:30]])
    if "--dump-json" in sys.argv:
        json.dump(sheets, open(sys.argv[sys.argv.index("--dump-json") + 1], "w"))
