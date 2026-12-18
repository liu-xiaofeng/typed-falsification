#!/usr/bin/env python3
"""Human round 2: after the three independent annotators' forms are converted (runs/H2_A, H2_B, H2_C), build
  (1) the 2-of-3 MAJORITY record (runs/H2_MAJ) - SECONDARY consensus measure (conservative), no adjudication involved;
  (2) the adjudication form for items WITHOUT a majority only, and the adjudicated consensus (runs/H2_ADJ) - SECONDARY.

Majority (fixed in prespecified_human_round2.txt):
  - typed majority: >= 2 annotators typed the item (status ok) with the SAME compiled canonical specification set
    (identical sorted spec keys of all alternatives);
  - untypable majority: >= 2 annotators returned untypable (U code may differ; the majority U code is the code shared by
    >= 2 of them, else undetermined);
  - otherwise no majority (invalid / missing entries never form a majority). In the majority-record analysis an item without a
    majority is NOT correct.
The adjudicator (an author who is NOT blind to the curated records; disclosed) decides only the no-majority items and is
shown the claim and the three annotators' entries only (no curated record, no model output in the form).
usage: make_adjudication.py [--annotators A B C]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
H2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H2 / "scripts"))
import round2_form as rf  # noqa: E402


def majority(runs: list) -> dict:
    """runs: the annotators' run dicts for one item. Returns kind ('T' | 'U' | None), the source run, the majority U code,
    the T/U majority class (>= 2 typed -> 'T', >= 2 untypable -> 'U', else None) and the 4-class majority."""
    typed = [r for r in runs if r["status"] == "ok"]
    untyp = [r for r in runs if r["status"] == "untypable"]
    out = dict(kind=None, source=None, u_code=None, cls_tu=None, cls4=None)
    groups = Counter(tuple(r["spec_keys"]) for r in typed)
    if groups:
        sk, n = groups.most_common(1)[0]
        if n >= 2:
            out.update(kind="T", source=next(r for r in typed if tuple(r["spec_keys"]) == sk))
    if out["kind"] is None and len(untyp) >= 2:
        codes = Counter(r["u_code"] for r in untyp).most_common(1)[0]
        out.update(kind="U", source=untyp[0], u_code=codes[0] if codes[1] >= 2 else None)
    out["cls_tu"] = "T" if len(typed) >= 2 else "U" if len(untyp) >= 2 else None
    c4 = Counter("T" if r["status"] == "ok" else rf.U_TO_CLASS[r["u_code"]] for r in typed + untyp)
    if c4:
        k, n = c4.most_common(1)[0]
        out["cls4"] = k if n >= 2 else None
    return out


def summary(r: dict) -> str:
    if r["status"] == "untypable":
        return f"untypable {r['u_code']}: {r['record'].get('reason', '')}"
    if r["status"] != "ok":
        return f"{r['status']}: {r.get('error')}"
    row = rf.record_to_row(r["record"])
    return "; ".join(f"{k}={v}" for k, v in row.items() if v and k not in ("decision", "minutes", "note"))


def build(annotators, runs: Path, key_items: dict, out_form, index_path: Path, claim_text: dict | None = None):
    R = {a: {cid: json.load(open(runs / f"H2_{a}" / f"{cid}.json")) for cid in key_items.values()} for a in annotators}
    maj_dir, adj_dir = runs / "H2_MAJ", runs / "H2_ADJ"
    maj_dir.mkdir(parents=True, exist_ok=True)
    adj_dir.mkdir(parents=True, exist_ok=True)
    todo, cnt = {}, Counter()
    for iid, cid in key_items.items():
        m = majority([R[a][cid] for a in annotators])
        if m["kind"] is None:
            rec = dict(unit_id=cid, item_id=iid, arm="A1c", model="human_MAJ", status="no_majority", record=None,
                       u_code=None, u_class=None, spec_keys=None, source="no_majority")
            todo[iid] = cid
            cnt["no majority -> adjudicate"] += 1
        else:
            rec = dict(m["source"])
            rec.update(model="human_MAJ", source=f"majority_{m['kind']}")
            if m["kind"] == "U":
                rec.update(u_code=m["u_code"], u_class=rf.U_TO_CLASS.get(m["u_code"]) if m["u_code"] else None)
            cnt[f"majority {m['kind']}"] += 1
            adj = dict(rec)
            adj.update(model="human_ADJ", source="majority (not adjudicated)")
            (adj_dir / f"{cid}.json").write_text(json.dumps(adj))
        rec.update(maj_cls_tu=m["cls_tu"], maj_cls4=m["cls4"])
        (maj_dir / f"{cid}.json").write_text(json.dumps(rec))
    index_path.write_text(json.dumps({"annotators": annotators, "items": todo}, indent=1))
    if out_form is not None:
        rows = [(iid, claim_text.get(cid, "") if claim_text else "", {a: summary(R[a][cid]) for a in annotators})
                for iid, cid in todo.items()]
        _write(out_form, rows, annotators)
    return cnt


def _write(path: Path, rows, annotators):
    sys.path.insert(0, str(H2.parents[3] / "paper/_pylib"))
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "items"
    ws.append(rf.FIELDS + [f"annotator_{a}" for a in annotators])
    for iid, claim, summ in rows:
        ws.append([iid, claim] + [""] * len(rf.ANNOTATOR_FIELDS) + [summ[a] for a in annotators])
    about = wb.create_sheet("about")
    about.append(["Adjudication of items WITHOUT a 2-of-3 majority only. Shown: the claim and the three annotators' entries."])
    about.append(["Fill the same fields as the annotators (one final record or untypable + code). Disclosed: the adjudicator is an "
                  "author who is not blind to the curated records; this set is reported as secondary."])
    wb.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotators", nargs="+", default=["A", "B", "C"])
    a = ap.parse_args()
    key = json.load(open(H2 / "private/KEY_round2.json"))
    items = {h: v["claim_id"] for h, v in key["items"].items()}
    text = {}
    for s in ("fresh", "test", "enriched"):
        for l in open(H2.parent / f"lit/claims_{s}.jsonl"):
            c = json.loads(l)
            text[c["claim_id"]] = c["claim"]
    (H2 / "adjudication").mkdir(exist_ok=True)
    cnt = build(a.annotators, H2 / "runs", items, H2 / "adjudication/ADJ_FORM.xlsx", H2 / "private/ADJ_INDEX.json", text)
    print(f"majority / adjudication: {dict(cnt)} (runs/H2_MAJ = secondary consensus; adjudication/ADJ_FORM.xlsx = no-majority items only)")


if __name__ == "__main__":
    main()
