#!/usr/bin/env python3
"""Human round 2: convert a returned annotation form into run files scored by the frozen A1c scorer
(scripts/analyze_a1c.score), or validate it (compile errors only, no curated record, for the ONE correction round
that mirrors the models' single retry with the compile error).

Every alternative of a typable row is compiled with the frozen Fig 2 compiler exactly as scripts/a1c_client.py does
(lit_gold.expand, at most 12 alternatives, typed_core.compile_record arm A1). Status: ok | untypable | invalid | missing.
Public claim text and dictionary metadata only; prints counts and (validate mode) item ids with compiler messages.
usage: convert_round2.py --form <xlsx|csv> --annotator A|B|C|ADJ [--validate] [--practice]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
H2 = Path(__file__).resolve().parents[1]
EXT = H2.parent
P3 = EXT.parents[2]
sys.path.insert(0, str(P3 / "paper/_pylib"))
sys.path.insert(0, str(P3 / "typed_falsification/scripts"))
sys.path.insert(0, str(EXT / "scripts"))
sys.path.insert(0, str(H2 / "scripts"))
import lit_gold as lg  # noqa: E402
import round2_form as rf  # noqa: E402
from typed_core import Invalid, compile_record, spec_key  # noqa: E402

MAX_ALT = 12


def read_form(path: Path) -> dict:
    """item_id -> row dict (annotator fields as strings)."""
    if path.suffix.lower() == ".csv":
        rows = list(csv.DictReader(open(path, newline="", encoding="utf-8-sig")))
    else:
        from openpyxl import load_workbook
        ws = load_workbook(path, data_only=True)["items"]
        it = ws.iter_rows(values_only=True)
        hdr = [str(h).strip() if h is not None else "" for h in next(it)]
        rows = [dict(zip(hdr, r)) for r in it if r and any(v not in (None, "") for v in r)]
    missing = [f for f in rf.FIELDS if rows and f not in rows[0]]
    if missing:
        raise SystemExit(f"form lacks columns {missing}")
    out = {}
    for r in rows:
        iid = rf._s(r.get("item_id"))
        if iid:
            if iid in out:
                raise SystemExit(f"duplicate item {iid}")
            out[iid] = r
    return out


def compile_alts(rec: dict) -> list:
    alts = lg.expand(rec)
    if len(alts) > MAX_ALT:
        raise Invalid(f"too many alternative operationalisations ({len(alts)} > {MAX_ALT})")
    keys = []
    for k, a in enumerate(alts):
        try:
            keys.append(spec_key(compile_record(a, "A1", lg.COLUMNS)))
        except Invalid as e:
            raise Invalid(str(e) if len(alts) == 1 else f"alternative {k + 1} of {len(alts)}: {e}")
    return keys


def judge(row: dict | None) -> dict:
    if row is None:
        return dict(status="missing", record=None, u_code=None, error="item not in the returned form", spec_keys=None)
    st, rec, code, err = rf.row_to_record(row)
    if st == "blank":
        return dict(status="missing", record=None, u_code=None, error=err, spec_keys=None)
    if st == "ok":
        try:
            return dict(status="ok", record=rec, u_code=None, error=None, spec_keys=sorted(compile_alts(rec)))
        except Invalid as e:
            return dict(status="invalid", record=rec, u_code=None, error=str(e), spec_keys=None)
    return dict(status=st, record=rec, u_code=code, error=err, spec_keys=None)


def convert(rows: dict, items: dict, label: str, out: Path, source_sha: str, validate: bool = False) -> Counter:
    """items: item_id -> claim_id (the expected set)."""
    extra = sorted(set(rows) - set(items))
    if extra:
        raise SystemExit(f"form has {len(extra)} unknown item ids (first {extra[:3]})")
    cnt, msgs = Counter(), []
    if not validate:
        out.mkdir(parents=True, exist_ok=True)
    for iid, cid in items.items():
        row = rows.get(iid)
        j = judge(row)
        cnt[j["status"]] += 1
        if validate:
            if j["status"] in ("invalid", "missing"):
                msgs.append(f"{iid}\t{j['status']}\t{j['error']}")
            continue
        minutes = rf._s(row.get("minutes")) if row else ""
        rec = dict(unit_id=cid, item_id=iid, arm="A1c", model=f"human_{label}", status=j["status"], record=j["record"],
                   u_code=j["u_code"], u_class=rf.U_TO_CLASS.get(j["u_code"]) if j["u_code"] else None,
                   spec_keys=j["spec_keys"], n_alternatives=len(j["spec_keys"]) if j["spec_keys"] else 0,
                   error=j["error"], minutes=minutes, source_form_sha256=source_sha,
                   converted=datetime.now().isoformat(timespec="seconds"))
        (out / f"{cid}.json").write_text(json.dumps(rec))
    if validate:
        return cnt, msgs
    return cnt, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--form", required=True)
    ap.add_argument("--annotator", required=True)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--practice", action="store_true")
    a = ap.parse_args()
    key = json.load(open(H2 / "private/KEY_round2.json"))
    if a.practice:
        items = {p: v["claim_id"] for p, v in key["practice"].items()}
    elif a.annotator == "ADJ":
        items = json.load(open(H2 / "private/ADJ_INDEX.json"))["items"]
    else:
        items = {h: v["claim_id"] for h, v in key["items"].items()}
    path = Path(a.form)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = read_form(path)
    tag = ("PRACTICE_" if a.practice else "") + f"H2_{a.annotator}"
    cnt, msgs = convert(rows, items, a.annotator, H2 / "runs" / tag, sha, a.validate)
    print(f"{tag}: form sha256 {sha[:16]}; {dict(cnt)} over {len(items)} items")
    if a.validate:
        rep = H2 / "results" / f"validation_{tag}_{datetime.now():%Y%m%d_%H%M%S}.txt"
        rep.write_text("item_id\tstatus\tcompiler message (no curated record shown)\n" + "\n".join(msgs) + "\n")
        print(f"validation report: {rep.relative_to(H2)} ({len(msgs)} items to fix)")


if __name__ == "__main__":
    main()
