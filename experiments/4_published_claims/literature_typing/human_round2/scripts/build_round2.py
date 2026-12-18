#!/usr/bin/env python3
"""Human round 2 (DRAFT, not launched): draw the item sample, build blank annotation forms, the practice set and the
private key; copy the codebook and the data dictionary exactly as the A1c models received them; write checksums.

Sample (seed 20261121, fixed in prespecified_human_round2.txt):
  every F claim with a curated T record (143; all are audit claims)
  + 100 F claims with a U class (stratified: U-dict 40, U-form 40, U-vague 20; U-vague over-sampled, reweighted)
  + 50 of the 123 other audit claims (L-random 8 of 20, L-enriched 42 of 103; proportional)
Practice (outside the sample, with an answer key): 2 dev T + 4 dev U + 8 unsampled audit claims + 4 unsampled F U.
Annotators see a neutral id and the claim text only: no PMID, set, class, curated record or model output.
Public claim text and dictionary metadata only; no data are read. Prints aggregates only.
usage: build_round2.py [--check-only]
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import sys
from collections import Counter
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
from typed_core import compile_record, spec_key  # noqa: E402

SEED = 20261121
N_U = {"U-dict": 40, "U-form": 40, "U-vague": 20}
N_L = {"test": 8, "enriched": 42}
ANNOTATORS = ["A", "B", "C"]          # C = optional third annotator (form built; used only if recruited)


def load(name):
    return [json.loads(l) for l in open(EXT / f"lit/claims_{name}.jsonl")]


def keys_of(rec):
    return sorted(spec_key(compile_record(a, "A1", lg.COLUMNS)) for a in lg.expand(rec))


def u_code(c):
    """Expected codebook U code for a curated U class (practice key and mock only)."""
    if c["class"] == "U-dict":
        return "U2"
    if c["class"] == "U-vague":
        return "U4"
    return "U3" if c["reason"] in ("compound_group", "multi_level_contrast", "modifier_no_subgroup") else "U1"


def roundtrip(claims):
    """Every curated record must survive record -> form row -> record with identical compiled specs."""
    bad = 0
    for c in claims:
        for g in c.get("gold") or []:
            st, rec, _, err = rf.row_to_record(rf.record_to_row(g))
            if st != "ok" or keys_of(rec) != keys_of(g):
                bad += 1
    return bad


def write_form(path_stem: Path, items: list, title: str):
    """items: list of (item_id, claim). Writes .xlsx (with drop-down lists) and .csv (same columns)."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ws = wb.active
    ws.title = "items"
    ws.append(rf.FIELDS)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDDDDD")
    for iid, claim in items:
        ws.append([iid, claim] + [""] * len(rf.ANNOTATOR_FIELDS))
    widths = {"item_id": 8, "claim": 70, "untypable_reason": 40, "note": 40}
    for j, f in enumerate(rf.FIELDS, 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = widths.get(f, 18)
    for row in ws.iter_rows(min_row=2, min_col=2, max_col=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "C2"
    lists = wb.create_sheet("lists")
    cols = {"decision": rf.DECISIONS, "type": rf.TYPES, "direction": rf.DIRECTIONS, "stronger": rf.STRONGER,
            "stronger_in": rf.STRONGER_IN, "untypable_code": rf.U_CODES}
    for j, (k, vals) in enumerate(cols.items(), 1):
        lists.cell(1, j, k)
        for i, v in enumerate(vals, 2):
            lists.cell(i, j, v)
    lists.sheet_state = "hidden"
    n = len(items) + 1
    for field, j in (("decision", 1), ("type", 2), ("exposure_direction", 3), ("exposure_B_direction", 3),
                     ("outcome_direction", 3), ("stronger", 4), ("stronger_in", 5), ("untypable_code", 6)):
        letter = lists.cell(1, j).column_letter
        dv = DataValidation(type="list", formula1=f"=lists!${letter}$2:${letter}${len(list(cols.values())[j - 1]) + 1}",
                            allow_blank=True)
        col = ws.cell(1, rf.FIELDS.index(field) + 1).column_letter
        dv.add(f"{col}2:{col}{n}")
        ws.add_data_validation(dv)
    ref = wb.create_sheet("reference")
    ref.append(["Dictionary columns (exact spelling)", "Named subgroups", "Categorical levels", "Assumption codes",
                "Untypable codes"])
    import typed_client as tc
    subs = list(tc.SUBGROUPS)
    cats = [f"level:{k}={v}" for k, vs in tc.CATEGORICAL.items() for v in vs]
    rows = max(len(lg.COLUMNS), len(subs), len(cats))
    for i in range(rows):
        ref.append([lg.COLUMNS[i] if i < len(lg.COLUMNS) else "", f"subgroup:{subs[i]}" if i < len(subs) else "",
                    cats[i] if i < len(cats) else "", rf.ASSUMPTIONS[i] if i < len(rf.ASSUMPTIONS) else "",
                    rf.U_CODES[i] if i < len(rf.U_CODES) else ""])
    for j in range(1, 6):
        ref.column_dimensions[ref.cell(1, j).column_letter].width = 36
    ses = wb.create_sheet("sessions")
    ses.append(["date (YYYY-MM-DD)", "start (HH:MM)", "end (HH:MM)", "items completed in this session", "note"])
    meta = wb.create_sheet("about")
    meta.append([title])
    meta.append(["Read INSTRUCTIONS.md, CODEBOOK_A1c_v1.txt and DATA_DICTIONARY.txt before starting."])
    wb.save(path_stem.with_suffix(".xlsx"))
    with open(path_stem.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(rf.FIELDS)
        for iid, claim in items:
            w.writerow([iid, claim] + [""] * len(rf.ANNOTATOR_FIELDS))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    check_only = "--check-only" in sys.argv
    F, LT, LE, DEV = load("fresh"), load("test"), load("enriched"), load("dev")
    by = {c["claim_id"]: c for c in F + LT + LE + DEV}
    audit = {r["claim_id"] for r in csv.DictReader(open(P3 / "paper/supplementary/ST1_claims.csv"))}
    T_all = [c for c in F + LT + LE if c["class"] == "T"]
    assert {c["claim_id"] for c in T_all} == audit, "audit claims != curated T claims of F + L"
    bad = roundtrip(T_all + [c for c in DEV if c["class"] == "T"])
    print(f"round trip of curated records through the form: {bad} failures over {len(T_all) + 2} claims")
    if bad:
        raise SystemExit("form encoding is not lossless; fix round2_form.py first")
    if check_only:
        return
    rng = random.Random(SEED)
    FT = sorted(c["claim_id"] for c in F if c["class"] == "T")
    FU = {k: sorted(c["claim_id"] for c in F if c["class"] == k) for k in N_U}
    U_s = {k: rng.sample(FU[k], n) for k, n in N_U.items()}
    LT_T = sorted(c["claim_id"] for c in LT if c["class"] == "T")
    LE_T = sorted(c["claim_id"] for c in LE if c["class"] == "T")
    L_s = {"test": rng.sample(LT_T, N_L["test"]), "enriched": rng.sample(LE_T, N_L["enriched"])}
    sample = FT + [x for k in N_U for x in U_s[k]] + L_s["test"] + L_s["enriched"]
    assert len(sample) == len(set(sample)) == 293
    # practice: outside the sample
    dev_T = sorted(c["claim_id"] for c in DEV if c["class"] == "T")
    dev_U = rng.sample(sorted(c["claim_id"] for c in DEV if c["class"] == "U-dict"), 2) + \
        rng.sample(sorted(c["claim_id"] for c in DEV if c["class"] == "U-form"), 2)
    rest_L = rng.sample(sorted(set(LT_T) - set(L_s["test"])), 2) + rng.sample(sorted(set(LE_T) - set(L_s["enriched"])), 6)
    rest_U = rng.sample(sorted(set(FU["U-vague"]) - set(U_s["U-vague"])), 2) + \
        rng.sample(sorted(set(FU["U-dict"]) - set(U_s["U-dict"])), 1) + rng.sample(sorted(set(FU["U-form"]) - set(U_s["U-form"])), 1)
    practice = dev_T + dev_U + rest_L + rest_U
    assert len(practice) == 18 and not set(practice) & set(sample)
    rng.shuffle(practice)
    master = sample[:]
    rng.shuffle(master)
    ids = {f"H{i:03d}": cid for i, cid in enumerate(master, 1)}
    inv = {v: k for k, v in ids.items()}
    orders = {}
    for j, a in enumerate(ANNOTATORS, 1):
        o = list(ids)
        random.Random(SEED + j).shuffle(o)
        orders[a] = o
    pids = {f"P{i:02d}": cid for i, cid in enumerate(practice, 1)}
    # overlap with earlier checks (aggregate only)
    bF = set(json.load(open(EXT / "provenance/_KEY_blind_F.json"))["items"].values())
    c40 = set(json.load(open(EXT / "gold/_KEY_check.json"))["claims"].values())
    setname = {**{c["claim_id"]: "F" for c in F}, **{c["claim_id"]: "L-random" for c in LT},
               **{c["claim_id"]: "L-enriched" for c in LE}, **{c["claim_id"]: "dev" for c in DEV}}
    key = {"seed": SEED, "n_items": len(ids), "design": {"F_T": len(FT), "F_U": N_U, "L_audit": N_L},
           "items": {h: dict(claim_id=c, set=setname[c], gold_class=by[c]["class"], in_audit=c in audit,
                             in_blind_F=c in bF, in_check40=c in c40) for h, c in ids.items()},
           "orders": orders, "practice": {p: dict(claim_id=c, set=setname[c], gold_class=by[c]["class"]) for p, c in pids.items()}}
    (H2 / "private").mkdir(exist_ok=True)
    (H2 / "private/KEY_round2.json").write_text(json.dumps(key, indent=1))
    # practice answer key (coordinator only; given to annotators after the practice round)
    rows = []
    for p, c in pids.items():
        cl = by[c]
        if cl["class"] == "T":
            for k, g in enumerate(cl["gold"]):
                r = rf.record_to_row(g)
                rows.append({"item_id": p, "claim": cl["claim"], "accepted_reading": k + 1, **r, "note": cl.get("note", "")})
        else:
            r = rf.record_to_row({"type": "untypable", "reason": cl["reason"]}, u_code(cl))
            rows.append({"item_id": p, "claim": cl["claim"], "accepted_reading": 1, **r,
                         "note": f"curated class {cl['class']} ({cl['reason']})"})
    with open(H2 / "private/PRACTICE_KEY.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["item_id", "claim", "accepted_reading"] + rf.ANNOTATOR_FIELDS)
        w.writeheader()
        w.writerows(rows)
    M = H2 / "materials"
    M.mkdir(exist_ok=True)
    for a in ANNOTATORS:
        write_form(M / f"FORM_round2_annotator{a}", [(h, by[ids[h]]["claim"]) for h in orders[a]],
                   f"Human typing round 2 - annotator {a} - {len(ids)} items")
    write_form(M / "PRACTICE_FORM", [(p, by[c]["claim"]) for p, c in pids.items()], "Human typing round 2 - practice (18 items)")
    shutil.copyfile(EXT / "prompts/system_A1c.txt", M / "CODEBOOK_A1c_v1.txt")
    import typed_client as tc
    (M / "DATA_DICTIONARY.txt").write_text(tc.render_dictionary(tc.G / "data/null_tables/perm_01", "A1") + "\n")
    print(f"sample {len(ids)} items: F T {len(FT)}, F U {sum(N_U.values())} {dict(N_U)}, audit L {sum(N_L.values())} {dict(N_L)}")
    print(f"  curated class mix: {dict(Counter(by[c]['class'] for c in sample))}; audit claims covered "
          f"{sum(c in audit for c in sample)}/{len(audit)}")
    print(f"  overlap with earlier blind F set (model re-annotation) {sum(c in bF for c in sample)}; with the 40-claim human "
          f"check {sum(c in c40 for c in sample)}")
    print(f"practice {len(pids)} items: {dict(Counter(by[c]['class'] for c in practice))}")
    files = sorted(H2.glob("*.md")) + sorted(H2.glob("prespecified_*.txt")) + sorted(p for p in (H2 / "materials").iterdir()) + \
        sorted(p for p in (H2 / "private").iterdir() if not p.name.startswith(("_", "ADJ_INDEX"))) + sorted((H2 / "scripts").glob("*.py"))
    man = [f"{sha(p)}  {p.relative_to(P3)}" for p in files if p.is_file()]
    (H2 / "MANIFEST_sha256.txt").write_text("\n".join(man) + "\n")
    print(f"manifest: {len(man)} files")


if __name__ == "__main__":
    main()
