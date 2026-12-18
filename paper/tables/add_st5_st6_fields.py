#!/usr/bin/env python3
"""2026-12-17 (NMI round, author approved): grouping fields so that Fig. 5d and Fig. 5f can be traced row by row.
ST5_claims  + fidelity_group  (the group of Fig. 5d, from the fidelity labels of the claim's tested readings)
ST6_readings + reading_fidelity (adjudicated label of each tested reading), same_people_pair (CDR-SB / MMSE pair of Fig. 5f),
               same_people_supported (decision of that reading on the people with both slopes; threshold of the main e-BH).
Inputs: experiments/4_published_claims/imaging_audit/fidelity/results/FC_readings.csv (claim_id, reading, group only; rater notes are not read into the tables)
        experiments/4_published_claims/imaging_audit/results/audit_sv/CB_measure_pairs_same_people_pairs.csv (pair-level decisions, measure_pairs_same_people_rows.py)
Writes the two CSVs in paper/supplementary and the two sheets (+ README rows) of Supplementary_Tables.xlsx. Idempotent."""
import copy
from pathlib import Path

import openpyxl
import pandas as pd

P3 = Path(__file__).resolve().parents[2]
SUP = P3 / "paper/supplementary"
FC = pd.read_csv(P3 / "experiments/4_published_claims/imaging_audit/fidelity/results/FC_readings.csv", usecols=["claim_id", "reading", "group"])
PR = pd.read_csv(P3 / "experiments/4_published_claims/imaging_audit/results/audit_sv/CB_measure_pairs_same_people_pairs.csv")

S5 = pd.read_csv(SUP / "ST5_claims.csv", dtype=str, keep_default_na=False)
S6 = pd.read_csv(SUP / "ST6_readings.csv", dtype=str, keep_default_na=False)
for D, cols in ((S5, ["fidelity_group"]), (S6, ["reading_fidelity", "same_people_pair", "same_people_supported"])):
    for c in cols:
        if c in D.columns:
            del D[c]

# ---- ST6: per-reading fidelity label (tested readings only)
LAB = {"A": "keeps the claim or approximates it by a written convention", "C": "changes the claim", "U": "cannot be judged"}
FC["reading"] = FC.reading.astype(int).astype(str)
key6 = list(zip(S6.claim_id, S6.reading))
tested = S6.testable.eq("yes")
# the fidelity review labelled all 851 admissible readings; the tables and Fig. 5d use the 744 tested ones
assert len(FC) == 851 and set(zip(FC.claim_id, FC.reading)) == set(key6)
FC = FC[[k in {kk for kk, t in zip(key6, tested) if t} for k in zip(FC.claim_id, FC.reading)]]
fid = FC.set_index(["claim_id", "reading"]).group
assert tested.sum() == 744 and len(fid) == 744
S6["reading_fidelity"] = [LAB[fid[k]] if t else "" for k, t in zip(key6, tested)]
assert (S6.reading_fidelity == LAB["C"]).sum() == 632        # Results: changes in 632 of 744 readings

# ---- ST6: same-people CDR-SB / MMSE pairs (Fig. 5f)
pair, sup = {}, {}
for r in PR.itertuples():
    for rd, s in ((r.reading_c, r.supported_cdr_sb_same_people), (r.reading_m, r.supported_mmse_same_people)):
        k = (r.claim_id, str(int(rd)))
        assert k not in pair
        pair[k], sup[k] = r.pair_id, "yes" if bool(s) else "no"
S6["same_people_pair"] = [pair.get(k, "") for k in key6]
S6["same_people_supported"] = [sup.get(k, "") for k in key6]
assert len(PR) == 60 and PR.claim_id.nunique() == 37
disc = PR[PR.supported_cdr_sb_same_people.astype(bool) != PR.supported_mmse_same_people.astype(bool)]
assert len(disc) == 13 and (PR.supported_cdr_sb_same_people.astype(bool) & ~PR.supported_mmse_same_people.astype(bool)).sum() == 10
# Results: every discordant pair includes at least one reading judged to change the claim
for r in disc.itertuples():
    assert "C" in {fid[(r.claim_id, str(int(r.reading_c)))], fid[(r.claim_id, str(int(r.reading_m)))]}

# ---- ST5: group of Fig. 5d
g = FC.groupby("claim_id").group.apply(lambda z: "".join(sorted(set(z))))
G = {"A": "all tested readings keep the claim", "AC": "some keep it, some change it", "C": "all tested readings change the claim"}
S5["fidelity_group"] = [("" if c not in g.index else G.get(g[c], "not in Fig. 5d: a tested reading could not be judged")) for c in S5.claim_id]
cnt = S5.fidelity_group.value_counts().to_dict()
assert (cnt[G["A"]], cnt[G["AC"]], cnt[G["C"]], cnt["not in Fig. 5d: a tested reading could not be judged"]) == (37, 37, 162, 5), cnt
sup5 = S5[S5.fidelity_group.isin(G.values())].groupby("fidelity_group").discovered_parametric.apply(lambda z: (z == "yes").sum()).to_dict()
assert (sup5[G["A"]], sup5[G["AC"]], sup5[G["C"]]) == (23, 24, 103), sup5      # Fig. 5d: 23/37, 24/37, 103/162

S5.to_csv(SUP / "ST5_claims.csv", index=False)
S6.to_csv(SUP / "ST6_readings.csv", index=False)

# ---- workbook: replace the two sheets' values column by column, keeping the header style
wb = openpyxl.load_workbook(SUP / "Supplementary_Tables.xlsx")
for sheet, D in (("ST5_claims", S5), ("ST6_readings", S6)):
    ws = wb[sheet]
    head = [c.value for c in ws[1]]
    hstyle = ws.cell(1, 1)
    for j, col in enumerate(D.columns, 1):
        if j <= len(head):
            assert head[j - 1] == col, (sheet, j, head[j - 1], col)
            continue
        h = ws.cell(1, j, col)
        h.font, h.fill, h.alignment, h.border = (copy.copy(hstyle.font), copy.copy(hstyle.fill), copy.copy(hstyle.alignment),
                                                 copy.copy(hstyle.border))
        for i, v in enumerate(D[col], 2):
            ws.cell(i, j, v if v != "" else None)
    assert ws.max_row == len(D) + 1
R = wb["README"]
rows = {str(R.cell(i, 1).value or "")[:40]: i for i in range(1, R.max_row + 1)}
add5 = ("reading_fidelity / fidelity_group (ST5): whether the claim's tested readings keep the claim, change it or both, from the "
        "adjudicated labels of ST6 (reading_fidelity); fidelity_group is the group of Fig. 5d, which leaves out the 5 claims with a "
        "reading that could not be judged.")
add6 = ("reading_fidelity (ST6): adjudicated label of each tested reading (keeps the claim or approximates it by a written convention; "
        "changes the claim; cannot be judged). same_people_pair / same_people_supported: the 60 pairs of readings of one claim that "
        "differ only in the scale of cognitive decline (CDR-SB versus MMSE slope), re-tested on the people with both slopes, and "
        "the decision of each reading there (threshold of the main reading-level e-BH); 13 pairs disagree (Fig. 5f).")
for txt, after in ((add5, "log10_e_*: log10 of the claim e-value"), (add6, "n_people_external: people from the externa")):
    if any(str(R.cell(i, 1).value or "").startswith(txt[:30]) for i in range(1, R.max_row + 1)):
        continue
    i = next(i for i in range(1, R.max_row + 1) if str(R.cell(i, 1).value or "").startswith(after))
    R.insert_rows(i + 1)
    R.cell(i + 1, 1, txt)
    R.cell(i + 1, 1).font = copy.copy(R.cell(i, 1).font)
    R.cell(i + 1, 1).alignment = copy.copy(R.cell(i, 1).alignment)
wb.save(SUP / "Supplementary_Tables.xlsx")
print("ST5", S5.shape, cnt)
print("ST6", S6.shape, S6.reading_fidelity.value_counts().to_dict(), "pairs", len(PR), "discordant", len(disc))
