#!/usr/bin/env python3
"""VAL-D analysis (amendment D-V1 of prespecified_E3b.txt), written 2026-12-11 before any form is returned.

Inputs: returned/FORM_D1.xlsx, returned/FORM_D2.xlsx; returned/ADJ_decisions.csv (item_id, answer) for items where the
raters differ (adjudicator X.L., shown both answers and the item, not the keyword output); private/KEY_dircheck.json.
Keyword sign -> coefficient sign: positive -> positive, negative -> negative, both/none -> unclear.
Endpoints: per rater and for the consensus, agreement with the keyword rule (3 classes) and Cohen's kappa, overall and by
coding (E3 slope, E3b decline); inter-rater kappa; per stratum (coding x keyword sign) the share confirmed by the
consensus; the ED2d quantity "wrong direction" (sign opposite to the coding's correct sign: E3 negative, E3b positive)
re-estimated by weighting each stratum's consensus answers with its pool size, beside the keyword value.
Reading (prewritten): if consensus agreement with the keyword rule is >= 0.85 in both codings, "the keyword
classification is supported"; otherwise ED2d is reported with the re-estimated shares.
usage: python analyze_dircheck.py [--adjudication-sheet]
"""
import argparse
import json
import sys
from pathlib import Path

DC = Path(__file__).resolve().parents[1]
P3 = DC.parents[3]
sys.path.insert(0, str(P3 / "paper/_pylib"))
import openpyxl  # noqa: E402

MAP = {"positive": "positive", "negative": "negative", "both/none": "unclear"}
CORRECT = {"e3": "negative", "e3b": "positive"}


def read(r):
    ws = openpyxl.load_workbook(DC / f"returned/FORM_{r}.xlsx", data_only=True)["Items"]
    return {row[0]: str(row[4] or "").strip().lower() for row in ws.iter_rows(min_row=2, values_only=True) if row[0]}


def kappa(x, y):
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    cats = set(x) | set(y)
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adjudication-sheet", action="store_true")
    a = ap.parse_args()
    K = json.load(open(DC / "private/KEY_dircheck.json"))
    key, pool = K["items"], K["pool"]
    d1, d2 = read("D1"), read("D2")
    ids = sorted(key)
    dis = [i for i in ids if d1.get(i) != d2.get(i)]
    if a.adjudication_sheet:
        with open(DC / "returned/ADJ_sheet.csv", "w") as f:
            f.write("item_id,rater1,rater2,answer\n")
            for i in dis:
                f.write(f"{i},{d1.get(i)},{d2.get(i)},\n")
        print(f"{len(dis)} disagreements -> returned/ADJ_sheet.csv")
        return
    adj = {}
    if dis:
        for line in open(DC / "returned/ADJ_decisions.csv").read().splitlines()[1:]:
            adj[line.split(",")[0]] = line.split(",")[-1].strip().lower()
    cons = {i: d1[i] if d1.get(i) == d2.get(i) else adj[i] for i in ids}
    kw = {i: MAP[key[i]["keyword_sign"]] for i in ids}
    L = ["VAL-D direction check: 60 sub-hypotheses (6 strata x 10), two raters, adjudicated"]
    for lab, ans in (("D1", d1), ("D2", d2), ("consensus", cons)):
        x = [ans.get(i, "") for i in ids]
        y = [kw[i] for i in ids]
        L.append(f"{lab} vs keyword: agreement {sum(p == q for p, q in zip(x, y))}/{len(ids)}, kappa {kappa(x, y):.3f}")
    L.append(f"inter-rater kappa {kappa([d1.get(i, '') for i in ids], [d2.get(i, '') for i in ids]):.3f}; "
             f"adjudicated {len(dis)}")
    ok_codings = []
    for coding in ("e3", "e3b"):
        sub = [i for i in ids if key[i]["coding"] == coding]
        ag = sum(cons[i] == kw[i] for i in sub) / len(sub)
        ok_codings.append(ag >= 0.85)
        # re-estimated share "wrong direction" in the pool of this coding
        tot = sum(v for k, v in pool.items() if k.startswith(coding + "|"))
        est = 0.0
        kw_wrong = 0.0
        for s in ("positive", "negative", "both/none"):
            n_pool = pool.get(f"{coding}|{s}", 0)
            items = [i for i in sub if key[i]["keyword_sign"] == s]
            if not items:
                continue
            wrong_rate = sum(cons[i] not in ("unclear", CORRECT[coding]) for i in items) / len(items)
            est += n_pool * wrong_rate
            kw_wrong += n_pool * (MAP[s] not in ("unclear", CORRECT[coding]))
            conf = sum(cons[i] == MAP[s] for i in items)
            L.append(f"  {coding} keyword {s}: confirmed {conf}/{len(items)}")
        L.append(f"{coding}: consensus agreement {ag:.3f}; share 'wrong direction' keyword {kw_wrong / tot:.3f} -> "
                 f"re-estimated {est / tot:.3f} (pool {tot})")
    L.append("reading: " + ("the keyword classification is supported (agreement >= 0.85 in both codings)."
                            if all(ok_codings) else
                            "agreement < 0.85 in at least one coding; ED2d is reported with the re-estimated shares."))
    (DC / "results").mkdir(exist_ok=True)
    (DC / "results/VAL_D_summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
