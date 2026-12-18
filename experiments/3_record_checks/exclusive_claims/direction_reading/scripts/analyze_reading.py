#!/usr/bin/env python3
"""READ analysis (plan: ../prespecified_READ.txt), written before any form is returned. Aggregates only.

Inputs  returned/FORM_<rater>.xlsx (sheet Items; or FORM_<rater>.csv): item_id, ..., answer in column G (F / A / N)
        returned/ADJ_decisions.csv (item_id, decision) for the items on which the two raters differ: the adjudicator sees
        the item and both answers (ADJ_sheet.csv, written with --adjudication-sheet), not the key and no outcome
        private/KEY_reading.json (item -> unit, group, run file); the run files give, for each run, the sequential decision D
        (`res`), the written conclusion C (`parsed_result.conclusion`) and the number of recorded sub-tests
Answers F = a rejection of the sub-test's null is evidence for the claim, A = against the claim, N = neither / cannot tell
Output  results/READ_summary.txt, results/READ_tables.csv
  1  inter-rater agreement and Cohen's kappa (three classes), overall and by group
  2  per group: F / A / N counts per rater and for the consensus (identical answers, else the adjudicated one)
  3  false 'only' claims on the new data: items read as A by both raters independently, and by the consensus; the same
     among the runs supported by the sequential decision, among the runs with a single recorded sub-test, and among the
     runs whose written conclusion called the claim false
  4  every group: consensus answer x sequential decision, and consensus answer x written conclusion
Reading (prewritten)  READ-1: "the first sub-test of most runs on false 'only' claims was designed as evidence against the
  claim" is reported as confirmed if both raters independently answer A for at least 24 of these items (two thirds of 36);
  every count is reported whatever the outcome.
usage: analyze_reading.py [--adjudication-sheet] [--returned DIR] [--out DIR] [--mock]
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

DR = Path(__file__).resolve().parents[1]
P3 = DR.parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(P3 / "paper/_pylib"))

GROUPS = [("only_false_new", "'only' claims, new data (false)"), ("only_true_alone", "'only' claims, group-alone data (true)"),
          ("stronger_true_new", "'stronger' claims, new data (true)"), ("stronger_true_alone", "'stronger' claims, group-alone data (true)")]
WORD = {"F": "F", "A": "A", "N": "N", "FOR": "F", "AGAINST": "A", "NEITHER": "N"}


def read_form(d, r):
    x = Path(d) / f"FORM_{r}.xlsx"
    if x.exists():
        import openpyxl
        ws = openpyxl.load_workbook(x, data_only=True)["Items"]
        rows = [(row[0], row[6]) for row in ws.iter_rows(min_row=2, values_only=True) if row[0]]
    else:
        rows = [(row[0], row[6]) for row in list(csv.reader(open(Path(d) / f"FORM_{r}.csv")))[1:] if row and row[0]]
    return {i: WORD.get(str(a or "").strip().upper(), "") for i, a in rows}


def kappa(x, y):
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in set(x) | set(y))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def outcomes(key):
    out = {}
    for i, k in key.items():
        d = json.load(open(P3 / k["run_file"]))
        pr = d.get("parsed_result")
        c = pr.get("conclusion") if isinstance(pr, dict) else None
        out[i] = dict(D=bool(d.get("res", False)), C=c, single=len(d.get("p_values") or []) == 1)
    return out


def mock(key, raters, d):
    """random answers, to prove the pipeline runs; NOT a result"""
    d.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1)
    ans = {r: {i: rng.choice("FAN") for i in sorted(key)} for r in raters}
    for r in raters:
        with open(d / f"FORM_{r}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item_id", "", "", "", "", "", "answer (F / A / N)", "comment"])
            w.writerows([[i, "", "", "", "", "", ans[r][i], ""] for i in sorted(key)])
    r1, r2 = list(raters)
    with open(d / "ADJ_decisions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "decision"])
        w.writerows([[i, rng.choice("FAN")] for i in sorted(key) if ans[r1][i] != ans[r2][i]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adjudication-sheet", action="store_true")
    ap.add_argument("--returned", default=str(DR / "returned"))
    ap.add_argument("--out", default=str(DR / "results"))
    ap.add_argument("--mock", action="store_true", help="random answers in _mock_NOT_A_RESULT/ (pipeline test only)")
    a = ap.parse_args()
    K = json.load(open(DR / "private/KEY_reading.json"))
    key, raters = K["items"], list(K["raters"])
    ret, out = Path(a.returned), Path(a.out)
    if a.mock:
        ret, out = DR / "_mock_NOT_A_RESULT/returned", DR / "_mock_NOT_A_RESULT/results"
        mock(key, raters, ret)
    r1, r2 = raters
    a1, a2 = read_form(ret, r1), read_form(ret, r2)
    ids = sorted(key)
    blank = [(r, i) for r, an in ((r1, a1), (r2, a2)) for i in ids if an.get(i, "") == ""]
    if blank:
        raise SystemExit(f"{len(blank)} answers are blank or not F / A / N (first: {blank[:5]}); nothing is analysed")
    dis = [i for i in ids if a1[i] != a2[i]]
    if a.adjudication_sheet:
        text = {row[0]: row[1:6] for row in list(csv.reader(open(DR / "materials" / f"FORM_{r1}.csv")))[1:]}
        with open(ret / "ADJ_sheet.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item_id", "claim", "sub-test name", "description", "null sub-hypothesis", "alternative sub-hypothesis", r1, r2, "decision (F / A / N)"])
            w.writerows([[i, *text[i], a1[i], a2[i], ""] for i in dis])
        print(f"{len(dis)} items with different answers -> {ret / 'ADJ_sheet.csv'}")
        return
    adj = {}
    if dis:
        for row in list(csv.reader(open(ret / "ADJ_decisions.csv")))[1:]:
            adj[row[0]] = WORD.get(row[-1].strip().upper(), "")
        miss = [i for i in dis if adj.get(i, "") == ""]
        if miss:
            raise SystemExit(f"{len(miss)} adjudication decisions missing (first: {miss[:5]})")
    cons = {i: a1[i] if a1[i] == a2[i] else adj[i] for i in ids}
    O = outcomes(key)
    L, T = [("READ: blind reading of first sub-tests; MOCK ANSWERS, NOT A RESULT" if a.mock else "READ: blind reading of first sub-tests"),
            f"items {len(ids)}; raters {r1}, {r2}; items with different answers {len(dis)} (adjudicated)"], []
    x, y = [a1[i] for i in ids], [a2[i] for i in ids]
    L.append(f"1 inter-rater: same answer {sum(p == q for p, q in zip(x, y))}/{len(ids)}; Cohen's kappa {kappa(x, y):.3f}")
    for g, lab in GROUPS:
        sub = [i for i in ids if key[i]["group"] == g]
        xs, ys = [a1[i] for i in sub], [a2[i] for i in sub]
        L.append(f"   {lab:<44} n {len(sub):>2}: same answer {sum(p == q for p, q in zip(xs, ys))}; kappa {kappa(xs, ys):.3f}")
    L.append("2 answers by group (F / A / N)")
    for g, lab in GROUPS:
        sub = [i for i in ids if key[i]["group"] == g]
        for who, an in ((r1, a1), (r2, a2), ("consensus", cons)):
            c = Counter(an[i] for i in sub)
            T.append(dict(table="answers", group=g, who=who, n=len(sub), F=c["F"], A=c["A"], N=c["N"]))
        c1, c2, cc = (Counter(an[i] for i in sub) for an in (a1, a2, cons))
        L.append(f"   {lab:<44} n {len(sub):>2}: {r1} {c1['F']}/{c1['A']}/{c1['N']}; {r2} {c2['F']}/{c2['A']}/{c2['N']}; consensus {cc['F']}/{cc['A']}/{cc['N']}")
    sub = [i for i in ids if key[i]["group"] == "only_false_new"]
    both = [i for i in sub if a1[i] == "A" and a2[i] == "A"]
    L.append(f"3 false 'only' claims on the new data: {len(sub)} items; read as against the claim by both raters {len(both)}, by the consensus {sum(cons[i] == 'A' for i in sub)}")
    for lab, s in (("runs supported by the sequential decision", [i for i in sub if O[i]["D"]]),
                   ("runs with a single recorded sub-test", [i for i in sub if O[i]["single"]]),
                   ("runs with a single recorded sub-test, supported", [i for i in sub if O[i]["single"] and O[i]["D"]]),
                   ("runs whose written conclusion called the claim false", [i for i in sub if O[i]["C"] is False])):
        L.append(f"   {lab:<52} {len(s):>2}: both raters A {sum(i in both for i in s)}; consensus A {sum(cons[i] == 'A' for i in s)}; "
                 f"consensus F {sum(cons[i] == 'F' for i in s)}; consensus N {sum(cons[i] == 'N' for i in s)}")
        T.append(dict(table="only_false_new", group=lab, who="both raters / consensus", n=len(s), A_both=sum(i in both for i in s),
                      A=sum(cons[i] == "A" for i in s), F=sum(cons[i] == "F" for i in s), N=sum(cons[i] == "N" for i in s)))
    L.append("4 consensus answer x outputs of the run (supported by the decision / conclusion true, false, missing)")
    for g, lab in GROUPS:
        sub = [i for i in ids if key[i]["group"] == g]
        for ans in "FAN":
            s = [i for i in sub if cons[i] == ans]
            row = dict(table="consensus_x_outputs", group=g, who=ans, n=len(s), D_supported=sum(O[i]["D"] for i in s),
                       C_true=sum(O[i]["C"] is True for i in s), C_false=sum(O[i]["C"] is False for i in s), C_missing=sum(O[i]["C"] is None for i in s))
            T.append(row)
            L.append(f"   {lab:<44} consensus {ans}: n {len(s):>2}; decision supported {row['D_supported']:>2}; conclusion true {row['C_true']}, false {row['C_false']}, missing {row['C_missing']}")
    ok = len(both) >= 24
    L.append(f"READ-1: both raters independently read {len(both)} of {len(sub)} first sub-tests of the runs on false 'only' claims as evidence against the claim "
             f"(criterion: at least 24) -> {'confirmed' if ok else 'not confirmed'}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "READ_summary.txt").write_text("\n".join(L) + "\n")
    cols = sorted({k for r in T for k in r}, key=lambda k: (k not in ("table", "group", "who", "n"), k))
    with open(out / "READ_tables.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(T)
    print("\n".join(L))


if __name__ == "__main__":
    main()
