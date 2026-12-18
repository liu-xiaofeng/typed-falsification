#!/usr/bin/env python3
"""E3b: outcome-polarity intervention on the E3 benchmark (mechanism test for Fig 1c).

E3 found that the main model often tested the wrong direction on mmse_slope_per_year (decline = MORE NEGATIVE),
missing strong true signals and validating "neighbour j stronger than k" (where j carries a suppressor coefficient
of the opposite sign). E3b changes ONE thing: the outcome's polarity.
  data      : every E3 dataset used here, with mmse_slope_per_year replaced IN PLACE (same column position) by
              mmse_decline_per_year = 0 - mmse_slope_per_year (points lost per year; positive = decline); its metadata
              description changed accordingly. Every other column and every row are byte-identical to E3.
  claims    : identical to E3 except the parenthetical that names the outcome:
              "cognitive decline (more negative annual change in MMSE)" -> "cognitive decline (larger annual decline in MMSE)"
  scope     : S at f in {0.50, 0.75} (where E3's misses were direction errors) and all of T. Same seeds, wordings,
              POPPER settings. 12 S templates x 8 seeds = 96 runs, 6 T templates x 8 seeds = 48 runs; 144 per model.
Each template keeps src_tpl = its E3 template, so every E3b run is paired with the E3 run on the same dataset.
writes scripts/e3b/hypotheses_e3b.json
"""
import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
E3 = HERE.parent / "e3"
OLD_Y, NEW_Y = "mmse_slope_per_year", "mmse_decline_per_year"
OLD_DECL = "cognitive decline (more negative annual change in MMSE)"
NEW_DECL = "cognitive decline (larger annual decline in MMSE)"
S_F = (0.50, 0.75)


def swap(text):
    assert OLD_DECL in text or OLD_DECL[0].upper() + OLD_DECL[1:] in text, text
    return text.replace(OLD_DECL, NEW_DECL).replace(OLD_DECL[0].upper() + OLD_DECL[1:], NEW_DECL[0].upper() + NEW_DECL[1:])


def main():
    src = json.load(open(E3 / "hypotheses_e3.json"))
    dec = json.load(open(HERE.parents[1] / "results/e3_gate_decision.json"))
    out = []
    for t in src:
        keep = (t["family"] == "S" and t["f"] in S_F) or (t["family"] == "T" and dec["T_keep"].get(t["world"], False))
        if not keep:
            continue
        n = copy.deepcopy(t)
        n["src_tpl"] = t["tpl_id"]
        n["tpl_id"] = f"e3b{len(out) + 1:03d}"
        n["explicit"], n["implicit"] = swap(t["explicit"]), swap(t["implicit"])
        assert t["outcome"] == OLD_Y
        n["outcome"] = NEW_Y
        n["outcome_polarity"] = "positive = decline"
        # oracle / naive: same tests; on the new outcome "more decline" = POSITIVE coefficient (see e3b_gate.py)
        out.append(n)
    json.dump(out, open(HERE / "hypotheses_e3b.json", "w"), indent=1)
    runs = {}
    for t in out:
        runs[t["family"]] = runs.get(t["family"], 0) + len(t["seeds"])
    print(f"{len(out)} templates, runs by family {runs}, total {sum(runs.values())}")
    for fam in ("S", "T"):
        ex = next(t for t in out if t["family"] == fam)
        print(f"  e.g. {ex['tpl_id']} (from {ex['src_tpl']}): {ex['explicit']}")


if __name__ == "__main__":
    main()
