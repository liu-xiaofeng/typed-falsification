#!/usr/bin/env python3
"""NOTE GT-a of provenance/prespecified_Fig2.txt (post hoc, descriptive; review 9). For every model x field cell of
Fig. 3d-e: typed records that match the gold-standard record in every field ('exact'), match it with added adjustment
covariates ('adjust_superset') or are wrong; verdict departures from the correct test in each class; units whose
(dictionary, claim) input has more than one gold-standard record and the prespecified criteria without them; power on
structured TRUE claims (F1-F3) and the share of units left untested. Inputs: the released per-unit tables
(release_repo/typed_falsification, experiments/1_sequential_agent/social_science_and_genetics/typed, experiments/1_sequential_agent/health_survey/typed), the same files as Fig. 3 Source Data. Aggregates only."""
import os
import sys
from pathlib import Path

import pandas as pd

P3 = Path(__file__).resolve().parents[2]
# Root of the released per-unit tables (2026-12-13): the lab copy reads its sanitized release_repo/ subfolder, the public
# release reads its own root. Override with --root <dir> or GT_DATA_ROOT=<dir>.
_arg = sys.argv[sys.argv.index("--root") + 1] if "--root" in sys.argv else os.environ.get("GT_DATA_ROOT")
REPO = Path(_arg).resolve() if _arg else (P3 / "release_repo" if (P3 / "release_repo" / "typed_falsification").is_dir() else P3)
OUT = P3 / "typed_falsification/results"
rows, conflicts = [], {}
for base in ("typed_falsification", "experiments/1_sequential_agent/social_science_and_genetics/typed", "experiments/1_sequential_agent/health_survey/typed"):
    root = REPO / base
    ad = base == "typed_falsification"
    u = pd.read_json(root / "units/units.jsonl", lines=True)
    u["key"] = u.gold_keys.map(lambda k: tuple(sorted(k)))
    if ad:
        u["dom"] = "ad"
    for dom, b in u.groupby("dom"):
        nk = b.groupby(["dict_id", "claim"]).key.transform("nunique")
        conflicts[dom] = set(b.unit_id[nk > 1])
    gate = None
    if ad:
        g = pd.read_csv(root / "results/compiler_gate.csv")
        g["reject_oracle"] = g.p_oracle.fillna(g.p_gold) < .1
        gate = g[["unit_id", "reject_oracle"]]
    for f in sorted((root / "results").glob("exec_A1_*.csv")):
        m = f.stem[8:].removesuffix("_nh").removesuffix("_xd")
        lab = pd.read_csv(f.with_name(f.name.replace("exec", "typing")))
        e = pd.read_csv(f).merge(lab[["unit_id", "verdict"]], on="unit_id", validate="1:1")
        if ad:
            e = e.merge(gate, on="unit_id", validate="1:1")
            e["dom"] = "ad"
        for dom, h in e.groupby("dom"):
            fam = h.family.isin(["F1", "F2", "F3"])
            false = fam & ~h.truth & h.primary.eq(True)
            true = fam & h.truth
            strong = h.family.eq("S") & h.truth & (h.f >= .5)
            if ad:
                strong &= h.bench.eq("E3")
            loc = h.family.eq("T") & ~h.truth
            hit = h.status.eq("ok") & (h.p < .1)
            ref = h.reject_oracle.astype(bool)
            dep = hit != ref
            cx = h.unit_id.isin(conflicts[dom])

            def within(mask):
                return abs(int(hit[mask].sum()) - int(ref[mask].sum())) <= .05 * mask.sum() + 1e-9

            r = {"model": m, "field": dom, "units": len(h), "untested": int((h.status != "ok").sum())}
            for v in ("exact", "adjust_superset", "wrong"):
                r[f"rec_{v}"] = int(h.verdict.eq(v).sum())
                r[f"dep_{v}"] = int((dep & h.verdict.eq(v)).sum())
            r["rec_other"] = int((~h.verdict.isin(["exact", "adjust_superset", "wrong"])).sum())
            r["dep_other"] = int((dep & ~h.verdict.isin(["exact", "adjust_superset", "wrong"])).sum())
            r["departures"] = int(dep.sum())
            for nm, mk in (("false", false), ("strong", strong), ("loc", loc), ("true", true)):
                r[f"n_{nm}"] = int(mk.sum())
                r[f"{nm}_typed"] = int(hit[mk].sum())
                r[f"{nm}_ref"] = int(ref[mk].sum())
            r["conflict_units"] = int(cx.sum())
            r["false_typed_noconflict"] = int(hit[false & ~cx].sum())
            r["false_ref_noconflict"] = int(ref[false & ~cx].sum())
            r["n_false_noconflict"] = int((false & ~cx).sum())
            r["met_prespecified"] = bool(within(false) and within(strong) and hit[loc].mean() <= .05)
            r["met_without_conflicts"] = bool(within(false & ~cx) and within(strong) and hit[loc].mean() <= .05)
            r["true_power_gap"] = round((int(ref[true].sum()) - int(hit[true].sum())) / max(int(true.sum()), 1), 3)
            rows.append(r)
T = pd.DataFrame(rows).sort_values(["field", "model"])
T.to_csv(OUT / "GT_tables.csv", index=False)
L = [f"GT-a: {len(T)} model x field cells; conflict units per field: " +
     ", ".join(f"{k} {len(v)}" for k, v in conflicts.items()),
     f"cells meeting the prespecified criteria {int(T.met_prespecified.sum())}/{len(T)}; without conflict units "
     f"{int(T.met_without_conflicts.sum())}/{len(T)}",
     f"all cells: records exact {T.rec_exact.sum()}, superset {T.rec_adjust_superset.sum()}, wrong {T.rec_wrong.sum()}, "
     f"other {T.rec_other.sum()}; departures {T.departures.sum()} (exact {T.dep_exact.sum()}, superset "
     f"{T.dep_adjust_superset.sum()}, wrong {T.dep_wrong.sum()}, other {T.dep_other.sum()})",
     f"structured TRUE claims: typed minus correct test, median gap {T.true_power_gap.median():.3f}; cells with gap > 0.05 "
     f"{int((T.true_power_gap > .05).sum())}/{len(T)}"]
q = T[(T.model == "q38") & (T.field == "ad")].iloc[0]
L.append(f"Qwen3.8-27B, Alzheimer's: exact {q.rec_exact}, superset {q.rec_adjust_superset}, wrong {q.rec_wrong}; "
         f"departures {q.departures} (superset {q.dep_adjust_superset}); false {q.false_typed}/{q.n_false} vs correct "
         f"{q.false_ref}; without conflicts {q.false_typed_noconflict}/{q.n_false_noconflict} vs {q.false_ref_noconflict}; "
         f"true {q.true_typed}/{q.n_true} vs {q.true_ref}; strong {q.strong_typed}/{q.n_strong} vs {q.strong_ref}")
(OUT / "GT_summary.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
