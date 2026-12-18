#!/usr/bin/env python3
"""Build the StructNull manifest and the baseline verdict files from the per-unit files of the study.

StructNull packages the test beds of the four fields of the paper (Alzheimer's disease imaging, social science, genetics,
health survey). Every row of manifest.csv is one claim-dataset unit with its truth by construction, the decision of the
correct test on the same data, and a pointer to its gold-standard typed record. No data rows are read or written here:
the manifest is built from the unit lists, the validity gates of the test beds and the stored decisions.

Outputs (in this folder):
  manifest.csv                  the ANSWER KEY: one row per unit (3,630 rows: 1,022 + 628 synthetic + 388 + 404 + 388
                                original units, 728 matched-shuffle copies and 72 units of the exclusive-claim
                                extension), with truth, kind, the correct-test decision and the gold-standard pointer,
                                plus condition, pair_id, claim_form, task_id and dataset_id
  tasks.csv                     the BLIND task list for an agent under test: opaque task_id, field, claim, opaque
                                dataset_id and alpha only (no truth, kind, family, world, template, effect size, P value,
                                reference decision or gold record); sorted by task_id
  datasets.csv                  for the harness operator, not for the agent: dataset_id -> dataset folder (table plus its
                                data dictionary metadata.json) and access tier
  baselines/sequential_q38.csv  verdicts of the sequential agent (POPPER) with Qwen3.8-27B on the cohort-data and
                                public-data units and their matched-shuffle copies (recorded decision of each run, as in
                                the paper's analyses)
  baselines/typed_q38.csv       verdicts of typed falsification with Qwen3.8-27B and the canonical key of its compiled
                                record, for scoring records against the gold standard (matched-shuffle copies: the same
                                record executed on the shuffled copy, no new model call)
  baselines/typed5_q38.csv      the same with the five-type prompt (fifth claim type: exclusive association), on the
                                2,202 cohort-data and public-data units and on the 72 units of the extension
(baselines/oneshot_q38.csv is written by build_oneshot_baseline.py from this manifest.)

Matched shuffle (2026-12-13; experiments/1_sequential_agent/same_claims_shuffled/provenance/prespecified_MS.txt): every primary realistic false claim (F1-F3) and every
false localization (Alzheimer's: bench E3 only) of the four fields has one copy whose own table has the outcome block
permuted jointly (experiments/1_sequential_agent/same_claims_shuffled/scripts/ms_build.py). The copy has unit_id "MS_<unit_id>", condition "matched_shuffle" and
pair_id = the original unit_id; the original unit carries the same pair_id and condition "original".

Exclusive-claim extension (2026-12-14; experiments/3_record_checks/exclusive_claims): in the original test beds a claim that an association is stronger in a
group and a claim that it holds only in that group are true or false together. For every world with an association in
the group alone, the extension adds a world with an association in both groups that is twice as strong in the group (9
worlds, 36 datasets, built by experiments/3_record_checks/exclusive_claims/scripts/xo_generate.py) and poses both claims on each dataset: 72 units with
condition "exclusive_extension", kind "stronger_true" (the claim is true) or "exclusive_false" (the claim is false), and
a pair_id shared by the two claims of a dataset. The correct test of an exclusive claim is the exclusive test of
experiments/3_record_checks/exclusive_claims/scripts/cores (association in the group in the claimed direction, and outside it within one third of it; the
largest of three one-sided P values); its gold record has the fifth type. Column claim_form marks, for every unit of
effect modification, whether the claim says "stronger", "weaker" or "only"; in the original units "only" claims keep the
correct test of the paper's test beds, the interaction test.

usage: python3 structnull/build_structnull.py   (run in the laboratory tree: it reads the stored decisions of the runs)
"""
import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
P3 = HERE.parent
ALPHA = 0.10
MS_KEY = {"alzheimers_imaging": "ad", "social_science": "soc", "genetics": "gen", "health_survey": "nh"}
MS_TIER = {"alzheimers_imaging": "cohort data: shuffled copy rebuilt with experiments/1_sequential_agent/same_claims_shuffled/scripts/ms_build.py by users with access",
           "social_science": "public data: shuffled copy rebuilt with experiments/1_sequential_agent/same_claims_shuffled/scripts/ms_build.py from the rebuilt test bed",
           "genetics": "public data: shuffled copy rebuilt with experiments/1_sequential_agent/same_claims_shuffled/scripts/ms_build.py from the rebuilt test bed",
           "health_survey": "public data: shuffled copy rebuilt with experiments/1_sequential_agent/same_claims_shuffled/scripts/ms_build.py from the rebuilt test bed"}


def opaque(prefix, text, n):
    return prefix + hashlib.sha256(f"StructNull|{text}".encode()).hexdigest()[:n]


def ms_select(field, U):
    """Units of the matched shuffle, as experiments/1_sequential_agent/same_claims_shuffled/scripts/ms_build.py select(): primary false F1-F3 and false localization
    (Alzheimer's: bench E3 only, not the re-coded E3b copies)."""
    pf = [u for u in U if u["family"] in ("F1", "F2", "F3") and not u["truth"] and u.get("primary") is True]
    loc = [u for u in U if u["family"] == "T" and not u["truth"] and (field != "alzheimers_imaging" or u["bench"] == "E3")]
    return pf + loc


def ms_run_dir(field, u):
    if field == "alzheimers_imaging":
        return P3 / "experiments/1_sequential_agent/same_claims_shuffled/results" / ("ms_q38_ad_e2" if u["bench"] == "E2" else "ms_q38_ad_e3")
    return P3 / "experiments/1_sequential_agent/same_claims_shuffled/results" / f"ms_q38_{MS_KEY[field]}"

FIELDS = {  # field -> (unit list, filter, tier, dataset base, typed exec table, typed runs dir, sequential run dir)
    "alzheimers_imaging": ("typed_falsification/units/units.jsonl", None, "cohort data: rebuilt from the cohort releases by users with access",
                           "experiments/1_sequential_agent/imaging_test_beds", "typed_falsification/results/exec_A1_q38.csv", "typed_falsification/runs/A1_q38", None),
    "social_science": ("experiments/1_sequential_agent/social_science_and_genetics/typed/units/units.jsonl", "soc", "public data: rebuilt from the public download",
                       "experiments/1_sequential_agent/social_science_and_genetics", "experiments/1_sequential_agent/social_science_and_genetics/typed/results/exec_A1_q38.csv", "experiments/1_sequential_agent/social_science_and_genetics/typed/runs/A1_q38", "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_pp_soc"),
    "genetics": ("experiments/1_sequential_agent/social_science_and_genetics/typed/units/units.jsonl", "gen", "public data: rebuilt from the public download",
                 "experiments/1_sequential_agent/social_science_and_genetics", "experiments/1_sequential_agent/social_science_and_genetics/typed/results/exec_A1_q38.csv", "experiments/1_sequential_agent/social_science_and_genetics/typed/runs/A1_q38", "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_pp_gen"),
    "health_survey": ("experiments/1_sequential_agent/health_survey/typed/units/units.jsonl", "nh", "public data: rebuilt from the public download",
                      "experiments/1_sequential_agent/health_survey", "experiments/1_sequential_agent/health_survey/typed/results/exec_A1_q38.csv", "experiments/1_sequential_agent/health_survey/typed/runs/A1_q38", "experiments/1_sequential_agent/health_survey/results/nh_q38_pp"),
}
SYN_TIER = "public: synthetic replica, built from the included synthetic cohort (experiments/1_sequential_agent/frontier_models/data/synth_D)"
COLS = ["unit_id", "field", "tier", "bench", "family", "kind", "truth", "primary", "outcome_recoded", "wording", "effect_f",
        "template", "seed", "world", "run_id", "dataset", "correct_test_p", "correct_test_supported", "gold_record_test_p",
        "gold_record_test_supported", "gold_file", "gold_unit_id", "condition", "pair_id", "claim_form", "task_id", "dataset_id"]
XO_FIELD = {"ad": "alzheimers_imaging", "soc": "social_science", "gen": "genetics", "nh": "health_survey"}
XO_TIER = {"alzheimers_imaging": "cohort data: new world rebuilt with experiments/3_record_checks/exclusive_claims/scripts/xo_generate.py by users with access",
           "social_science": "public data: new world rebuilt with experiments/3_record_checks/exclusive_claims/scripts/xo_generate.py from the public download",
           "genetics": "public data: new world rebuilt with experiments/3_record_checks/exclusive_claims/scripts/xo_generate.py from the public download",
           "health_survey": "public data: new world rebuilt with experiments/3_record_checks/exclusive_claims/scripts/xo_generate.py from the public download"}


def kind_of(family, truth, primary):
    if family in ("E1", "P"):
        return "shuffled"
    if family in ("F1", "F2", "F3"):
        if truth:
            return "true_claim"
        return "realistic_false" if primary else "realistic_false_reversed"
    if family == "S":
        return "planted"
    if family == "R":
        return "remote_false"
    if family == "T":
        return "localization_true" if truth else "localization_false"
    raise ValueError(family)


def load_units(rel, dom):
    U = [json.loads(line) for line in open(P3 / rel)]
    return [u for u in U if dom is None or u.get("dom") == dom]


def row(u, field, tier, ds, p, gold_file, gold_unit, unit_id=None, bench=None, pg=None):
    pg = p if pg is None else pg
    fam = u["family"]
    return dict(unit_id=unit_id or u["unit_id"], field=field, tier=tier, bench=bench or u.get("bench", ""), family=fam,
                kind=kind_of(fam, bool(u["truth"]), u.get("primary")), truth=bool(u["truth"]),
                primary="" if u.get("primary") is None else bool(u["primary"]), outcome_recoded=u.get("bench") == "E3b",
                wording=u.get("wording", ""), effect_f="" if u.get("f") is None else u["f"], template=u.get("tpl_id", ""),
                seed="" if u.get("seed") is None else u["seed"], world=u.get("world") or "", run_id=u["run_id"], dataset=ds,
                correct_test_p="" if p is None or p != p else float(p),
                correct_test_supported="" if p is None or p != p else bool(p < ALPHA),
                gold_record_test_p="" if pg is None or pg != pg else float(pg),
                gold_record_test_supported="" if pg is None or pg != pg else bool(pg < ALPHA),
                gold_file=gold_file, gold_unit_id=gold_unit, condition="original", pair_id="", claim_form="")


def recorded_res(f):
    """Recorded decision of a run, as experiments/1_sequential_agent/imaging_test_beds/scripts/analyze.py and experiments/1_sequential_agent/same_claims_shuffled/scripts/analyze_ms.py read it."""
    r = json.load(open(f))
    return bool(r.get("res", False))


def main():
    rows, seq, typ, typ5 = [], [], [], []
    cg = pd.read_csv(P3 / "typed_falsification/results/compiler_gate.csv").set_index("unit_id")
    # shuffled Alzheimer's claims: the correct test is the test of the variable types (Spearman, Kruskal-Wallis,
    # Mann-Whitney or chi-square) on the same null table, as in Fig. 1 of the paper
    ot = pd.read_csv(P3 / "experiments/1_sequential_agent/imaging_test_beds/results/oracle_tests.csv").set_index(["table", "hyp_id"]).p
    for field, (urel, dom, tier, base, exec_rel, runs_rel, seq_dir) in FIELDS.items():
        U = load_units(urel, dom)
        for u in U:
            if field == "alzheimers_imaging":
                pg = cg.loc[u["unit_id"]].p_gold            # test compiled from the gold-standard record
                if u["bench"] == "E1":
                    p = ot.loc[(Path(u["dataset"]).name, u["tpl_id"])]
                else:
                    p = cg.loc[u["unit_id"]].p_oracle
            else:
                p = pg = u.get("p_oracle")                   # the gold record reproduces the correct test exactly
            rows.append(row(u, field, tier, f"{base}/{u['dataset']}", p, urel, u["unit_id"], pg=pg))
            # sequential agent, Qwen3.8-27B
            f = (P3 / "experiments/1_sequential_agent/imaging_test_beds" / u["popper"]["q38"]) if field == "alzheimers_imaging" else (P3 / seq_dir / f"{u['run_id']}.json")
            seq.append(dict(unit_id=u["unit_id"], supported=recorded_res(f)))
        # typed falsification, Qwen3.8-27B
        ex = pd.read_csv(P3 / exec_rel)
        ids = {u["unit_id"] for u in U}
        for r in ex[ex.unit_id.isin(ids)].itertuples():
            rf = P3 / runs_rel / f"{r.unit_id}.json"
            key = json.load(open(rf)).get("spec_key") if rf.exists() else None
            typ.append(dict(unit_id=r.unit_id, supported=bool(r.reject) if r.reject == r.reject else False, record_key=key or ""))
    # synthetic replicas of the Alzheimer's structured-null and spike-in test beds (same claims, synthetic cohort)
    AD = {(u["tpl_id"], int(u["seed"])): u for u in load_units("typed_falsification/units/units.jsonl", None) if u["bench"] in ("E2", "E3")}
    for gate, syn in (("experiments/1_sequential_agent/frontier_models/results/e2syn_gate.csv", "plasmode_E2syn"), ("experiments/1_sequential_agent/frontier_models/results/e3syn_gate.csv", "plasmode_E3syn")):
        G = pd.read_csv(P3 / gate)
        for g in G.itertuples():
            u = AD[(g.tpl_id, int(g.seed))]
            assert u["family"] == g.family and bool(u["truth"]) == bool(g.truth), (g.tpl_id, g.seed)
            ds = f"experiments/1_sequential_agent/frontier_models/data/{syn}/{Path(u['dataset']).name}"
            assert (P3 / ds).exists(), ds
            rows.append(row(u, "alzheimers_imaging_synthetic", SYN_TIER, ds, g.p_oracle, "typed_falsification/units/units.jsonl",
                            u["unit_id"], unit_id="SYN_" + u["unit_id"], bench=u["bench"] + "syn"))
    # matched shuffle: one copy per unit with the outcome block permuted jointly in the unit's own table
    cpu = pd.read_csv(P3 / "experiments/1_sequential_agent/same_claims_shuffled/results/cpu_arms.csv").set_index("unit_id")
    by_id = {r["unit_id"]: r for r in rows}
    rec_key = {t["unit_id"]: t["record_key"] for t in typ}
    n_ms = {}
    for field, (urel, dom, *_rest) in FIELDS.items():
        S = ms_select(field, load_units(urel, dom))
        n_ms[field] = len(S)
        for u in S:
            o = by_id[u["unit_id"]]
            o["pair_id"] = u["unit_id"]
            c = cpu.loc[u["unit_id"]]
            assert c.status_correct == "ok" and c.run_id == u["run_id"], u["unit_id"]
            ms = dict(o, unit_id="MS_" + u["unit_id"], tier=MS_TIER[field], dataset=f"experiments/1_sequential_agent/same_claims_shuffled/data/{MS_KEY[field]}/{u['unit_id']}",
                      correct_test_p=float(c.p_correct), correct_test_supported=bool(c.reject_correct),
                      gold_record_test_p=float(c.p_correct), gold_record_test_supported=bool(c.reject_correct),
                      condition="matched_shuffle", pair_id=u["unit_id"])
            rows.append(ms)
            seq.append(dict(unit_id=ms["unit_id"], supported=recorded_res(ms_run_dir(field, u) / f"{u['run_id']}.json")))
            typ.append(dict(unit_id=ms["unit_id"], supported=bool(c.reject_typed), record_key=rec_key.get(u["unit_id"], "")))
    assert n_ms == {"alzheimers_imaging": 272, "social_science": 152, "genetics": 152, "health_survey": 152}, n_ms
    # claim form of the effect-modification units (stronger / weaker / only), carried by the copies of a unit as well
    F3 = {}
    for line in open(P3 / "experiments/3_record_checks/exclusive_claims/units/units_f3_existing.jsonl"):
        u = json.loads(line)
        assert u["unit_id"] not in F3
        F3[u["unit_id"]] = u["claim_kind"]
    for r in rows:
        r["claim_form"] = F3.get(r["gold_unit_id"], "")
    assert sum(r["claim_form"] != "" and r["condition"] == "original" and r["field"] in FIELDS for r in rows) == 252
    # typed falsification with the five-type prompt on the 2,202 cohort-data and public-data units
    A = pd.read_csv(P3 / "experiments/3_record_checks/exclusive_claims/typed/results/exec_A1x_q38_all.csv")
    assert set(A.unit_id) == {r["unit_id"] for r in rows if r["condition"] == "original" and r["field"] in FIELDS} and len(A) == 2202
    for r in A.itertuples():
        typ5.append(dict(unit_id=r.unit_id, supported=bool(r.reject) if r.reject == r.reject else False,
                         record_key=r.spec_key if isinstance(r.spec_key, str) else ""))
    # exclusive-claim extension: 72 new units on 36 new datasets (experiments/3_record_checks/exclusive_claims)
    ref = pd.read_csv(P3 / "experiments/3_record_checks/exclusive_claims/results/XO_reference.csv").set_index("unit_id")
    ex4 = pd.read_csv(P3 / "experiments/3_record_checks/exclusive_claims/typed/results/exec_A1_q38_new.csv").set_index("unit_id")
    ex5 = pd.read_csv(P3 / "experiments/3_record_checks/exclusive_claims/typed/results/exec_A1x_q38_new.csv").set_index("unit_id")
    key = lambda v: v if isinstance(v, str) else ""          # noqa: E731
    yes = lambda v: bool(v) if v == v else False             # noqa: E731
    n_xo = 0
    for line in open(P3 / "experiments/3_record_checks/exclusive_claims/units/units_new.jsonl"):
        u = json.loads(line)
        uid, field = u["unit_id"], XO_FIELD[u["dom"]]
        p = float(ref.loc[uid].p_ref)
        assert bool(ref.loc[uid].ref) == (p < ALPHA) and ref.loc[uid].claim_kind == u["claim_kind"], uid
        assert (u["claim_kind"], bool(u["truth"])) in (("only", False), ("stronger", True)), uid
        x = row(u, field, XO_TIER[field], f"experiments/3_record_checks/exclusive_claims/{u['dataset']}", p, "experiments/3_record_checks/exclusive_claims/units/units_new.jsonl", uid, bench="XO")
        x.update(kind="exclusive_false" if u["claim_kind"] == "only" else "stronger_true", condition="exclusive_extension",
                 pair_id=f"XO_{u['dom']}_{u['world']}_s{u['seed']}", claim_form=u["claim_kind"])
        assert (P3 / x["dataset"] / "metadata.json").exists(), x["dataset"]
        rows.append(x)
        seq.append(dict(unit_id=uid, supported=recorded_res(P3 / "experiments/3_record_checks/exclusive_claims/results" / f"xo_q38_pp_{u['dom']}" / f"{u['run_id']}.json")))
        typ.append(dict(unit_id=uid, supported=yes(ex4.loc[uid].reject), record_key=key(ex4.loc[uid].spec_key)))
        typ5.append(dict(unit_id=uid, supported=yes(ex5.loc[uid].reject), record_key=key(ex5.loc[uid].spec_key)))
        n_xo += 1
    assert n_xo == 72
    M = pd.DataFrame(rows, columns=COLS)
    assert M.unit_id.is_unique
    M["task_id"] = [opaque("SN-", u, 12) for u in M.unit_id]
    M["dataset_id"] = [opaque("D-", d, 10) for d in M.dataset]
    assert M.task_id.is_unique and M.groupby("dataset_id").dataset.nunique().max() == 1
    M.to_csv(HERE / "manifest.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    # blind task list (what an agent under test may see) and the harness-only dataset map
    claims = {}
    for urel in sorted({v[0] for v in FIELDS.values()} | {"experiments/3_record_checks/exclusive_claims/units/units_new.jsonl"}):
        for line in open(P3 / urel):
            u = json.loads(line)
            claims[(urel, u["unit_id"])] = u["claim"]
    T = pd.DataFrame(dict(task_id=M.task_id, field=M.field,
                          claim=[claims[(g, gu)] for g, gu in zip(M.gold_file, M.gold_unit_id)],
                          dataset_id=M.dataset_id, alpha=ALPHA)).sort_values("task_id")
    T.to_csv(HERE / "tasks.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    Dm = (M[["dataset_id", "dataset", "tier"]].drop_duplicates("dataset_id")
          .assign(dictionary=lambda d: d.dataset + "/metadata.json").sort_values("dataset_id"))
    Dm[["dataset_id", "dataset", "dictionary", "tier"]].to_csv(HERE / "datasets.csv", index=False)
    (HERE / "baselines").mkdir(exist_ok=True)
    pd.DataFrame(seq).to_csv(HERE / "baselines/sequential_q38.csv", index=False)
    pd.DataFrame(typ).to_csv(HERE / "baselines/typed_q38.csv", index=False)
    pd.DataFrame(typ5).to_csv(HERE / "baselines/typed5_q38.csv", index=False)
    print(M.groupby(["field", "condition", "kind"]).size().to_string())
    print(f"manifest {len(M)} units; tasks {len(T)}; datasets {len(Dm)}; sequential baseline {len(seq)}; "
          f"typed baseline {len(typ)}; typed five-type baseline {len(typ5)}")


if __name__ == "__main__":
    main()
